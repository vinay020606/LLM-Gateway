"""
LLM-as-judge quality scoring.

2% of requests are shadow-evaluated after the response is sent.
Opus scores the small-model answer on accuracy and completeness (1–10).
Low scores (< 6) flag the trace as underrouted — used to calibrate
the classifier thresholds over time.

Design:
  - Sampling is probabilistic (SAMPLE_RATE = 0.02)
  - Evaluation runs as asyncio.create_task() — never blocks the response
  - Only evaluates SMALL tier responses (medium/large are assumed correct)
  - Results written to PostgreSQL judge_scores table
  - judge_flagged=True on trace when score < UNDERROUTE_THRESHOLD
"""
import random
import asyncio
import litellm
import structlog
from app.db import get_engine
from sqlalchemy import text
from app.telemetry.metrics import judge_scores as judge_score_histogram, judge_underrouted_total

logger = structlog.get_logger()

SAMPLE_RATE = 0.02          # evaluate 2% of small-tier responses
UNDERROUTE_THRESHOLD = 6.0  # score below this = likely underrouted

_JUDGE_PROMPT = """You are evaluating an AI assistant's response for quality.

User question:
{question}

Assistant response:
{response}

Score the response from 1 to 10 on overall quality:
  10 = perfect: accurate, complete, well-explained
   7 = good: mostly correct, minor gaps
   5 = mediocre: partially correct or missing key information
   3 = poor: significant errors or missing most of the answer
   1 = wrong: incorrect or completely unhelpful

Reply with ONLY a single integer (1-10). No explanation."""


async def maybe_evaluate(
    messages: list,
    response_content: str,
    tier: str,
    trace_id: str,
    model_id: str,
) -> None:
    """
    Probabilistically schedule a quality evaluation for this response.
    Only samples SMALL tier — medium/large are considered correct by definition.
    """
    if tier != "small":
        return
    if random.random() > SAMPLE_RATE:
        return
    asyncio.create_task(
        _evaluate(messages, response_content, trace_id, model_id),
        name=f"judge:{trace_id}",
    )


async def _evaluate(
    messages: list,
    response_content: str,
    trace_id: str,
    model_id: str,
) -> None:
    """Run Opus evaluation and persist score."""
    try:
        # Extract last user question
        last_user = next(
            (m.content if hasattr(m, "content") else m.get("content", "")
             for m in reversed(messages)
             if (m.role if hasattr(m, "role") else m.get("role")) == "user"),
            "",
        )
        if not last_user or not response_content:
            return

        prompt = _JUDGE_PROMPT.format(
            question=last_user[:2000],
            response=response_content[:3000],
        )

        result = await litellm.acompletion(
            model="anthropic/claude-opus-4-5",
            messages=[{"role": "user", "content": prompt}],
            max_tokens=5,
            temperature=0,
        )

        raw = result.choices[0].message.content.strip()
        score = float(raw)
        if not (1 <= score <= 10):
            return

        flagged = score < UNDERROUTE_THRESHOLD

        engine = await get_engine()
        async with engine.begin() as conn:
            await conn.execute(text("""
                INSERT INTO judge_scores (trace_id, model_id, score, flagged, created_at)
                VALUES (:trace_id, :model_id, :score, :flagged, NOW())
                ON CONFLICT (trace_id) DO UPDATE
                  SET score = EXCLUDED.score, flagged = EXCLUDED.flagged
            """), {"trace_id": trace_id, "model_id": model_id,
                   "score": score, "flagged": flagged})

        judge_score_histogram.labels(model=model_id).observe(score)
        if flagged:
            judge_underrouted_total.labels(model=model_id).inc()
        logger.info("judge_scored", trace_id=trace_id, score=score, flagged=flagged)

    except Exception as e:
        logger.warning("judge_error", trace_id=trace_id, error=str(e))
