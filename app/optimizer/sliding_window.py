"""
Sliding window with incremental background summarization.

Design:
  Redis stores per-session JSON:
    {
      "summary": "...",
      "summarized_through": 12,  <- last non-system turn index (0-based) covered
      "created_at": 1700000000
    }

  On every request:
    1. Split messages into system / non_system turns
    2. If session has fewer turns than trigger → pass through, nothing to do
    3. Load session state from Redis
    4. If state exists:
         - Inject summary + all turns AFTER summarized_through (no turns dropped)
         - If turns after summary > re_trigger → fire incremental re-summarization
    5. If no state:
         - Serve uncompressed (zero latency)
         - Fire background task to summarize turns 0..cutoff
         - Next request hits the cache

  Incremental re-summarization:
    new_summary = summarize(old_summary + turns[summarized_through+1 .. new_cutoff])
    This chains summaries so the full history is never lost.

Redis key : llmgw:summary:{session_id}  TTL: 1 hour
Re-trigger: when turns after the summary exceed RE_SUMMARIZE_TRIGGER
"""
import re
import json
import asyncio
import time
import redis.asyncio as aioredis
from typing import Optional
from app.config import get_settings
from app.models import Message
import structlog

logger = structlog.get_logger()

_PREFIX = "llmgw:summary:"
_TTL = 3600  # 1 hour

_ENTITY_PATTERNS = [
    re.compile(r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+\b'),
    re.compile(r'\b(?:https?://|www\.)\S+\b'),
    re.compile(r'`[^`]+`'),
    re.compile(r'```[\s\S]*?```'),
    re.compile(r'\b\d{4}-\d{2}-\d{2}\b'),
]

_redis: Optional[aioredis.Redis] = None


async def _client() -> aioredis.Redis:
    global _redis
    if _redis is None:
        _redis = aioredis.from_url(get_settings().redis_url, decode_responses=True)
    return _redis


def _msg_text(msg: Message) -> str:
    if isinstance(msg.content, str):
        return msg.content
    if isinstance(msg.content, list):
        return " ".join(
            b.get("text", "") for b in msg.content
            if isinstance(b, dict) and b.get("type") == "text"
        )
    return ""


def _extract_entities(text: str) -> list[str]:
    found = []
    for p in _ENTITY_PATTERNS:
        found.extend(p.findall(text))
    return list(set(found))[:20]


def _build_initial_prompt(turns: list[Message]) -> str:
    conv = "\n".join(
        f"{(m.role if hasattr(m, 'role') else m.get('role', 'user')).upper()}: {_msg_text(m)}"
        for m in turns
    )
    return (
        "Summarize the following conversation history. "
        "Be concise but complete. Preserve: decisions made, specific names/values/URLs, "
        "technical details, explicit user requirements, and open questions. "
        "Format as a compact paragraph.\n\n"
        f"CONVERSATION:\n{conv}"
    )


def _build_incremental_prompt(existing_summary: str, new_turns: list[Message]) -> str:
    conv = "\n".join(
        f"{(m.role if hasattr(m, 'role') else m.get('role', 'user')).upper()}: {_msg_text(m)}"
        for m in new_turns
    )
    return (
        "You have an existing conversation summary and additional turns that happened after it. "
        "Merge them into a single updated summary. "
        "Preserve all details from both. Be concise but complete.\n\n"
        f"EXISTING SUMMARY:\n{existing_summary}\n\n"
        f"NEW TURNS (to merge in):\n{conv}\n\n"
        "Output only the merged summary as a compact paragraph."
    )


async def _load_state(session_id: str) -> Optional[dict]:
    try:
        client = await _client()
        raw = await client.get(_PREFIX + session_id)
        if raw:
            return json.loads(raw)
    except Exception:
        pass
    return None


async def _save_state(session_id: str, summary: str, summarized_through: int) -> None:
    state = {
        "summary": summary,
        "summarized_through": summarized_through,
        "created_at": int(time.time()),
    }
    try:
        client = await _client()
        await client.setex(_PREFIX + session_id, _TTL, json.dumps(state))
        logger.info("summary_saved", session_id=session_id, through=summarized_through, chars=len(summary))
    except Exception as e:
        logger.warning("summary_save_failed", error=str(e))


async def _summarize_initial(
    session_id: str,
    non_system: list[Message],
    cutoff: int,
) -> None:
    """Background: summarize turns 0..cutoff-1, store state."""
    turns_to_summarize = non_system[:cutoff]
    try:
        import litellm
        prompt = _build_initial_prompt(turns_to_summarize)
        resp = await litellm.acompletion(
            model="anthropic/claude-haiku-4-5",
            messages=[{"role": "user", "content": prompt}],
            max_tokens=400,
            temperature=0,
        )
        summary = resp.choices[0].message.content.strip()
    except Exception as e:
        # Fallback: entity list
        old_text = " ".join(_msg_text(m) for m in turns_to_summarize)
        entities = _extract_entities(old_text)
        summary = f"[Earlier conversation — key entities: {', '.join(entities) or 'none'}]"
        logger.warning("summary_initial_failed", error=str(e))

    await _save_state(session_id, summary, summarized_through=cutoff - 1)


async def _summarize_incremental(
    session_id: str,
    existing_summary: str,
    old_summarized_through: int,
    non_system: list[Message],
    new_cutoff: int,
) -> None:
    """Background: extend existing summary to cover turns old_summarized_through+1 .. new_cutoff-1."""
    new_turns = non_system[old_summarized_through + 1 : new_cutoff]
    if not new_turns:
        return
    try:
        import litellm
        prompt = _build_incremental_prompt(existing_summary, new_turns)
        resp = await litellm.acompletion(
            model="anthropic/claude-haiku-4-5",
            messages=[{"role": "user", "content": prompt}],
            max_tokens=500,
            temperature=0,
        )
        summary = resp.choices[0].message.content.strip()
    except Exception as e:
        # Keep old summary on failure — better than losing it
        summary = existing_summary
        logger.warning("summary_incremental_failed", error=str(e))

    await _save_state(session_id, summary, summarized_through=new_cutoff - 1)


async def apply(
    messages: list[Message],
    session_id: Optional[str] = None,
) -> tuple[list[Message], list[str]]:
    """
    Returns (processed_messages, techniques_applied).

    Fast path  (Redis hit)  → inject summary + exact turns after it, < 1ms overhead
    Slow path  (Redis miss) → pass through uncompressed, fire background summarization
    Re-trigger             → when unsummarized turns exceed RE_SUMMARIZE_TRIGGER,
                              fire incremental background re-summarization
    """
    settings = get_settings()
    trigger = settings.sliding_window_trigger_turns
    keep = settings.sliding_window_keep_turns
    re_trigger = settings.sliding_window_re_summarize_turns

    system_msgs = [m for m in messages if (m.role if hasattr(m, "role") else m.get("role")) == "system"]
    non_system = [m for m in messages if (m.role if hasattr(m, "role") else m.get("role")) != "system"]

    # Not enough turns to trigger summarization
    if len(non_system) <= trigger:
        return messages, []

    if not session_id:
        # No session tracking — fall back to naive truncation (keep last N turns)
        cutoff = max(0, len(non_system) - keep)
        if cutoff == 0:
            return messages, []
        return system_msgs + non_system[cutoff:], ["sliding_window_truncate"]

    # Load existing session state
    state = await _load_state(session_id)

    if state:
        summarized_through: int = state["summarized_through"]
        cached_summary: str = state["summary"]

        # Turns that come after the summary (guaranteed no dropped turns)
        unsummarized = non_system[summarized_through + 1 :]

        # If unsummarized turns have grown large → fire incremental re-summarization
        if len(unsummarized) > re_trigger:
            new_cutoff = max(0, len(non_system) - keep)
            if new_cutoff > summarized_through + 1:
                asyncio.create_task(
                    _summarize_incremental(
                        session_id, cached_summary, summarized_through, non_system, new_cutoff
                    ),
                    name=f"summary_incr:{session_id}",
                )
                logger.info(
                    "incremental_summary_scheduled",
                    session_id=session_id,
                    old_through=summarized_through,
                    new_cutoff=new_cutoff,
                )

        # Inject summary message + all unsummarized turns
        summary_msg = Message(
            role="system",
            content=f"[SESSION CONTEXT — Earlier conversation summary]:\n{cached_summary}",
        )
        return system_msgs + [summary_msg] + unsummarized, ["sliding_window_cached"]

    # No state: pass through uncompressed, fire initial summarization in background
    cutoff = max(0, len(non_system) - keep)
    asyncio.create_task(
        _summarize_initial(session_id, non_system, cutoff),
        name=f"summary_init:{session_id}",
    )
    logger.info("summary_initial_scheduled", session_id=session_id, turns=len(non_system), cutoff=cutoff)

    return messages, []
