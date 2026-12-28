"""
Async trace writer — never blocks the response path.
Writes the full trace to PostgreSQL traces table.
"""
import asyncio
import uuid
import structlog
from sqlalchemy import text
from app.db import get_engine
from app.models import TraceRecord

logger = structlog.get_logger()


async def write(record: TraceRecord) -> str:
    import json
    trace_id = record.trace_id or str(uuid.uuid4())
    try:
        engine = await get_engine()
        async with engine.begin() as conn:
            await conn.execute(
                text("""
                    INSERT INTO traces (
                        trace_id, session_id, user_id, tag,
                        original_tokens, composite_score, tier, classifier_latency_ms,
                        compressed_tokens, techniques_applied, compression_ratio,
                        method, provider, model, cache_hit, cache_level,
                        prompt_tokens, completion_tokens, ttft_ms, total_latency_ms,
                        finish_reason, error,
                        actual_usd, projected_usd, saved_usd,
                        injection_detected, injection_risk, budget_remaining_usd,
                        parent_trace_id,
                        prompt_payload, response_payload, compressed_prompt_payload, pii_in_payload,
                        cache_lookup_ms, optimizer_ms
                    ) VALUES (
                        :trace_id, :session_id, :user_id, :tag,
                        :original_tokens, :composite_score, :tier, :classifier_latency_ms,
                        :compressed_tokens, :techniques_applied, :compression_ratio,
                        :method, :provider, :model, :cache_hit, :cache_level,
                        :prompt_tokens, :completion_tokens, :ttft_ms, :total_latency_ms,
                        :finish_reason, :error,
                        :actual_usd, :projected_usd, :saved_usd,
                        :injection_detected, :injection_risk, :budget_remaining_usd,
                        :parent_trace_id,
                        :prompt_payload::jsonb, :response_payload, :compressed_prompt_payload::jsonb, :pii_in_payload,
                        :cache_lookup_ms, :optimizer_ms
                    )
                """),
                {
                    "trace_id": trace_id,
                    "session_id": record.session_id,
                    "user_id": record.user_id,
                    "tag": record.tag,
                    "original_tokens": record.original_tokens,
                    "composite_score": record.composite_score,
                    "tier": record.tier,
                    "classifier_latency_ms": record.classifier_latency_ms,
                    "compressed_tokens": record.compressed_tokens,
                    "techniques_applied": record.techniques_applied,
                    "compression_ratio": record.compression_ratio,
                    "method": record.method,
                    "provider": record.provider,
                    "model": record.model,
                    "cache_hit": record.cache_hit,
                    "cache_level": record.cache_level,
                    "prompt_tokens": record.prompt_tokens,
                    "completion_tokens": record.completion_tokens,
                    "ttft_ms": record.ttft_ms,
                    "total_latency_ms": record.total_latency_ms,
                    "finish_reason": record.finish_reason,
                    "error": record.error,
                    "actual_usd": record.actual_usd,
                    "projected_usd": record.projected_usd,
                    "saved_usd": record.saved_usd,
                    "injection_detected": record.injection_detected,
                    "injection_risk": record.injection_risk,
                    "budget_remaining_usd": record.budget_remaining_usd,
                    "parent_trace_id": record.parent_trace_id,
                    "prompt_payload": json.dumps(record.prompt_payload) if record.prompt_payload is not None else None,
                    "response_payload": record.response_payload,
                    "compressed_prompt_payload": json.dumps(record.compressed_prompt_payload) if record.compressed_prompt_payload is not None else None,
                    "pii_in_payload": record.pii_in_payload,
                    "cache_lookup_ms": record.cache_lookup_ms,
                    "optimizer_ms": record.optimizer_ms,
                },
            )
            await conn.commit()
    except Exception as e:
        logger.warning("trace_write_failed", error=str(e))
    return trace_id


def write_background(record: TraceRecord) -> None:
    """Fire-and-forget trace write — does not block the response."""
    asyncio.create_task(write(record))
