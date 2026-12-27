"""
Sliding window with background summarization and Redis cache.

Problem with original implementation: Haiku summarization ran inline,
adding 200-400ms to every request that triggered the sliding window.

Fixed approach:
  1. Check Redis for a pre-computed summary for this session_id
     HIT  → inject cached summary, serve fast (< 1ms overhead)
     MISS → serve request with original tokens (no latency penalty)
           fire asyncio.create_task() to summarize in background
           next request for same session → hits Redis cache

This means the FIRST request that triggers compression is uncompressed.
Every subsequent request in the same session gets the cached summary.
Cost: one un-optimized request per session. Benefit: zero latency impact.

Redis key: llmgw:summary:{session_id}  TTL: 1 hour
"""
import re
import asyncio
import json
import redis.asyncio as aioredis
from typing import Optional
from app.config import get_settings
from app.models import Message
import structlog

logger = structlog.get_logger()

_SUMMARY_PREFIX = "llmgw:summary:"
_SUMMARY_TTL = 3600  # 1 hour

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


def _extract_entities(text: str) -> list[str]:
    entities = []
    for pattern in _ENTITY_PATTERNS:
        entities.extend(pattern.findall(text))
    return list(set(entities))[:20]


def _message_text(msg: Message) -> str:
    if isinstance(msg.content, str):
        return msg.content
    if isinstance(msg.content, list):
        return " ".join(
            b.get("text", "") for b in msg.content
            if isinstance(b, dict) and b.get("type") == "text"
        )
    return ""


def _split_conversation(messages: list[Message]) -> tuple[list[Message], list[Message]]:
    settings = get_settings()
    trigger = settings.sliding_window_trigger_turns
    keep = settings.sliding_window_keep_turns

    non_system = [m for m in messages if (m.role if hasattr(m, "role") else m.get("role")) != "system"]
    if len(non_system) <= trigger:
        return [], messages

    system_msgs = [m for m in messages if (m.role if hasattr(m, "role") else m.get("role")) == "system"]
    non_system_msgs = [m for m in messages if (m.role if hasattr(m, "role") else m.get("role")) != "system"]

    cutoff = max(0, len(non_system_msgs) - keep)
    old_msgs = non_system_msgs[:cutoff]
    recent_msgs = non_system_msgs[cutoff:]

    return old_msgs, system_msgs + recent_msgs


def _build_summary_prompt(old_messages: list[Message]) -> str:
    conversation = "\n".join(
        f"{(m.role if hasattr(m, 'role') else m.get('role', 'user')).upper()}: {_message_text(m)}"
        for m in old_messages
    )
    return (
        "Summarize the following conversation history concisely. "
        "Preserve all: decisions made, specific names/values/URLs mentioned, "
        "technical details, and any explicit user requirements. "
        "Output as a compact paragraph.\n\n"
        f"CONVERSATION:\n{conversation}"
    )


async def _get_cached_summary(session_id: str) -> Optional[str]:
    if not session_id:
        return None
    try:
        client = await _client()
        return await client.get(_SUMMARY_PREFIX + session_id)
    except Exception:
        return None


async def _compute_and_cache_summary(session_id: str, old_messages: list[Message]) -> None:
    """Background task: summarize old turns and store in Redis."""
    try:
        import litellm
        summary_prompt = _build_summary_prompt(old_messages)
        response = await litellm.acompletion(
            model="anthropic/claude-haiku-4-5",
            messages=[{"role": "user", "content": summary_prompt}],
            max_tokens=300,
            temperature=0,
        )
        summary_text = response.choices[0].message.content.strip()
        client = await _client()
        await client.setex(_SUMMARY_PREFIX + session_id, _SUMMARY_TTL, summary_text)
        logger.info("summary_cached", session_id=session_id, chars=len(summary_text))
    except Exception as e:
        # Fallback: cache entity list so at least something is available next time
        try:
            old_text = " ".join(_message_text(m) for m in old_messages)
            entities = _extract_entities(old_text)
            fallback = f"[Summary unavailable. Key entities: {', '.join(entities)}]"
            client = await _client()
            await client.setex(_SUMMARY_PREFIX + session_id, _SUMMARY_TTL, fallback)
        except Exception:
            pass
        logger.warning("summary_compute_failed", error=str(e))


async def apply(
    messages: list[Message],
    session_id: Optional[str] = None,
) -> tuple[list[Message], list[str]]:
    """
    Returns (compressed_messages, techniques_applied).

    If session has a cached summary (Redis hit):
      → inject summary + recent turns immediately (fast path)
    If no cached summary (Redis miss):
      → return original messages uncompressed (zero latency)
      → fire background task to compute + cache summary
      → next request for this session will use cache
    """
    old_msgs, recent_msgs = _split_conversation(messages)

    if not old_msgs:
        return messages, []

    # Fast path: check if summary already cached for this session
    cached_summary = await _get_cached_summary(session_id) if session_id else None

    if cached_summary:
        summary_msg = Message(
            role="system",
            content=f"[SESSION CONTEXT — Earlier conversation summary]: {cached_summary}",
        )
        return [summary_msg] + recent_msgs, ["sliding_window_cached"]

    # Miss: serve uncompressed, fire background summarization
    if session_id:
        asyncio.create_task(
            _compute_and_cache_summary(session_id, old_msgs),
            name=f"summary:{session_id}",
        )
        logger.info("summary_scheduled", session_id=session_id, old_turns=len(old_msgs))

    # Return original messages — no latency penalty on first trigger
    return messages, []
