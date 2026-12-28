"""
L2 semantic cache backed by pgvector.
Embeds the last user message, searches by cosine similarity.
Hit threshold: 0.95 (configurable). ~5-50ms lookup.
"""
import hashlib
import json
import re
import time
from typing import Optional
from datetime import datetime, timedelta, UTC

from fastembed import TextEmbedding
from sqlalchemy import text
from app.config import get_settings
from app.db import get_engine

_embedder: Optional[TextEmbedding] = None

# Time-sensitive query patterns — these bypass semantic cache
_TIME_SENSITIVE_PATTERNS = [
    "today", "right now", "current price", "latest", "breaking",
    "this morning", "yesterday", "this week", "just happened",
    "current weather", "stock price", "live score",
]

# Context-reference patterns — query refers to something in the current conversation,
# so a cached answer from a different session would be semantically wrong.
_CONTEXT_REFERENCE_RE = re.compile(
    r'^\s*(fix|change|update|modify|improve|rewrite|simplify|expand|explain|summarize|translate)\s+'
    r'(it|this|that|the\s+(above|previous|last|code|answer|response|output|result))\b'
    r'|\b(it|this|that)\s+(again|more|better|shorter|longer|differently|instead)\b'
    r'|\b(the\s+)?(previous|last|above)\s+(answer|response|code|output|result|version)\b'
    r'|^(continue|go on|keep going|and\?|then what\??|next\??|more\??|why\??|how\??|what else\??)\s*\.?\s*$'
    r'|\bdo (it|that|this) again\b'
    r'|\b(same|similar)\s+(but|except|with|without)\b',
    re.IGNORECASE,
)


def _get_embedder() -> TextEmbedding:
    global _embedder
    if _embedder is None:
        # BAAI/bge-small-en-v1.5: 384-dim, in-process, no GPU needed, ~20ms/query
        _embedder = TextEmbedding("BAAI/bge-small-en-v1.5")
    return _embedder


def _is_time_sensitive(text: str) -> bool:
    lower = text.lower()
    return any(pat in lower for pat in _TIME_SENSITIVE_PATTERNS)


def _is_context_reference(text: str) -> bool:
    """True when the query refers to something from the current conversation.
    Serving a cached hit from another session would produce a wrong answer."""
    return bool(_CONTEXT_REFERENCE_RE.search(text))


def _embed(text: str) -> list[float]:
    embedder = _get_embedder()
    vectors = list(embedder.embed([text]))
    return vectors[0].tolist()


def _last_user_message(messages: list) -> str:
    for msg in reversed(messages):
        role = msg.role if hasattr(msg, "role") else msg.get("role", "")
        if role == "user":
            content = msg.content if hasattr(msg, "content") else msg.get("content", "")
            if isinstance(content, str):
                return content
            if isinstance(content, list):
                return " ".join(
                    b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text"
                )
    return ""


async def get(model: str, messages: list) -> Optional[dict]:
    settings = get_settings()
    last_user = _last_user_message(messages)
    if not last_user or _is_time_sensitive(last_user) or _is_context_reference(last_user):
        return None
    try:
        embedding = _embed(last_user)
        vec_str = "[" + ",".join(f"{v:.6f}" for v in embedding) + "]"
        engine = await get_engine()
        async with engine.connect() as conn:
            result = await conn.execute(
                text("""
                    SELECT response_body, 1 - (embedding <=> :embedding::vector) AS similarity
                    FROM semantic_cache
                    WHERE model = :model
                      AND (expires_at IS NULL OR expires_at > NOW())
                      AND 1 - (embedding <=> :embedding::vector) >= :threshold
                    ORDER BY similarity DESC
                    LIMIT 1
                """),
                {"embedding": vec_str, "model": model, "threshold": settings.semantic_cache_threshold},
            )
            row = result.fetchone()
            if row:
                await conn.execute(
                    text("UPDATE semantic_cache SET hit_count = hit_count + 1 WHERE model = :model AND embedding <=> :embedding::vector < :dist"),
                    {"model": model, "embedding": vec_str, "dist": 1 - settings.semantic_cache_threshold},
                )
                await conn.commit()
                return row[0]
    except Exception:
        pass
    return None


async def set(model: str, messages: list, response: dict, ttl_seconds: int | None = None) -> None:
    settings = get_settings()
    last_user = _last_user_message(messages)
    if not last_user or _is_time_sensitive(last_user) or _is_context_reference(last_user):
        return
    try:
        embedding = _embed(last_user)
        vec_str = "[" + ",".join(f"{v:.6f}" for v in embedding) + "]"
        prompt_hash = hashlib.sha256(last_user.encode()).hexdigest()
        expires_at = None
        if ttl_seconds or settings.semantic_cache_ttl_seconds:
            ttl = ttl_seconds or settings.semantic_cache_ttl_seconds
            expires_at = datetime.now(UTC) + timedelta(seconds=ttl)

        engine = await get_engine()
        async with engine.connect() as conn:
            await conn.execute(
                text("""
                    INSERT INTO semantic_cache (prompt_hash, embedding, model, request_body, response_body, expires_at)
                    VALUES (:hash, :emb::vector, :model, :req::jsonb, :resp::jsonb, :expires)
                    ON CONFLICT DO NOTHING
                """),
                {
                    "hash": prompt_hash,
                    "emb": vec_str,
                    "model": model,
                    "req": json.dumps([m if isinstance(m, dict) else m.model_dump() for m in messages]),
                    "resp": json.dumps(response),
                    "expires": expires_at,
                },
            )
            await conn.commit()
    except Exception:
        pass
