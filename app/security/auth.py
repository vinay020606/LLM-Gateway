"""
API key authentication (opt-in via settings.auth_enabled).

Keys are stored as SHA-256 hashes — the raw key is shown once at creation
and never stored. Each key maps to a user_id used for budget tracking.

Usage:
  curl -H "Authorization: Bearer llmgw_yourkey" http://localhost:8080/v1/chat/completions

Create a key:
  POST /admin/api-keys  {"description": "my app"}
  → {"key": "llmgw_...", "user_id": "key_<id>", "key_id": "<uuid>"}
"""
import hashlib
import secrets
from fastapi import Header, HTTPException
from app.db import get_engine
from app.config import get_settings
from sqlalchemy import text


def _hash_key(raw_key: str) -> str:
    return hashlib.sha256(raw_key.encode()).hexdigest()


async def require_api_key(authorization: str | None = Header(None)) -> str | None:
    """
    FastAPI dependency. Returns resolved user_id from key, or None if auth disabled.
    Raises 401 when auth is enabled and the key is missing/invalid.
    """
    settings = get_settings()
    if not settings.auth_enabled:
        return None

    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Missing Authorization: Bearer <key>")

    raw_key = authorization.removeprefix("Bearer ").strip()
    key_hash = _hash_key(raw_key)

    try:
        engine = await get_engine()
        async with engine.connect() as conn:
            row = (await conn.execute(
                text("SELECT user_id FROM api_keys WHERE key_hash = :h AND is_active = TRUE"),
                {"h": key_hash},
            )).fetchone()
        if not row:
            raise HTTPException(status_code=401, detail="Invalid or revoked API key")
        return row[0]
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(status_code=503, detail="Auth service unavailable")


def generate_key() -> tuple[str, str]:
    """Return (raw_key, key_hash). Store only the hash."""
    raw = "llmgw_" + secrets.token_urlsafe(32)
    return raw, _hash_key(raw)
