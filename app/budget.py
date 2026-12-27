"""
Per-user budget enforcement and rate limiting.

Two controls per user_id, both backed by Redis with 24-hour rolling windows:

  1. Spend cap    — daily USD spend limit (default from settings)
                    Hard stop: request blocked when limit exceeded
  2. Rate limit   — requests per minute (default 60 rpm)
                    Hard stop: request blocked when exceeded

Keys:
  llmgw:budget:spend:{user_id}  → float (USD spent today), TTL 86400s
  llmgw:budget:rpm:{user_id}    → int   (requests this minute), TTL 60s
"""
import time
import redis.asyncio as aioredis
from typing import Optional
from app.config import get_settings

_SPEND_PREFIX = "llmgw:budget:spend:"
_RPM_PREFIX = "llmgw:budget:rpm:"
_DEFAULT_RPM_LIMIT = 60

_redis: Optional[aioredis.Redis] = None


async def _client() -> aioredis.Redis:
    global _redis
    if _redis is None:
        _redis = aioredis.from_url(get_settings().redis_url, decode_responses=True)
    return _redis


async def check_and_reserve(user_id: str, estimated_tokens: int) -> tuple[bool, str]:
    """
    Check both spend cap and rate limit before routing the request.
    Returns (allowed, reason). Reason is empty string when allowed.
    """
    if not user_id:
        return True, ""

    try:
        client = await _client()
        settings = get_settings()

        # Rate limit check (requests per minute)
        rpm_key = _RPM_PREFIX + user_id
        rpm = await client.incr(rpm_key)
        if rpm == 1:
            await client.expire(rpm_key, 60)
        if rpm > _DEFAULT_RPM_LIMIT:
            return False, f"rate_limit_exceeded: {rpm}/{_DEFAULT_RPM_LIMIT} rpm"

        # Spend cap check
        spend_key = _SPEND_PREFIX + user_id
        raw = await client.get(spend_key)
        current_spend = float(raw) if raw else 0.0
        if current_spend >= settings.default_user_budget_usd:
            return False, f"budget_exceeded: ${current_spend:.4f}/${settings.default_user_budget_usd:.2f} daily limit"

    except Exception:
        # Redis down — fail open (don't block requests due to budget service failure)
        pass

    return True, ""


async def record_spend(user_id: str, actual_usd: float) -> float:
    """
    Increment user's daily spend counter. Returns new total spend.
    TTL is set to 24 hours on first write; subsequent writes only increment.
    """
    if not user_id or actual_usd <= 0:
        return 0.0

    try:
        client = await _client()
        spend_key = _SPEND_PREFIX + user_id
        # INCRBYFLOAT is atomic; set TTL only on first write
        new_total = await client.incrbyfloat(spend_key, actual_usd)
        if new_total == actual_usd:
            await client.expire(spend_key, 86400)
        return float(new_total)
    except Exception:
        return 0.0


async def get_spend(user_id: str) -> dict:
    """Return current spend and rate limit status for a user."""
    if not user_id:
        return {}
    try:
        client = await _client()
        settings = get_settings()
        raw_spend = await client.get(_SPEND_PREFIX + user_id)
        raw_rpm = await client.get(_RPM_PREFIX + user_id)
        spent = float(raw_spend) if raw_spend else 0.0
        rpm = int(raw_rpm) if raw_rpm else 0
        return {
            "user_id": user_id,
            "daily_spend_usd": round(spent, 6),
            "daily_limit_usd": settings.default_user_budget_usd,
            "remaining_usd": round(max(0, settings.default_user_budget_usd - spent), 6),
            "requests_this_minute": rpm,
            "rpm_limit": _DEFAULT_RPM_LIMIT,
        }
    except Exception:
        return {}
