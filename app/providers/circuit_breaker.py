"""
Circuit breaker for LLM providers.

Tracks consecutive failures per provider in Redis.
After FAILURE_THRESHOLD failures within the TTL window, the circuit OPENS
and the provider is excluded from routing until the window resets.

States:
  CLOSED  — healthy, provider eligible for routing
  OPEN    — unhealthy, provider skipped for RECOVERY_TTL seconds
  HALF-OPEN — first request after recovery window; if it succeeds, circuit closes

Redis keys:
  llmgw:cb:failures:{provider}  → int, TTL = RECOVERY_TTL (60s)
  llmgw:cb:open:{provider}      → "1", TTL = RECOVERY_TTL (60s)
"""
import redis.asyncio as aioredis
from typing import Optional
from app.config import get_settings
import structlog

logger = structlog.get_logger()

FAILURE_THRESHOLD = 3   # failures before circuit opens
RECOVERY_TTL = 60       # seconds before circuit allows one test request

_FAIL_PREFIX = "llmgw:cb:failures:"
_OPEN_PREFIX = "llmgw:cb:open:"

_redis: Optional[aioredis.Redis] = None


async def _client() -> aioredis.Redis:
    global _redis
    if _redis is None:
        _redis = aioredis.from_url(get_settings().redis_url, decode_responses=True)
    return _redis


async def is_open(provider: str) -> bool:
    """Return True if the circuit is open (provider should be skipped)."""
    try:
        client = await _client()
        return bool(await client.get(_OPEN_PREFIX + provider))
    except Exception:
        return False  # fail-open: Redis down = assume provider healthy


async def record_failure(provider: str) -> int:
    """
    Record a provider failure. Opens the circuit when threshold is reached.
    Returns the current failure count.
    """
    try:
        client = await _client()
        fail_key = _FAIL_PREFIX + provider
        count = await client.incr(fail_key)
        if count == 1:
            await client.expire(fail_key, RECOVERY_TTL)
        if count >= FAILURE_THRESHOLD:
            open_key = _OPEN_PREFIX + provider
            await client.setex(open_key, RECOVERY_TTL, "1")
            logger.warning("circuit_opened", provider=provider, failures=count)
        return count
    except Exception:
        return 0


async def record_success(provider: str) -> None:
    """Reset failure counter on success. Closes the circuit."""
    try:
        client = await _client()
        was_open = await client.get(_OPEN_PREFIX + provider)
        await client.delete(_FAIL_PREFIX + provider, _OPEN_PREFIX + provider)
        if was_open:
            logger.info("circuit_closed", provider=provider)
    except Exception:
        pass


async def get_status() -> dict[str, dict]:
    """Return circuit status for all tracked providers."""
    try:
        client = await _client()
        fail_keys = await client.keys(_FAIL_PREFIX + "*")
        open_keys = await client.keys(_OPEN_PREFIX + "*")
        open_providers = {k.replace(_OPEN_PREFIX, "") for k in open_keys}
        result = {}
        for key in fail_keys:
            provider = key.replace(_FAIL_PREFIX, "")
            count = await client.get(key)
            ttl = await client.ttl(key)
            result[provider] = {
                "failures": int(count or 0),
                "circuit": "open" if provider in open_providers else "closed",
                "resets_in_seconds": ttl,
            }
        return result
    except Exception:
        return {}
