"""
L1 exact-match cache backed by Redis.
Key: sha256(model + system_prompt + serialized_messages).
Hit rate: low but zero-latency (~microseconds).
"""
import hashlib
import json
import redis.asyncio as aioredis
from typing import Optional
from app.config import get_settings

_redis: Optional[aioredis.Redis] = None


async def get_client() -> aioredis.Redis:
    global _redis
    if _redis is None:
        settings = get_settings()
        _redis = aioredis.from_url(settings.redis_url, decode_responses=True)
    return _redis


def _make_key(model: str, messages: list, tools: list | None = None) -> str:
    payload = json.dumps(
        {"model": model, "messages": [m if isinstance(m, dict) else m.model_dump() for m in messages],
         "tools": tools},
        sort_keys=True,
        ensure_ascii=False,
    )
    return "llmgw:exact:" + hashlib.sha256(payload.encode()).hexdigest()


async def get(model: str, messages: list, tools: list | None = None) -> Optional[dict]:
    try:
        client = await get_client()
        key = _make_key(model, messages, tools)
        raw = await client.get(key)
        if raw:
            return json.loads(raw)
    except Exception:
        pass
    return None


async def set(
    model: str,
    messages: list,
    response: dict,
    tools: list | None = None,
    ttl: int | None = None,
) -> None:
    try:
        settings = get_settings()
        client = await get_client()
        key = _make_key(model, messages, tools)
        ttl = ttl or settings.exact_cache_ttl_seconds
        await client.setex(key, ttl, json.dumps(response))
    except Exception:
        pass
