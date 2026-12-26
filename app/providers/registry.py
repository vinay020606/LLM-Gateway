"""
Provider registry — loaded from DB at startup, cached in-process.
Tracks health state in Redis (60s TTL).
"""
import asyncio
import json
import time
from dataclasses import dataclass, field
from typing import Optional
from app.models import RoutingTier


@dataclass
class Provider:
    provider: str
    model_id: str
    display_name: str
    tier: RoutingTier
    cost_per_m_input: float
    cost_per_m_output: float
    context_window: int
    supports_tools: bool = False
    supports_vision: bool = False
    is_active: bool = True


# In-memory registry — populated from DB at startup
_registry: list[Provider] = []

# Fallback hardcoded providers if DB is unavailable
_DEFAULT_PROVIDERS: list[Provider] = [
    Provider("anthropic", "claude-haiku-4-5",   "Claude Haiku 4.5",   RoutingTier.SMALL,  0.80,  4.00,  200000, True,  False),
    Provider("openai",    "gpt-4o-mini",         "GPT-4o mini",        RoutingTier.SMALL,  0.15,  0.60,  128000, True,  True),
    Provider("google",    "gemini/gemini-2.0-flash", "Gemini 2.0 Flash", RoutingTier.SMALL, 0.10, 0.40, 1000000, True,  True),
    Provider("anthropic", "claude-sonnet-4-5",   "Claude Sonnet 4.5",  RoutingTier.MEDIUM, 3.00, 15.00,  200000, True,  True),
    Provider("openai",    "gpt-4o",              "GPT-4o",             RoutingTier.MEDIUM, 2.50, 10.00,  128000, True,  True),
    Provider("anthropic", "claude-opus-4-5",     "Claude Opus 4.5",    RoutingTier.LARGE, 15.00, 75.00,  200000, True,  True),
    Provider("mistral",   "codestral/codestral-latest", "Codestral", RoutingTier.SPECIALIZED, 1.00, 3.00, 32000, True, False),
]


def get_providers_for_tier(
    tier: RoutingTier,
    requires_tools: bool = False,
    requires_vision: bool = False,
    prompt_tokens: int = 0,
) -> list[Provider]:
    source = _registry if _registry else _DEFAULT_PROVIDERS
    result = []
    for p in source:
        if not p.is_active:
            continue
        if p.tier != tier:
            continue
        if requires_tools and not p.supports_tools:
            continue
        if requires_vision and not p.supports_vision:
            continue
        if prompt_tokens > 0 and p.context_window < prompt_tokens + 512:
            continue
        result.append(p)
    # Sort cheapest first
    return sorted(result, key=lambda x: x.cost_per_m_input)


def get_provider_by_model(model_id: str) -> Optional[Provider]:
    source = _registry if _registry else _DEFAULT_PROVIDERS
    return next((p for p in source if p.model_id == model_id), None)


def calculate_cost(provider: Provider, prompt_tokens: int, completion_tokens: int) -> float:
    return (
        prompt_tokens * provider.cost_per_m_input / 1_000_000
        + completion_tokens * provider.cost_per_m_output / 1_000_000
    )
