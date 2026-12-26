"""
Core routing logic.
Selects provider + model based on classifier tier, rules, and provider health.
Implements fallback chain on 429/5xx.
"""
import time
import asyncio
import litellm
from typing import AsyncIterator
from app.models import (
    ChatCompletionRequest, ClassifierResult, RoutingDecision,
    RoutingMethod, RoutingTier, Message, TraceRecord,
)
from app.providers.registry import get_providers_for_tier, get_provider_by_model, calculate_cost
from app.rules.engine import RuleDecision
from app.cache import exact as exact_cache, semantic as semantic_cache
from app.telemetry import metrics
import structlog

logger = structlog.get_logger()

# Projected cost baseline: Opus 4.5 price (most expensive model)
_OPUS_COST_PER_M_INPUT = 15.0
_OPUS_COST_PER_M_OUTPUT = 75.0

litellm.drop_params = True
litellm.set_verbose = False


def _projected_opus_cost(prompt_tokens: int, completion_tokens: int) -> float:
    return (
        prompt_tokens * _OPUS_COST_PER_M_INPUT / 1_000_000
        + completion_tokens * _OPUS_COST_PER_M_OUTPUT / 1_000_000
    )


def _tier_from_rule_max(tier: RoutingTier, max_tier: RoutingTier | None) -> RoutingTier:
    if max_tier is None:
        return tier
    order = [RoutingTier.SMALL, RoutingTier.MEDIUM, RoutingTier.LARGE]
    if order.index(tier) > order.index(max_tier):
        return max_tier
    return tier


async def _call_provider(
    model_id: str,
    messages: list[Message],
    request: ChatCompletionRequest,
    stream: bool,
) -> tuple[dict, int, int, int]:
    """Call LiteLLM. Returns (response_dict, prompt_tokens, completion_tokens, ttft_ms)."""
    msg_dicts = [
        {"role": m.role if hasattr(m, "role") else m.get("role"),
         "content": m.content if hasattr(m, "content") else m.get("content")}
        for m in messages
    ]
    kwargs = dict(
        model=model_id,
        messages=msg_dicts,
        stream=stream,
        temperature=request.temperature,
        max_tokens=request.max_tokens,
    )
    if request.tools:
        kwargs["tools"] = request.tools
    if request.response_format:
        kwargs["response_format"] = request.response_format

    t0 = time.perf_counter()
    ttft_ms = 0

    if stream:
        # Collect stream and measure TTFT
        response = await litellm.acompletion(**kwargs)
        return response, 0, 0, ttft_ms

    response = await litellm.acompletion(**kwargs)
    ttft_ms = int((time.perf_counter() - t0) * 1000)
    usage = getattr(response, "usage", None)
    prompt_tokens = getattr(usage, "prompt_tokens", 0) if usage else 0
    completion_tokens = getattr(usage, "completion_tokens", 0) if usage else 0
    return response, prompt_tokens, completion_tokens, ttft_ms


async def route(
    request: ChatCompletionRequest,
    classifier: ClassifierResult,
    optimization_messages: list[Message],
    rule_decision: RuleDecision,
    trace: TraceRecord,
) -> tuple[dict, RoutingDecision]:
    t_start = time.perf_counter()

    # Step 1: check exact cache (L1)
    cached = await exact_cache.get(request.model, request.messages, request.tools)
    if cached:
        decision = RoutingDecision(
            method=RoutingMethod.SEMANTIC_CACHE,
            provider="cache",
            model_id="cache",
            tier=classifier.tier,
            cache_hit=True,
            cache_level="exact",
        )
        metrics.cache_hits_total.labels(level="exact").inc()
        trace.cache_hit = True
        trace.cache_level = "exact"
        trace.method = RoutingMethod.SEMANTIC_CACHE
        return cached, decision

    # Step 2: check semantic cache (L2)
    sem_cached = await semantic_cache.get(request.model, request.messages)
    if sem_cached:
        decision = RoutingDecision(
            method=RoutingMethod.SEMANTIC_CACHE,
            provider="cache",
            model_id="cache",
            tier=classifier.tier,
            cache_hit=True,
            cache_level="semantic",
        )
        metrics.cache_hits_total.labels(level="semantic").inc()
        trace.cache_hit = True
        trace.cache_level = "semantic"
        trace.method = RoutingMethod.SEMANTIC_CACHE
        return sem_cached, decision

    # Step 3: determine effective tier (apply max_tier rule)
    effective_tier = _tier_from_rule_max(classifier.tier, rule_decision.max_tier)

    requires_tools = bool(request.tools)
    has_vision = any(
        isinstance(msg.content, list) and any(
            isinstance(b, dict) and b.get("type") == "image_url" for b in msg.content
        )
        for msg in request.messages
    )

    # Step 4: get candidate providers for tier
    candidates = get_providers_for_tier(
        effective_tier,
        requires_tools=requires_tools,
        requires_vision=has_vision,
        prompt_tokens=classifier.original_tokens,
    )

    # Fallback chain: if no candidates at requested tier, escalate
    if not candidates:
        for fallback_tier in [RoutingTier.MEDIUM, RoutingTier.LARGE]:
            candidates = get_providers_for_tier(fallback_tier, requires_tools=requires_tools)
            if candidates:
                effective_tier = fallback_tier
                break

    if not candidates:
        raise RuntimeError("No available providers found")

    # Step 5: try candidates in order (cheapest first)
    last_error = None
    for provider in candidates:
        try:
            response, prompt_tokens, completion_tokens, ttft_ms = await _call_provider(
                provider.model_id,
                optimization_messages,
                request,
                request.stream,
            )

            total_latency_ms = int((time.perf_counter() - t_start) * 1000)
            actual_cost = calculate_cost(provider, prompt_tokens, completion_tokens)
            projected_cost = _projected_opus_cost(prompt_tokens, completion_tokens)

            response_dict = response.model_dump() if hasattr(response, "model_dump") else dict(response)

            # Write to caches (background)
            asyncio.create_task(exact_cache.set(request.model, request.messages, response_dict, request.tools))
            asyncio.create_task(semantic_cache.set(provider.model_id, request.messages, response_dict))

            # Update metrics
            method_val = RoutingMethod.SMALL_CLOUD if effective_tier == RoutingTier.SMALL else \
                         RoutingMethod.MEDIUM_CLOUD if effective_tier == RoutingTier.MEDIUM else \
                         RoutingMethod.LARGE_CLOUD
            metrics.requests_total.labels(
                method=str(method_val), tier=effective_tier,
                provider=provider.provider, model=provider.model_id, cache_hit=False
            ).inc()
            metrics.cost_actual.labels(provider=provider.provider, model=provider.model_id, tag=trace.tag or "").inc(actual_cost)
            metrics.cost_saved.labels(provider=provider.provider, model=provider.model_id).inc(max(0, projected_cost - actual_cost))
            metrics.latency_seconds.labels(method=str(method_val), provider=provider.provider, model=provider.model_id).observe(total_latency_ms / 1000)
            metrics.ttft_seconds.labels(provider=provider.provider, model=provider.model_id).observe(ttft_ms / 1000)
            metrics.tokens_input.labels(provider=provider.provider, model=provider.model_id).inc(prompt_tokens)
            metrics.tokens_output.labels(provider=provider.provider, model=provider.model_id).inc(completion_tokens)

            # Update trace
            trace.method = method_val
            trace.provider = provider.provider
            trace.model = provider.model_id
            trace.prompt_tokens = prompt_tokens
            trace.completion_tokens = completion_tokens
            trace.ttft_ms = ttft_ms
            trace.total_latency_ms = total_latency_ms
            trace.actual_usd = actual_cost
            trace.projected_usd = projected_cost
            trace.saved_usd = max(0, projected_cost - actual_cost)
            trace.finish_reason = response_dict.get("choices", [{}])[0].get("finish_reason", "")

            decision = RoutingDecision(
                method=method_val,
                provider=provider.provider,
                model_id=provider.model_id,
                tier=effective_tier,
                rules_applied=rule_decision.rules_applied,
            )
            return response_dict, decision

        except Exception as e:
            last_error = e
            logger.warning("provider_failed", provider=provider.provider, model=provider.model_id, error=str(e))
            metrics.errors_total.labels(provider=provider.provider, error_type=type(e).__name__).inc()
            continue

    raise RuntimeError(f"All providers failed. Last error: {last_error}")
