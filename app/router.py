"""
Core routing logic.
Selects provider + model based on classifier tier, rules, and provider health.
Implements fallback chain on 429/5xx.

Streaming path (route_stream):
  - Cache hit  → yields stored response as single SSE chunk + [DONE]
  - Cache miss → forwards LiteLLM async generator chunk-by-chunk to caller,
                 accumulates full content, then writes cache + metrics on [DONE]
"""
import json
import time
import asyncio
import litellm
from typing import AsyncGenerator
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
        # Return raw LiteLLM async generator — caller iterates it
        response = await litellm.acompletion(**kwargs)
        return response, 0, 0, ttft_ms

    response = await litellm.acompletion(**kwargs)
    ttft_ms = int((time.perf_counter() - t0) * 1000)
    usage = getattr(response, "usage", None)
    prompt_tokens = getattr(usage, "prompt_tokens", 0) if usage else 0
    completion_tokens = getattr(usage, "completion_tokens", 0) if usage else 0
    return response, prompt_tokens, completion_tokens, ttft_ms


def _build_kwargs(model_id: str, messages: list[Message], request: ChatCompletionRequest, stream: bool) -> dict:
    msg_dicts = [
        {"role": m.role if hasattr(m, "role") else m.get("role"),
         "content": m.content if hasattr(m, "content") else m.get("content")}
        for m in messages
    ]
    kwargs = dict(model=model_id, messages=msg_dicts, stream=stream,
                  temperature=request.temperature, max_tokens=request.max_tokens)
    if request.tools:
        kwargs["tools"] = request.tools
    if request.response_format:
        kwargs["response_format"] = request.response_format
    return kwargs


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


async def route_stream(
    request: ChatCompletionRequest,
    classifier: ClassifierResult,
    optimization_messages: list[Message],
    rule_decision: RuleDecision,
    trace: TraceRecord,
) -> AsyncGenerator[str, None]:
    """
    Streaming route: yields SSE-formatted strings directly to the caller.

    Cache hit path:
        Stored response is yielded as a single data chunk then [DONE].
        No LLM call is made.

    Cache miss path:
        LiteLLM async generator is iterated chunk-by-chunk.
        Each chunk is forwarded immediately (low TTFT).
        On [DONE]:  full content is reconstructed → cache write (background)
                    usage block extracted → cost + metrics + trace updated
    """
    t_start = time.perf_counter()

    # ── L1 exact cache ────────────────────────────────────────────────────────
    cached = await exact_cache.get(request.model, request.messages, request.tools)
    if cached:
        trace.cache_hit = True
        trace.cache_level = "exact"
        trace.method = RoutingMethod.SEMANTIC_CACHE
        metrics.cache_hits_total.labels(level="exact").inc()
        yield f"data: {json.dumps(cached)}\n\n"
        yield "data: [DONE]\n\n"
        return

    # ── L2 semantic cache ──────────────────────────────────────────────────────
    sem_cached = await semantic_cache.get(request.model, request.messages)
    if sem_cached:
        trace.cache_hit = True
        trace.cache_level = "semantic"
        trace.method = RoutingMethod.SEMANTIC_CACHE
        metrics.cache_hits_total.labels(level="semantic").inc()
        yield f"data: {json.dumps(sem_cached)}\n\n"
        yield "data: [DONE]\n\n"
        return

    # ── Provider selection ─────────────────────────────────────────────────────
    effective_tier = _tier_from_rule_max(classifier.tier, rule_decision.max_tier)
    requires_tools = bool(request.tools)
    has_vision = any(
        isinstance(msg.content, list) and any(
            isinstance(b, dict) and b.get("type") == "image_url" for b in msg.content
        )
        for msg in request.messages
    )
    candidates = get_providers_for_tier(effective_tier, requires_tools=requires_tools,
                                        requires_vision=has_vision, prompt_tokens=classifier.original_tokens)
    if not candidates:
        for fallback_tier in [RoutingTier.MEDIUM, RoutingTier.LARGE]:
            candidates = get_providers_for_tier(fallback_tier, requires_tools=requires_tools)
            if candidates:
                effective_tier = fallback_tier
                break
    if not candidates:
        raise RuntimeError("No available providers found")

    # ── Try providers with fallback ────────────────────────────────────────────
    last_error = None
    for provider in candidates:
        try:
            kwargs = _build_kwargs(provider.model_id, optimization_messages, request, stream=True)
            t0 = time.perf_counter()
            response = await litellm.acompletion(**kwargs)

            # Accumulate full response while streaming chunks to caller
            accumulated: list[str] = []
            prompt_tokens = completion_tokens = ttft_ms = 0
            first_chunk = True
            last_chunk_dict: dict = {}

            async for chunk in response:
                if first_chunk:
                    ttft_ms = int((time.perf_counter() - t0) * 1000)
                    first_chunk = False

                chunk_dict = chunk.model_dump() if hasattr(chunk, "model_dump") else dict(chunk)
                last_chunk_dict = chunk_dict

                # Accumulate content delta
                delta = (chunk_dict.get("choices") or [{}])[0].get("delta") or {}
                if delta.get("content"):
                    accumulated.append(delta["content"])

                # Usage block arrives in final chunk (OpenAI/Anthropic both send it)
                usage = chunk_dict.get("usage") or {}
                if usage:
                    prompt_tokens = usage.get("prompt_tokens", prompt_tokens)
                    completion_tokens = usage.get("completion_tokens", completion_tokens)

                yield f"data: {json.dumps(chunk_dict)}\n\n"

            yield "data: [DONE]\n\n"

            # ── Post-stream bookkeeping ────────────────────────────────────────
            total_latency_ms = int((time.perf_counter() - t_start) * 1000)
            actual_cost = calculate_cost(provider, prompt_tokens, completion_tokens)
            projected_cost = _projected_opus_cost(prompt_tokens, completion_tokens)

            # Reconstruct a cacheable non-streaming response object
            reconstructed = {
                "id": last_chunk_dict.get("id", ""),
                "object": "chat.completion",
                "model": provider.model_id,
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": "".join(accumulated)},
                    "finish_reason": (last_chunk_dict.get("choices") or [{}])[0].get("finish_reason", "stop"),
                }],
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": prompt_tokens + completion_tokens,
                },
            }
            asyncio.create_task(exact_cache.set(request.model, request.messages, reconstructed, request.tools))
            asyncio.create_task(semantic_cache.set(provider.model_id, request.messages, reconstructed))

            # Metrics
            method_val = (RoutingMethod.SMALL_CLOUD if effective_tier == RoutingTier.SMALL else
                          RoutingMethod.MEDIUM_CLOUD if effective_tier == RoutingTier.MEDIUM else
                          RoutingMethod.LARGE_CLOUD)
            metrics.requests_total.labels(
                method=str(method_val), tier=effective_tier,
                provider=provider.provider, model=provider.model_id, cache_hit=False,
            ).inc()
            metrics.cost_actual.labels(provider=provider.provider, model=provider.model_id, tag=trace.tag or "").inc(actual_cost)
            metrics.cost_saved.labels(provider=provider.provider, model=provider.model_id).inc(max(0, projected_cost - actual_cost))
            metrics.latency_seconds.labels(method=str(method_val), provider=provider.provider, model=provider.model_id).observe(total_latency_ms / 1000)
            metrics.ttft_seconds.labels(provider=provider.provider, model=provider.model_id).observe(ttft_ms / 1000)
            metrics.tokens_input.labels(provider=provider.provider, model=provider.model_id).inc(prompt_tokens)
            metrics.tokens_output.labels(provider=provider.provider, model=provider.model_id).inc(completion_tokens)

            # Trace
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
            trace.finish_reason = reconstructed["choices"][0]["finish_reason"]
            return

        except Exception as e:
            last_error = e
            logger.warning("stream_provider_failed", provider=provider.provider, model=provider.model_id, error=str(e))
            metrics.errors_total.labels(provider=provider.provider, error_type=type(e).__name__).inc()
            continue

    raise RuntimeError(f"All stream providers failed. Last error: {last_error}")
