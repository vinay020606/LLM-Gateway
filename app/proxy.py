"""
Main proxy handler — orchestrates the full request pipeline:
classify → optimize → rules → route → respond.

Two entry points:
  handle()        — sync (non-streaming): full response dict returned at once
  handle_stream() — streaming: async generator of SSE strings forwarded from router
"""
import json
import time
import uuid
import asyncio
from typing import AsyncGenerator
from app.models import ChatCompletionRequest, TraceRecord
from app.classifier import classify
from app.optimizer import pipeline as opt_pipeline
from app.rules.engine import evaluate as evaluate_rules
from app.router import route, route_stream
from app.security.injection import detect as detect_injection
from app.budget import check_and_reserve, record_spend
from app.judge import maybe_evaluate
from app.telemetry import trace as tracer
from app.telemetry.metrics import classifier_latency_ms, compression_ratio, injection_detections_total, budget_exceeded_total
import structlog

logger = structlog.get_logger()


async def handle(request: ChatCompletionRequest) -> dict:
    t0 = time.perf_counter()
    trace = TraceRecord(
        trace_id=str(uuid.uuid4()),
        session_id=request.session_id,
        user_id=request.user_id,
        tag=request.tag,
    )

    try:
        # Stage 1: Prompt injection detection (fast regex, < 1ms)
        inj = detect_injection(request.messages)
        trace.injection_detected = inj.detected
        trace.injection_risk = inj.risk_level
        if inj.detected:
            injection_detections_total.labels(risk_level=inj.risk_level, action=inj.action).inc()
        if inj.action == "block":
            raise ValueError(f"Request blocked: prompt injection detected (risk={inj.risk_level})")

        # Stage 2: Classify on ORIGINAL messages (before any compression)
        classifier_result = classify(request)
        trace.original_tokens = classifier_result.original_tokens
        trace.composite_score = classifier_result.composite_score
        trace.tier = classifier_result.tier.value
        trace.classifier_latency_ms = int(classifier_result.latency_ms)
        classifier_latency_ms.observe(classifier_result.latency_ms)

        # Stage 2b: Budget + rate limit check (after classification — real token count)
        allowed, reason = await check_and_reserve(request.user_id, classifier_result.original_tokens)
        if not allowed:
            budget_exceeded_total.labels(reason=reason.split(":")[0]).inc()
            raise ValueError(f"Request denied: {reason}")

        # Stage 3: Evaluate routing rules
        rule_decision = evaluate_rules(
            messages=request.messages,
            latency_critical=request.latency_critical,
        )

        # Stage 4: Token optimization (AFTER classification)
        opt_result = await opt_pipeline.run(request, classifier_result.original_tokens, classifier_result.tier)
        trace.compressed_tokens = opt_result.compressed_tokens
        trace.techniques_applied = opt_result.techniques_applied
        trace.compression_ratio = opt_result.compression_ratio
        compression_ratio.labels(tier=classifier_result.tier.value).observe(opt_result.compression_ratio)

        # Stage 5: Route and call
        response, decision = await route(
            request=request,
            classifier=classifier_result,
            optimization_messages=opt_result.compressed_messages,
            rule_decision=rule_decision,
            trace=trace,
        )

        # Record actual spend (background)
        if request.user_id and trace.actual_usd > 0:
            asyncio.create_task(record_spend(request.user_id, trace.actual_usd))

        # LLM-as-judge: 2% sample of small-tier responses (background, never blocks)
        response_content = ""
        try:
            response_content = response["choices"][0]["message"]["content"] or ""
        except Exception:
            pass
        asyncio.create_task(maybe_evaluate(
            request.messages, response_content,
            classifier_result.tier.value, trace.trace_id, trace.model,
        ))

        # Stage 5: Return response with gateway headers
        total_ms = int((time.perf_counter() - t0) * 1000)
        response["_gateway"] = {
            "trace_id": trace.trace_id,
            "tier": classifier_result.tier.value,
            "method": int(decision.method),
            "provider": decision.provider,
            "model": decision.model_id,
            "cache_hit": decision.cache_hit,
            "cache_level": decision.cache_level,
            "compression_ratio": opt_result.compression_ratio,
            "cost_usd": trace.actual_usd,
            "saved_usd": trace.saved_usd,
            "latency_ms": total_ms,
        }

    except Exception as e:
        trace.error = str(e)
        logger.error("proxy_error", error=str(e), trace_id=trace.trace_id)
        raise
    finally:
        # Always write trace (async, non-blocking)
        tracer.write_background(trace)

    return response


async def handle_stream(request: ChatCompletionRequest) -> AsyncGenerator[str, None]:
    """
    Streaming entry point.

    Runs the same classify → rules → optimize pipeline as handle(), then
    delegates to route_stream() which yields SSE-formatted chunks.

    Cache hit  → single data chunk + [DONE] (no LLM call)
    Cache miss → real-time token-by-token SSE forwarded from LiteLLM

    All bookkeeping (cache write, trace, metrics) happens inside route_stream
    after the [DONE] chunk, as background asyncio tasks — the client never waits
    for any of it.
    """
    t0 = time.perf_counter()
    trace = TraceRecord(
        trace_id=str(uuid.uuid4()),
        session_id=request.session_id,
        user_id=request.user_id,
        tag=request.tag,
    )

    try:
        # Stage 1: Prompt injection detection
        inj = detect_injection(request.messages)
        trace.injection_detected = inj.detected
        trace.injection_risk = inj.risk_level
        if inj.detected:
            injection_detections_total.labels(risk_level=inj.risk_level, action=inj.action).inc()
        if inj.action == "block":
            raise ValueError(f"Request blocked: prompt injection detected (risk={inj.risk_level})")

        # Stage 2: classify on original messages
        classifier_result = classify(request)
        trace.original_tokens = classifier_result.original_tokens
        trace.composite_score = classifier_result.composite_score
        trace.tier = classifier_result.tier.value
        trace.classifier_latency_ms = int(classifier_result.latency_ms)
        classifier_latency_ms.observe(classifier_result.latency_ms)

        # Stage 2b: budget + rate limit
        allowed, reason = await check_and_reserve(request.user_id, classifier_result.original_tokens)
        if not allowed:
            budget_exceeded_total.labels(reason=reason.split(":")[0]).inc()
            raise ValueError(f"Request denied: {reason}")

        # Stage 3: routing rules
        rule_decision = evaluate_rules(
            messages=request.messages,
            latency_critical=request.latency_critical,
        )

        # Stage 4: token optimization (after classification)
        opt_result = await opt_pipeline.run(request, classifier_result.original_tokens, classifier_result.tier)
        trace.compressed_tokens = opt_result.compressed_tokens
        trace.techniques_applied = opt_result.techniques_applied
        trace.compression_ratio = opt_result.compression_ratio
        compression_ratio.labels(tier=classifier_result.tier.value).observe(opt_result.compression_ratio)

        # Stage 4: stream — yields SSE strings, updates trace in-place
        async for chunk in route_stream(
            request=request,
            classifier=classifier_result,
            optimization_messages=opt_result.compressed_messages,
            rule_decision=rule_decision,
            trace=trace,
        ):
            yield chunk

    except Exception as e:
        trace.error = str(e)
        logger.error("proxy_stream_error", error=str(e), trace_id=trace.trace_id)
        yield f"data: {json.dumps({'error': {'message': str(e), 'type': 'gateway_error'}})}\n\n"
        yield "data: [DONE]\n\n"
    finally:
        tracer.write_background(trace)
