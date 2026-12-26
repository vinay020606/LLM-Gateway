"""
Main proxy handler — orchestrates the full request pipeline:
classify → optimize → rules → route → respond.
"""
import time
import uuid
import asyncio
from app.models import ChatCompletionRequest, TraceRecord
from app.classifier import classify
from app.optimizer import pipeline as opt_pipeline
from app.rules.engine import evaluate as evaluate_rules
from app.router import route
from app.telemetry import trace as tracer
from app.telemetry.metrics import classifier_latency_ms, compression_ratio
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
        # Stage 1: Classify on ORIGINAL messages (before any compression)
        classifier_result = classify(request)
        trace.original_tokens = classifier_result.original_tokens
        trace.composite_score = classifier_result.composite_score
        trace.tier = classifier_result.tier.value
        trace.classifier_latency_ms = int(classifier_result.latency_ms)
        classifier_latency_ms.observe(classifier_result.latency_ms)

        # Stage 2: Evaluate routing rules
        messages_text = " ".join(
            (m.content if isinstance(m.content, str) else "") for m in request.messages
        )
        rule_decision = evaluate_rules(
            messages=request.messages,
            latency_critical=request.latency_critical,
        )

        # Stage 3: Token optimization (AFTER classification)
        opt_result = await opt_pipeline.run(request, classifier_result.original_tokens)
        trace.compressed_tokens = opt_result.compressed_tokens
        trace.techniques_applied = opt_result.techniques_applied
        trace.compression_ratio = opt_result.compression_ratio
        compression_ratio.labels(tier=classifier_result.tier.value).observe(opt_result.compression_ratio)

        # Stage 4: Route and call
        response, decision = await route(
            request=request,
            classifier=classifier_result,
            optimization_messages=opt_result.compressed_messages,
            rule_decision=rule_decision,
            trace=trace,
        )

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
