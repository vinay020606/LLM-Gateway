"""
FastAPI entrypoint — OpenAI-compatible /v1/chat/completions.
Zero app changes required: just swap the base URL.
"""
import os
import asyncio
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, Request, Header, Query, Depends
from fastapi.responses import JSONResponse, StreamingResponse, HTMLResponse
from prometheus_client import generate_latest, CONTENT_TYPE_LATEST
from starlette.responses import Response
import structlog

from app.config import get_settings
from app.models import ChatCompletionRequest, FeedbackRequest, ApiKeyCreateRequest
from app.proxy import handle, handle_stream
from app.rules.engine import load_rules
from app.db import close_engine
from app.security.auth import require_api_key, generate_key

logger = structlog.get_logger()


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    # Set provider API keys for LiteLLM
    if settings.anthropic_api_key:
        os.environ["ANTHROPIC_API_KEY"] = settings.anthropic_api_key
    if settings.openai_api_key:
        os.environ["OPENAI_API_KEY"] = settings.openai_api_key
    if settings.gemini_api_key:
        os.environ["GEMINI_API_KEY"] = settings.gemini_api_key
    if settings.mistral_api_key:
        os.environ["MISTRAL_API_KEY"] = settings.mistral_api_key

    # Load routing rules from DB
    await load_rules()
    logger.info("llm_gateway_started", port=settings.gateway_port)
    yield
    await close_engine()


app = FastAPI(
    title="LLM Gateway",
    description="Universal LLM proxy with intelligent routing, semantic caching, token optimization, and observability.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.post("/v1/chat/completions")
async def chat_completions(
    body: ChatCompletionRequest,
    x_user_id: str | None = Header(None),
    x_session_id: str | None = Header(None),
    x_tag: str | None = Header(None),
    x_latency_critical: str | None = Header(None),
    traceparent: str | None = Header(None),  # W3C distributed trace context
    resolved_user: str | None = Depends(require_api_key),
):
    # Auth-resolved user_id takes precedence over header (when auth enabled)
    if resolved_user:
        body.user_id = resolved_user
    elif x_user_id:
        body.user_id = x_user_id

    if x_session_id:
        body.session_id = x_session_id
    if x_tag:
        body.tag = x_tag
    if x_latency_critical and x_latency_critical.lower() == "true":
        body.latency_critical = True

    # Streaming path: returns SSE chunks as they arrive from the LLM.
    # Cache hits are served as a single chunk + [DONE] (no LLM call).
    # All bookkeeping (cost, trace, cache write) runs in background after [DONE].
    if body.stream:
        return StreamingResponse(
            handle_stream(body, parent_trace_id=traceparent),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",   # disables nginx proxy buffering
                "Connection": "keep-alive",
            },
        )

    try:
        response = await handle(body, parent_trace_id=traceparent)
        return JSONResponse(content=response)
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        logger.error("unhandled_error", error=str(e))
        raise HTTPException(status_code=500, detail="Internal gateway error")


@app.get("/metrics")
async def metrics():
    from app.telemetry.metrics import REGISTRY
    data = generate_latest(REGISTRY)
    return Response(content=data, media_type=CONTENT_TYPE_LATEST)


@app.get("/health")
async def health():
    return {"status": "ok", "version": "1.0.0"}


@app.post("/admin/rules/reload")
async def reload_rules():
    await load_rules()
    return {"status": "reloaded"}


@app.get("/admin/budget/{user_id}")
async def user_budget(user_id: str):
    from app.budget import get_spend
    data = await get_spend(user_id)
    if not data:
        raise HTTPException(status_code=404, detail="User not found or no spend recorded")
    return data


@app.get("/admin")
async def admin_ui():
    from app.admin.ui import ADMIN_HTML
    return HTMLResponse(content=ADMIN_HTML)


@app.get("/admin/spend")
async def spend_dashboard(
    period: str = Query("24h", description="1h | 24h | 7d | 30d"),
    by: str = Query("user", description="user | model | provider | tier | tag"),
):
    from app.admin.spend import get_spend
    try:
        return await get_spend(period=period, by=by)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/admin/circuit-breakers")
async def circuit_breaker_status():
    from app.providers.circuit_breaker import get_status
    return await get_status()


@app.get("/admin/session/{session_id}/summary")
async def get_session_summary(session_id: str):
    """Inspect the cached summary for a session."""
    from app.optimizer.sliding_window import _load_state
    state = await _load_state(session_id)
    if not state:
        raise HTTPException(status_code=404, detail="No summary cached for this session")
    return state


@app.delete("/admin/session/{session_id}/summary")
async def invalidate_session_summary(session_id: str):
    """Force re-summarization on next request for this session."""
    import redis.asyncio as aioredis
    from app.config import get_settings
    client = aioredis.from_url(get_settings().redis_url, decode_responses=True)
    deleted = await client.delete(f"llmgw:summary:{session_id}")
    return {"deleted": bool(deleted), "session_id": session_id}


@app.get("/admin/providers")
async def list_providers():
    from app.providers.registry import _DEFAULT_PROVIDERS
    return [
        {"provider": p.provider, "model_id": p.model_id, "tier": p.tier,
         "cost_per_m_input": p.cost_per_m_input, "context_window": p.context_window}
        for p in _DEFAULT_PROVIDERS
    ]


@app.post("/v1/feedback")
async def submit_feedback(body: FeedbackRequest):
    """Record user feedback (thumbs-up/down or 1-5 rating) for a trace."""
    from app.db import get_engine
    from app.telemetry.metrics import user_feedback_total
    from sqlalchemy import text
    try:
        engine = await get_engine()
        async with engine.begin() as conn:
            await conn.execute(text("""
                INSERT INTO feedback (trace_id, user_id, rating, comment)
                VALUES (:trace_id, :user_id, :rating, :comment)
            """), {
                "trace_id": body.trace_id,
                "user_id": None,  # populated from auth when enabled
                "rating": body.rating,
                "comment": body.comment,
            })
        user_feedback_total.labels(rating=str(body.rating)).inc()
        return {"status": "recorded", "trace_id": body.trace_id}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/admin/judge/stats")
async def judge_stats(period: str = Query("24h", description="1h | 24h | 7d")):
    """Aggregate LLM-as-judge scores — exposes the underrouting signal."""
    from app.db import get_engine
    from sqlalchemy import text
    period_map = {"1h": "1 hour", "24h": "24 hours", "7d": "7 days"}
    interval = period_map.get(period, "24 hours")
    try:
        engine = await get_engine()
        async with engine.connect() as conn:
            row = (await conn.execute(text(f"""
                SELECT
                    COUNT(*)                                          AS total_evaluations,
                    SUM(CASE WHEN flagged THEN 1 ELSE 0 END)         AS flagged_count,
                    ROUND(AVG(score)::numeric, 2)                    AS avg_score,
                    ROUND(MIN(score)::numeric, 2)                    AS min_score,
                    ROUND(MAX(score)::numeric, 2)                    AS max_score,
                    ROUND(
                        SUM(CASE WHEN flagged THEN 1 ELSE 0 END)::numeric
                        / NULLIF(COUNT(*), 0) * 100, 1
                    )                                                 AS underroute_pct
                FROM judge_scores
                WHERE created_at > NOW() - INTERVAL '{interval}'
            """))).fetchone()

            by_model = (await conn.execute(text(f"""
                SELECT model_id,
                       COUNT(*) AS evals,
                       ROUND(AVG(score)::numeric, 2) AS avg_score,
                       SUM(CASE WHEN flagged THEN 1 ELSE 0 END) AS flagged
                FROM judge_scores
                WHERE created_at > NOW() - INTERVAL '{interval}'
                GROUP BY model_id
                ORDER BY avg_score
            """))).fetchall()

        return {
            "period": period,
            "summary": {
                "total_evaluations": int(row.total_evaluations or 0),
                "flagged_count": int(row.flagged_count or 0),
                "avg_score": float(row.avg_score or 0),
                "min_score": float(row.min_score or 0),
                "max_score": float(row.max_score or 0),
                "underroute_pct": float(row.underroute_pct or 0),
            },
            "by_model": [
                {"model": r.model_id, "evals": r.evals,
                 "avg_score": float(r.avg_score or 0), "flagged": r.flagged}
                for r in by_model
            ],
            "note": "flagged = score < 6.0 (potential underrouting — complex prompt sent to small model)",
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/admin/api-keys")
async def create_api_key(body: ApiKeyCreateRequest):
    """Create a new API key. The raw key is returned ONCE — only the hash is stored."""
    from app.db import get_engine
    from sqlalchemy import text
    import uuid
    raw_key, key_hash = generate_key()
    key_id = str(uuid.uuid4())
    user_id = f"key_{key_id[:8]}"
    try:
        engine = await get_engine()
        async with engine.begin() as conn:
            await conn.execute(text("""
                INSERT INTO api_keys (id, key_hash, user_id, description)
                VALUES (:id, :hash, :user_id, :desc)
            """), {"id": key_id, "hash": key_hash, "user_id": user_id, "desc": body.description})
        return {"key": raw_key, "user_id": user_id, "key_id": key_id,
                "warning": "Save this key — it will not be shown again"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/admin/api-keys/{key_id}")
async def revoke_api_key(key_id: str):
    """Revoke an API key by ID."""
    from app.db import get_engine
    from sqlalchemy import text
    try:
        engine = await get_engine()
        async with engine.begin() as conn:
            result = await conn.execute(
                text("UPDATE api_keys SET is_active = FALSE WHERE id = :id"),
                {"id": key_id}
            )
        return {"revoked": result.rowcount > 0, "key_id": key_id}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
