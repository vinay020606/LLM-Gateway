"""
FastAPI entrypoint — OpenAI-compatible /v1/chat/completions.
Zero app changes required: just swap the base URL.
"""
import os
import asyncio
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, Request, Header, Query
from fastapi.responses import JSONResponse, StreamingResponse, HTMLResponse
from prometheus_client import generate_latest, CONTENT_TYPE_LATEST
from starlette.responses import Response
import structlog

from app.config import get_settings
from app.models import ChatCompletionRequest
from app.proxy import handle, handle_stream
from app.rules.engine import load_rules
from app.db import close_engine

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
):
    # Inject gateway headers into request
    if x_user_id:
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
            handle_stream(body),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",   # disables nginx proxy buffering
                "Connection": "keep-alive",
            },
        )

    try:
        response = await handle(body)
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
