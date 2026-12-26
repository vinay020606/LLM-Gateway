# LLM Gateway

A production-grade LLM proxy that routes every request to the **cheapest model that can answer it** — with semantic caching, token optimization, PII detection, and full observability.

Drop-in OpenAI-compatible API. Zero app changes required: just swap the base URL.

```
POST https://your-gateway/v1/chat/completions
```

---

## Architecture

```
Your App
  │
  ▼
POST /v1/chat/completions
  │
  ├─ Stage 1: Classify (< 5ms, in-process)
  │    8-feature scorer → tier: small / medium / large
  │
  ├─ Stage 2: Rules Engine
  │    PII detection → restrict providers
  │    Budget cap → max tier
  │    Latency critical → prefer cache
  │
  ├─ Stage 3: Token Optimization (AFTER classification)
  │    Semantic dedup → 15-25% reduction
  │    Sliding window + entity preservation → 50-70% on long sessions
  │
  ├─ Stage 4: Cache Lookup
  │    L1 Exact  (Redis)    → ~microseconds
  │    L2 Semantic (pgvector) → 5-50ms, cosine sim ≥ 0.95
  │
  ├─ Stage 5: Route + Call (LiteLLM)
  │    Cheapest provider first → fallback on 429/5xx
  │    Anthropic / OpenAI / Google / Mistral
  │
  └─ Stage 6: Telemetry (async, non-blocking)
       PostgreSQL traces + Prometheus metrics + Grafana
```

---

## Routing Tiers

| Tier | Models | Cost/M input |
|------|--------|-------------|
| Small | Claude Haiku 4.5, GPT-4o-mini, Gemini 2.0 Flash | $0.10–$0.80 |
| Medium | Claude Sonnet 4.5, GPT-4o | $2.50–$3.00 |
| Large | Claude Opus 4.5, GPT-4.5 | $15–$75 |
| Specialized | Codestral (code tasks) | $1.00 |

The classifier scores 0–100 across 8 features: token count, code presence, reasoning keywords, conversation depth, tool use, structured output schema, math density, vision content.

---

## Token Optimization

| Technique | Trigger | Reduction |
|-----------|---------|-----------|
| Semantic deduplication | Always | 15–25% |
| Sliding window + summarization | > 8 turns | 50–70% |
| Provider prefix caching | Always | 60–80% on system prompt |

**Key rule:** classification runs on **original** tokens. Compression applies **after** routing decision — compressing first would underroute complex prompts to weaker models.

---

## Observability

Every request writes an async trace to PostgreSQL:

```json
{
  "trace_id": "uuid",
  "tier": "small",
  "method": 3,
  "provider": "anthropic",
  "model": "claude-haiku-4-5",
  "cache_hit": false,
  "original_tokens": 4200,
  "compressed_tokens": 1100,
  "compression_ratio": 0.738,
  "prompt_tokens": 1100,
  "completion_tokens": 280,
  "ttft_ms": 180,
  "total_latency_ms": 620,
  "actual_usd": 0.000204,
  "projected_usd": 0.004326,
  "saved_usd": 0.004122
}
```

Prometheus metrics at `GET /metrics`. Pre-wired Grafana dashboard included.

---

## Quick Start

```bash
cp .env.example .env
# Add your API keys to .env

docker compose up -d
```

Gateway: `http://localhost:8080`  
Grafana: `http://localhost:3000` (admin/admin)  
Prometheus: `http://localhost:9090`

### Test it

```bash
curl http://localhost:8080/health

curl -X POST http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "X-User-Id: user_123" \
  -H "X-Tag: demo" \
  -d '{
    "model": "auto",
    "messages": [{"role": "user", "content": "What is 2 + 2?"}]
  }'
```

Response includes `_gateway` metadata:

```json
{
  "choices": [...],
  "_gateway": {
    "trace_id": "...",
    "tier": "small",
    "provider": "anthropic",
    "model": "claude-haiku-4-5",
    "cache_hit": false,
    "cost_usd": 0.000204,
    "saved_usd": 0.004122,
    "compression_ratio": 0.738,
    "latency_ms": 620
  }
}
```

---

## Admin Endpoints

| Endpoint | Description |
|----------|-------------|
| `GET /health` | Health check |
| `GET /metrics` | Prometheus metrics |
| `GET /admin/providers` | List active providers + pricing |
| `POST /admin/rules/reload` | Hot-reload routing rules from DB |

---

## Running Tests

```bash
pip install -r requirements.txt
pytest tests/ -v
```

---

## Stack

- **Runtime:** Python 3.12 + FastAPI + uvicorn
- **LLM abstraction:** LiteLLM (Anthropic, OpenAI, Gemini, Mistral)
- **Semantic cache:** PostgreSQL + pgvector + fastembed (BAAI/bge-small-en-v1.5)
- **Exact cache:** Redis
- **Traces:** PostgreSQL (async SQLAlchemy)
- **Metrics:** Prometheus + Grafana
- **Infra:** Docker Compose → ECS Fargate

---

## Streaming (SSE)

The gateway supports `"stream": true` with full OpenAI-compatible Server-Sent Events.

### How it works

```
Client  POST /v1/chat/completions  { "stream": true }
   │
   ▼
main.py detects stream=true → returns StreamingResponse (text/event-stream)
   │
   ▼
proxy.handle_stream()
   ├─ Stage 1–3 same as sync: classify → rules → token optimization
   └─ Stage 4: route_stream() async generator
            │
            ├─ Cache hit (L1 or L2)
            │     └─ yields stored response as single data chunk + [DONE]
            │        No LLM call. Sub-millisecond.
            │
            └─ Cache miss
                  │
                  ├─ Picks cheapest provider (same tier selection as sync)
                  ├─ LiteLLM opens persistent HTTP connection to provider
                  │
                  │  Provider sends SSE chunks as tokens are generated:
                  │    data: {"choices":[{"delta":{"content":"Hello"}}]}
                  │    data: {"choices":[{"delta":{"content":" world"}}]}
                  │    data: {"choices":[{"delta":{},"finish_reason":"stop"}],
                  │           "usage":{"prompt_tokens":12,"completion_tokens":8}}
                  │    data: [DONE]
                  │
                  ├─ Each chunk forwarded to client immediately (low TTFT)
                  ├─ Content delta accumulated in memory
                  │
                  └─ On [DONE]:
                        ├─ Reconstruct full response for caching
                        ├─ Write L1 + L2 cache (asyncio background task)
                        ├─ Extract usage → calculate cost + savings
                        ├─ Update Prometheus metrics
                        └─ Write trace to PostgreSQL (background task)
```

### Key design decisions

**Client never waits for bookkeeping.**
Cache writes, cost calculation, and trace persistence all run as `asyncio.create_task()` after the final `[DONE]` chunk. The HTTP response closes before any of them complete.

**Classify before compression, stream after.**
The 8-feature classifier still runs on original tokens before the stream starts — this is identical to the sync path. Compression happens before the LiteLLM call; the client sees compressed-token latency, not original-token latency.

**Cache hit returns immediately as a single chunk.**
When L1 (Redis exact) or L2 (pgvector semantic) has a hit, the stored response is yielded as one `data: {...}\n\n` followed by `data: [DONE]\n\n`. The client's SSE parser handles this identically to a real stream. No LLM call is made.

**Reconstructed response is cacheable.**
During streaming, content deltas are accumulated into a list. On `[DONE]`, a standard non-streaming response object is reconstructed and stored in both caches. Future requests — whether streaming or sync — will hit this cache entry.

**Provider fallback still works.**
If a provider fails before the first chunk, the generator catches the exception and tries the next candidate. If it fails mid-stream (after chunks were already sent), the error SSE event is forwarded and the connection closes — partial responses are not retried.

### SSE error format

```
data: {"error":{"message":"All stream providers failed","type":"gateway_error"}}
data: [DONE]
```

### Example

```bash
curl -N http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "X-User-Id: user_123" \
  -d '{
    "model": "auto",
    "stream": true,
    "messages": [{"role": "user", "content": "Explain async generators in Python"}]
  }'
```

```
data: {"id":"chatcmpl-abc","choices":[{"delta":{"role":"assistant","content":""},...}]}
data: {"id":"chatcmpl-abc","choices":[{"delta":{"content":"Async"},...}]}
data: {"id":"chatcmpl-abc","choices":[{"delta":{"content":" generators"},...}]}
...
data: {"id":"chatcmpl-abc","choices":[{"delta":{},"finish_reason":"stop"}],"usage":{...}}
data: [DONE]
```

---

## Known Limitations

- Local model (Ollama/Method 2) not yet implemented — requires GPU instance
- Sliding window summarization adds 200–400ms on first compression (async in progress)
- Semantic cache similarity threshold (0.95) is conservative — tune per use case
- Provider health circuit breakers not yet implemented — cold provider = tried and failed
- Mid-stream provider failure cannot fall back (chunks already sent); only pre-first-chunk failures retry

---

## Roadmap

- [x] SSE streaming with post-stream cache write + cost tracking
- [ ] Ollama local model routing (Method 2)
- [ ] Per-user spend dashboard
- [ ] Circuit breaker — exclude provider after 3 failures in 60s
- [ ] LLM-as-judge quality evaluation (2% shadow routing)
- [ ] System prompt versioning + A/B testing
- [ ] Prompt injection detection classifier
