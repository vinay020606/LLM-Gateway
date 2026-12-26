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

## Known Limitations

- Local model (Ollama/Method 2) not yet implemented — requires GPU instance
- Sliding window summarization adds 200–400ms on first compression (async in progress)
- Semantic cache similarity threshold (0.95) is conservative — tune per use case
- Provider health circuit breakers are Redis-based; cold Redis = all providers assumed healthy

---

## Roadmap

- [ ] Ollama local model routing (Method 2)
- [ ] Per-user spend dashboard
- [ ] GitHub Actions CI
- [ ] LLM-as-judge quality evaluation (2% shadow routing)
- [ ] System prompt versioning + A/B testing
- [ ] Prompt injection detection classifier
