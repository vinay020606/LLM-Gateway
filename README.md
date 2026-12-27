# LLM Gateway

A production-grade LLM proxy that routes every request to the **cheapest model that can answer it** — with semantic caching, token optimization, security controls, and full observability.

Drop-in OpenAI-compatible API. Zero app changes required: just swap the base URL.

```
POST http://localhost:8080/v1/chat/completions
```

---

## What Is Built

### Core Routing Engine
| Component | File | Status |
|-----------|------|--------|
| 9-feature complexity classifier | `app/classifier.py` | ✅ |
| Routing tiers (small / medium / large) | `app/router.py` | ✅ |
| Provider registry (Anthropic, OpenAI, Google, Mistral) | `app/providers/registry.py` | ✅ |
| Provider fallback on 429 / 5xx | `app/router.py` | ✅ |
| Rules engine (DB-driven per-user rules) | `app/rules/engine.py` | ✅ |
| OpenAI-compatible request/response format | `app/main.py` | ✅ |
| SSE streaming with post-stream cache+metrics | `app/router.py` | ✅ |

### Security
| Component | File | Status |
|-----------|------|--------|
| Prompt injection detection (3-tier regex: block / warn / allow) | `app/security/injection.py` | ✅ |
| Per-user daily spend budget (Redis) | `app/budget.py` | ✅ |
| Per-user RPM rate limit (Redis) | `app/budget.py` | ✅ |
| Circuit breaker per provider (3 failures → 60s timeout) | `app/providers/circuit_breaker.py` | ✅ |

### Token Optimization
| Component | File | Status |
|-----------|------|--------|
| Semantic deduplication | `app/optimizer/dedup.py` | ✅ |
| Sliding window + background summarization (Redis-cached) | `app/optimizer/sliding_window.py` | ✅ |
| Prompt minifier (filler-strip + Haiku rewrite) | `app/optimizer/minifier.py` | ✅ |
| Optimization pipeline (classify first, optimize after) | `app/optimizer/pipeline.py` | ✅ |

### Caching
| Component | File | Status |
|-----------|------|--------|
| Semantic cache (pgvector, cosine ≥ 0.92) | `app/cache/semantic.py` | ✅ |
| Anthropic prefix caching (cache_control ephemeral) | `app/router.py` | ✅ |
| Redis exact cache | REMOVED (see [why](#why-redis-exact-cache-was-removed)) | ❌ |

### Observability
| Component | File | Status |
|-----------|------|--------|
| PostgreSQL async traces | `app/telemetry/trace.py` | ✅ |
| Prometheus metrics (OpenTelemetry GenAI conventions) | `app/telemetry/metrics.py` | ✅ |
| Grafana dashboard (14 panels, auto-provisioned) | `grafana/dashboards/llm-gateway.json` | ✅ |
| LLM-as-judge quality scoring (2% sampling, Opus) | `app/judge.py` | ✅ |

### Admin
| Component | File | Status |
|-----------|------|--------|
| Admin UI (Spend / Providers / Circuit Breakers / Health) | `app/admin/ui.py` | ✅ |
| Spend analytics by user / model / provider / tier / tag | `app/admin/spend.py` | ✅ |
| Budget status per user | `app/main.py` | ✅ |

### Testing & Eval
| Component | File | Status |
|-----------|------|--------|
| Injection detection unit tests | `tests/test_injection.py` | ✅ |
| Routing accuracy eval harness | `scripts/eval.py` | ✅ |
| Golden dataset (22 cases, CI-ready) | `scripts/eval_dataset.jsonl` | ✅ |

---

## Architecture

```
Your App
  │
  ▼
POST /v1/chat/completions
  │
  ├─ Stage 1: Injection Detection (block high-risk)
  │    3 tiers: high→block / medium→warn / low→allow+log
  │
  ├─ Stage 2: Classify (< 5ms, in-process)
  │    9-feature scorer → tier: small / medium / large
  │    Features: token_count, code_presence, reasoning_keywords,
  │              conv_depth, tool_use, structured_output,
  │              math_density, vision, task_complexity
  │
  ├─ Stage 2b: Budget Check (per-user daily spend + RPM)
  │    Redis counters, fail-open (Redis down = requests allowed)
  │
  ├─ Stage 3: Rules Engine
  │    DB-driven rules: restrict provider, force tier, etc.
  │
  ├─ Stage 4: Token Optimization  ← runs AFTER classification
  │    Semantic dedup → Sliding window → Prompt minifier
  │    Classification used ORIGINAL tokens — compressing first would
  │    underroute complex prompts to weaker models.
  │
  ├─ Stage 5: Cache Lookup
  │    Semantic (pgvector) cosine ≥ 0.92, last user message embedded
  │    Time-sensitive queries bypass cache automatically
  │
  ├─ Stage 6: Route + Call (LiteLLM)
  │    Circuit breaker check → cheapest provider → fallback on 429/5xx
  │    Anthropic / OpenAI / Google / Mistral
  │
  └─ Stage 7: Telemetry (all async, non-blocking)
       ├─ Record spend (Redis)
       ├─ LLM-as-judge sampling (2% of small-tier)
       ├─ Write trace (PostgreSQL)
       └─ Update Prometheus metrics
```

---

## Routing Tiers

| Tier | Models | Approx. cost/M input tokens |
|------|--------|------------------------------|
| Small | Claude Haiku 4.5, GPT-4o-mini, Gemini 2.0 Flash | $0.10–$0.80 |
| Medium | Claude Sonnet 4.5, GPT-4o | $2.50–$3.00 |
| Large | Claude Opus 4.5, GPT-4.5 | $15–$75 |

### Classifier Features (9 total)

| Feature | Weight | What it detects |
|---------|--------|-----------------|
| `token_count` | 0.20 | Prompt length (> 200 tokens escalates) |
| `conv_depth` | 0.05 | Multi-turn conversation depth |
| `code_presence` | 0.20 | Existing code **or** intent to write/implement code |
| `reasoning_keywords` | 0.20 | analyze, design, proof, architecture, compare, debug… |
| `tool_use` | 0.10 | Function calling in the request |
| `structured_output` | 0.05 | JSON schema output requested |
| `math_density` | 0.05 | Numeric / formula density |
| `vision` | 0.05 | Image content blocks |
| `task_complexity` | 0.10 | Depth signals: distributed, formal proof, billion-scale, atomic operations… |

**Routing thresholds:** score < 20 → small, 20–64 → medium, 65+ → large

**Eval results:** 90% routing accuracy on 22-case golden dataset (2 documented semantic gaps requiring embedding-based analysis).

---

## Token Optimization

| Technique | Trigger | Typical reduction |
|-----------|---------|-------------------|
| Semantic deduplication | Always | 15–25% |
| Sliding window + summarization | > 8 turns | 50–70% on long sessions |
| Prompt minifier (filler strip) | content ratio < 0.40 | 10–20% |
| Prompt minifier (Haiku rewrite) | MEDIUM/LARGE + ratio < 0.42 | 20–40% |
| Anthropic prefix caching | All Anthropic requests | 60–80% on system prompt tokens |

**Critical rule:** classification runs on **original** tokens. Optimization applies **after** routing is decided.

---

## Caching Architecture

### Why Redis Exact Cache Was Removed

The original design had two cache tiers:
- **L1 Redis exact** — SHA256 hash of the full request
- **L2 pgvector semantic** — cosine similarity on embeddings

After analysis, the Redis exact cache was removed. Hit rate on real conversational traffic is **under 2%**. SHA256 is a byte-for-byte comparison — any character difference produces a miss:

```
"What is 2+2?"         → hash A    MISS
"what is 2+2?"         → hash B    MISS  (capitalization)
"What is 2+2"          → hash C    MISS  (punctuation)
"What does 2+2 equal?" → hash D    MISS  (rephrasing)
```

The semantic cache (pgvector) already handles all of this, plus it catches paraphrases. Running two cache tiers added Redis infra cost and an extra network hop per request with no meaningful benefit over a single well-tuned semantic tier.

### Semantic Cache (pgvector)

```
Request arrives
      │
      ▼
Extract last user message  ← only the query, not full conversation
      │                       full-conversation embeddings kill cross-session
      │                       hit rate — different sessions = different vectors
      ▼
Embed with BAAI/bge-small-en-v1.5 (384 dim, in-process, ~20ms)
      │
      ▼
pgvector cosine similarity search  (threshold ≥ 0.92)
      │
      ├── HIT  → return stored response instantly, no LLM call
      │
      └── MISS → call LLM → store response in background task
```

Context-dependent queries ("it", "that", "fix it", "make it shorter") bypass cache automatically — they reference prior conversation and must not serve a cached response from a different session.

### Anthropic Prefix Caching (provider-side)

The gateway automatically adds `"cache_control": {"type": "ephemeral"}` to system messages when routing to Anthropic models. This activates Anthropic's server-side KV cache on static system prompt tokens.

| Situation | Cost |
|-----------|------|
| Cache write (first request) | 1.25× normal |
| Cache hit (subsequent requests) | 0.10× normal (10× cheaper) |
| Miss (TTL expired or changed) | 1.00× normal |

`litellm.drop_params = True` strips `cache_control` for OpenAI/Gemini/Mistral silently — same code path works for all providers.

---

## Security

### Prompt Injection Detection

Three risk tiers scanned on every user message:

| Tier | Action | Example patterns |
|------|--------|-----------------|
| High | Block request | "ignore all previous instructions", "DAN", "jailbreak" |
| Medium | Warn + allow | "reveal your system prompt", "pretend you are…" |
| Low | Allow + log | "developer mode", "bypass safety filters" |

Injection events are recorded in traces, counted in Prometheus (`llmgw_injection_detections_total`), and shown in the admin dashboard.

### Per-User Budget

Redis-backed daily spend and RPM limits, fail-open (Redis down = requests pass through):

```
llmgw:budget:spend:{user_id}  — daily USD counter (86400s TTL)
llmgw:budget:rpm:{user_id}    — requests per minute counter (60s TTL)
```

Check status: `GET /admin/budget/{user_id}`

### Circuit Breaker

Per-provider Redis-backed circuit breaker:

```
3 consecutive failures → circuit OPEN (provider excluded for 60s)
                       ← gateway tries next provider in tier
Success recorded       → counter reset, circuit CLOSED
Redis down             → fail-open (circuit treated as closed)
```

Status: `GET /admin/circuit-breakers`

---

## Observability

### Prometheus Metrics

| Metric | Labels | Description |
|--------|--------|-------------|
| `llmgw_requests_total` | tier, provider, model, cache_hit | Request counter |
| `llmgw_request_latency_seconds` | tier, provider, model | End-to-end latency histogram |
| `llmgw_ttft_seconds` | provider, tier | Time-to-first-token histogram |
| `llmgw_tokens_input_total` | provider, model, tier | Input token counter |
| `llmgw_tokens_output_total` | provider, model, tier | Output token counter |
| `llmgw_cost_usd_total` | provider, model, tier | Actual cost counter |
| `llmgw_cost_saved_usd_total` | provider, model, tier | Cost saved (vs most expensive tier) |
| `llmgw_cache_hits_total` | level | Cache hit counter |
| `llmgw_compression_ratio` | tier | Token compression histogram |
| `llmgw_errors_total` | provider, error_type | Error counter |
| `llmgw_injection_detections_total` | risk_level, action | Injection detection counter |
| `llmgw_budget_exceeded_total` | reason | Budget exceeded counter |
| `llmgw_judge_score` | model | LLM-as-judge quality score histogram |

### Grafana Dashboard (14 panels)

Auto-provisioned at `http://localhost:3000`. Panels:
- Stat tiles: requests/min, cost/hr, cost saved/hr, cache hit rate, error rate, injection detections
- Time series: request rate by tier, latency p50/p95/p99, TTFT by provider, cost by provider, token throughput, compression ratio
- Bar charts: requests by provider, errors by type
- Judge score distribution, cache hits by level, budget/injection events

### PostgreSQL Traces

Every request writes an async trace:

```json
{
  "trace_id": "uuid",
  "user_id": "user_123",
  "tier": "small",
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
  "saved_usd": 0.004122,
  "injection_detected": false,
  "injection_risk": "none",
  "budget_remaining_usd": 4.87
}
```

### LLM-as-Judge

2% of small-tier requests are silently scored by Claude Opus 4.5 (1–10 scale). Scores < 6.0 flag a potential under-routing event (complex prompt sent to wrong tier). Results written to `judge_scores` table and shown in Grafana.

---

## Admin Dashboard

```
GET /admin
```

Four tabs rendered as plain HTML (no external dependencies):

| Tab | Shows |
|-----|-------|
| Spend | Cost breakdown by user / model / provider / tier / tag, 1h–30d |
| Providers | Active providers, models, pricing |
| Circuit Breakers | Per-provider status, failure counts |
| Health | DB, Redis, cache pool status |

---

## Streaming (SSE)

Full OpenAI-compatible Server-Sent Events. The gateway accumulates streamed chunks in memory, then writes cache + metrics in a background task after `[DONE]` — the HTTP response closes before any bookkeeping starts.

```bash
curl -N http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "auto", "stream": true,
       "messages": [{"role": "user", "content": "Explain async generators"}]}'
```

Cache hits are served as a single synthetic SSE chunk — no LLM call, sub-millisecond response.

---

## Quick Start

```bash
cp .env.example .env
# Add your API keys to .env:
#   ANTHROPIC_API_KEY=sk-ant-...
#   OPENAI_API_KEY=sk-...
#   GEMINI_API_KEY=...
#   MISTRAL_API_KEY=...

docker compose up -d
```

| Service | URL |
|---------|-----|
| Gateway | http://localhost:8080 |
| Grafana | http://localhost:3000 (admin/admin) |
| Prometheus | http://localhost:9090 |

```bash
# Health check
curl http://localhost:8080/health

# Simple request
curl -X POST http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "X-User-Id: user_123" \
  -d '{"model": "auto", "messages": [{"role": "user", "content": "What is 2+2?"}]}'

# Budget status
curl http://localhost:8080/admin/budget/user_123

# Circuit breaker status
curl http://localhost:8080/admin/circuit-breakers

# Spend analytics
curl "http://localhost:8080/admin/spend?period=24h&by=model"

# Admin UI
open http://localhost:8080/admin
```

---

## Running Tests & Eval

```bash
pip install -r requirements.txt

# Unit tests
pytest tests/ -v

# Routing accuracy eval (runs against classifier only, no LLM calls)
python scripts/eval.py --verbose

# CI mode (exits 0 if all checks pass)
python scripts/eval.py
```

Eval checks (all must pass):
- Routing accuracy ≥ 80% (actual: 90%)
- Under-routing rate ≤ 10% excl. semantic gaps (actual: 0%)
- Injection detection rate ≥ 90% (actual: 100%)
- False positive rate ≤ 5% (actual: 0%)

---

## Stack

| Layer | Technology |
|-------|-----------|
| Runtime | Python 3.12 + FastAPI + uvicorn |
| LLM abstraction | LiteLLM (Anthropic, OpenAI, Gemini, Mistral) |
| Semantic cache | PostgreSQL + pgvector + fastembed (BAAI/bge-small-en-v1.5) |
| Fast cache | Redis (circuit breaker, budget, sliding-window summaries) |
| Traces | PostgreSQL (async SQLAlchemy) |
| Metrics | Prometheus + Grafana |
| Infra | Docker Compose |

---

## What Is Not Built Yet

These are real gaps — features that are designed or partially documented but not implemented:

### High Priority

| Gap | Why It Matters | Effort |
|----|----------------|--------|
| **API key authentication** | Gateway has no auth — anyone with the URL can use it | Small |
| **Context-dependent cache bypass in code** | Documented: pronouns ("it", "that") should skip semantic cache, but `semantic.py` doesn't implement this check yet | Small |
| **Judge feedback loop** | Judge scores are collected but never fed back to recalibrate classifier thresholds | Medium |

### Medium Priority

| Gap | Why It Matters | Effort |
|----|----------------|--------|
| **Prometheus alerting rules** | No alerts for cost spikes, high error rate, circuit breakers opening | Small |
| **Budget exhaustion webhooks / alerts** | User hits daily limit silently — no Slack/email notification | Medium |
| **Load testing scripts** | No k6 or locust script to validate latency at 100 req/s | Medium |
| **Rate limiting middleware** | Gateway-level global rate limit (not per-user budget) | Small |

### Low Priority / Future

| Gap | Why It Matters | Effort |
|----|----------------|--------|
| **Ollama / local model routing** | Requires GPU instance, removes provider dependency | Large |
| **A/B testing / system prompt versioning** | Test two routing strategies in production | Large |
| **Kubernetes / Helm chart** | Only Docker Compose today | Medium |
| **LLMLingua-2 for in-process compression** | 3–6× faster than Haiku rewrite for prompt minification | Medium |
| **Semantic gap in classifier** | Research synthesis / PhD-level prompts need embedding-based analysis to route correctly | Large |
| **Multi-tenant isolation** | Per-tenant routing rules, separate cost buckets | Large |

---

## Known Limitations

- Mid-stream provider failure cannot fall back — partial chunks already sent; only pre-first-chunk failures retry
- Sliding window summarization: first request in a long session is uncompressed; subsequent requests use the Redis-cached summary
- Classifier semantic gaps: short single-turn research or academic prompts (< 200 tokens, no code) may route to `small` even when `medium` or `large` would be better — the syntactic classifier can't distinguish these without embeddings
- Anthropic prefix cache TTL is 5 minutes — system prompts that change more often than that pay the write surcharge every time
