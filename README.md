# LLM Gateway

A multi-provider LLM infrastructure layer that routes requests to the cheapest capable model, with semantic caching, circuit-breaker fallback, per-user budget enforcement, and full observability.

Drop-in OpenAI-compatible API — just swap the base URL.

```
POST http://localhost:8080/v1/chat/completions
```

---

## What Problem This Solves

LLM API costs vary 150× across capability tiers (Gemini Flash at $0.10/M → Opus at $15/M input). Most workloads are mixed: some requests need a capable model, most don't. Sending every request to the most capable model wastes money on the simple ones.

**This gateway sits in front of your application and routes each request to the cheapest model that can handle it**, without changing any client code.

**Where it delivers real value:**
- Workloads with high complexity variance (simple queries + code generation + analysis mixed together)
- Multi-turn sessions where conversation history grows large
- Teams using a single high-tier model for everything out of convenience
- Any setup that benefits from semantic caching (similar questions, repeated queries)

**Where it does not help:**
- Uniform workloads (all the same complexity — just pick the right model and use it directly)
- Very low volume (< 500 req/day — infrastructure overhead exceeds LLM savings)
- If you already have model selection logic in your application

---

## Architecture

```
Your App
  │
  ▼
POST /v1/chat/completions
  │
  ├─ Stage 1: Injection Detection  (fast regex, < 1ms)
  │    3 tiers: high→block / medium→warn / low→allow+log
  │
  ├─ Stage 2: Classify  (< 5ms, in-process, no network)
  │    9 structural features → tier: small / medium / large
  │    Near-boundary scores (15–25) route conservatively to medium
  │
  ├─ Stage 2b: Budget Check  (per-user daily spend + RPM, Redis)
  │    Fail-open: Redis down = requests pass through
  │
  ├─ Stage 3: Rules Engine  (DB-driven, hot-reloadable)
  │    PII detection → restrict providers
  │    Spend over limit → cap tier
  │    Latency-critical header → cache-first strategy
  │
  ├─ Stage 4: Token Optimization  (runs AFTER classification)
  │    Semantic dedup (skipped for ≤ 3 messages)
  │    Sliding window summarization (> 8 turns only)
  │    Prompt minifier (regex filler strip only for small tier;
  │                     Haiku rewrite only for large verbose medium/large prompts)
  │
  ├─ Stage 5: Semantic Cache  (pgvector, cosine ≥ 0.95)
  │    Embeds last user message only
  │    Context-reference queries ("fix it", "make it shorter") bypass cache
  │    Time-sensitive queries bypass cache
  │
  ├─ Stage 6: Route + Call  (LiteLLM)
  │    Circuit breaker check → cheapest provider in tier → fallback on 429/5xx
  │    Anthropic prefix caching on system messages (10× cost on cache hits)
  │
  └─ Stage 7: Telemetry  (all async, non-blocking)
       ├─ Store prompt + response payload (PII masked if detected)
       ├─ Record spend (Redis)
       ├─ LLM-as-judge sampling (2% of small-tier)
       ├─ Write trace (PostgreSQL)
       └─ Update Prometheus metrics
```

---

## Routing Tiers

| Tier | Models | Input $/M |
|------|--------|-----------|
| Small | Gemini 2.0 Flash, GPT-4o-mini, Claude Haiku 4.5 | $0.10–$0.80 |
| Medium | Claude Sonnet 4.5, GPT-4o | $2.50–$3.00 |
| Large | Claude Opus 4.5 | $15.00 |

---

## Classifier Design

The classifier scores 9 **structural features** to estimate complexity. It detects proxies for complexity — not semantic understanding.

| Feature | Weight | What it detects |
|---------|--------|-----------------|
| `token_count` | 0.20 | Prompt length (> 200 tokens escalates) |
| `code_presence` | 0.20 | Existing code **or** intent to write/implement code |
| `reasoning_keywords` | 0.20 | analyze, design, proof, architecture, compare, debug… |
| `tool_use` | 0.10 | Function calling in the request |
| `task_complexity` | 0.10 | Depth signals: distributed, formal proof, billion-scale, atomic operations… |
| `conv_depth` | 0.05 | Multi-turn conversation depth |
| `structured_output` | 0.05 | JSON schema output requested |
| `math_density` | 0.05 | Numeric / formula density |
| `vision` | 0.05 | Image content blocks |

**Routing thresholds:**
- score < 15 → small
- score 15–25 → medium (uncertainty zone — conservative routing)
- score 25–65 → medium
- score 65+ → large

**Why structural proxies work in practice:** Complex requests usually announce themselves — they contain code, use reasoning language, are long, or request tool use. The classifier fails on short plain-language prompts that are semantically hard but syntactically simple. The near-boundary conservative routing (15–25 → medium) is the mitigation: when uncertain, route up.

**Known gap:** A short, technically deep question with no code, no keywords, and < 200 tokens (e.g. a tricky conceptual question phrased in plain English) may route to small. The LLM-as-judge samples 2% of small-tier responses to detect these cases. Fixing this correctly requires embedding-based routing — out of scope here.

---

## Caching

### Semantic Cache (pgvector)

Embeds the **last user message only** (not full conversation — full-conversation vectors kill cross-session hit rate).

```
Request → embed last user message (~20ms, in-process, no API cost)
        → cosine similarity search (threshold ≥ 0.95)
        → HIT: return stored response instantly
        → MISS: call LLM → store response (background task)
```

Bypasses automatically for:
- Time-sensitive queries ("today", "current price", "stock price")
- Context-reference queries ("fix it", "make it shorter", "continue") — serving a cached answer from a different session would be semantically wrong

### Why No Redis Exact Cache

SHA256 hash of the full request — any character difference produces a miss. Hit rate on real conversational traffic is under 2%. The semantic cache (pgvector) already handles all of this plus paraphrases.

### Anthropic Prefix Caching

Automatically adds `cache_control: ephemeral` to system messages for Anthropic models. First request: 1.25× cost. Subsequent requests hitting the cache: 0.10× cost (10× cheaper on system prompt tokens).

---

## Token Optimization

**Important:** Classification runs on original tokens. Optimization runs after routing is decided. Compressing first would undercount complexity and under-route.

| Technique | Trigger | Typical reduction |
|-----------|---------|-------------------|
| Semantic dedup | > 3 messages | 15–25% |
| Sliding window + summarization | > 8 turns | 50–70% on long sessions |
| Regex filler strip | content ratio < 0.40 | 10–20% |
| Haiku rewrite | MEDIUM/LARGE + > 150 tokens + ratio < 0.42 | 20–40% |
| Anthropic prefix caching | All Anthropic requests | 60–80% on system prompt tokens |

**Honest note on the optimization pipeline:** With modern large-context models (128K–1M tokens), sliding window summarization is rarely necessary except for very long research sessions. Prompt minification yields marginal savings as model inference costs drop. The durable value here is semantic dedup and Anthropic prefix caching.

---

## Security

### Prompt Injection Detection

Fast regex scan — catches unsophisticated pattern-based attacks. Modern frontier models have safety training that handles most common injection attempts natively. This layer is primarily useful as an audit trail for blocked attempts.

| Tier | Action | Example patterns |
|------|--------|-----------------|
| High | Block request | "ignore all previous instructions", "DAN", "jailbreak" |
| Medium | Warn + allow | "reveal your system prompt", "pretend you are…" |
| Low | Allow + log | "developer mode", "bypass safety filters" |

**Known gap:** Does not detect encoded attacks, unicode lookalikes, indirect injection via retrieved documents, or multilingual attack variants.

### API Key Authentication

Opt-in (`AUTH_ENABLED=false` by default). Keys stored as SHA-256 hashes — raw key shown once at creation.

```bash
# Create a key
curl -X POST http://localhost:8080/admin/api-keys \
  -H "Content-Type: application/json" \
  -d '{"description": "my app"}'

# Use it
curl http://localhost:8080/v1/chat/completions \
  -H "Authorization: Bearer llmgw_yourkey" \
  -d '...'
```

Enable: set `AUTH_ENABLED=true` in `.env`.

### Per-User Budget

Redis-backed daily spend and RPM limits, fail-open (Redis down = requests pass):

```
llmgw:budget:spend:{user_id}  — daily USD counter (86400s TTL)
llmgw:budget:rpm:{user_id}    — requests per minute counter (60s TTL)
```

**Known limitation:** Soft race condition under concurrent requests from the same user — two requests can pass the budget check before either records spend. Worst case: overspend by one request. Acceptable for most use cases.

### Circuit Breaker

Per-provider Redis-backed circuit breaker:

```
3 consecutive failures → circuit OPEN (provider excluded for 60s)
                       ← gateway tries next provider in tier
Success recorded       → counter reset, circuit CLOSED
```

---

## Observability

### Prometheus Metrics (13 metrics, OpenTelemetry GenAI naming)

| Metric | Description |
|--------|-------------|
| `llmgw_requests_total` | Request counter by tier/provider/model/cache_hit |
| `llmgw_request_latency_seconds` | End-to-end latency histogram |
| `llmgw_ttft_seconds` | Time-to-first-token histogram |
| `llmgw_tokens_input_total` / `llmgw_tokens_output_total` | Token counters |
| `llmgw_cost_usd_total` | Actual cost counter |
| `llmgw_cost_saved_usd_total` | Cost saved vs routing everything to Opus |
| `llmgw_cache_hits_total` | Cache hit counter by level |
| `llmgw_compression_ratio` | Token compression histogram |
| `llmgw_errors_total` | Error counter by provider |
| `llmgw_injection_detections_total` | Injection detection counter |
| `llmgw_budget_exceeded_total` | Budget exceeded counter |
| `llmgw_judge_score` | LLM-as-judge quality score histogram |
| `llmgw_judge_underrouted_total` | Requests flagged as potentially underrouted |

### Grafana Alerting (7 auto-provisioned rules)

- High provider error rate
- Circuit breaker opened (3+ failures)
- Budget exceeded spike (> 5 events in 5m)
- Injection attack spike (> 10 blocks in 5m)
- Cost spike (> $10/hr)
- Underrouting detected (> 10 flagged in 1h)
- High p99 latency (> 10s for 3m)

### PostgreSQL Traces

Every request writes a full trace including **prompt payload, compressed prompt, and response text** (PII masked when detected):

```json
{
  "trace_id": "uuid",
  "parent_trace_id": "W3C traceparent — correlates with caller's trace",
  "user_id": "user_123",
  "tier": "small",
  "provider": "anthropic",
  "model": "claude-haiku-4-5",
  "cache_hit": false,
  "original_tokens": 420,
  "compressed_tokens": 110,
  "compression_ratio": 0.738,
  "optimizer_ms": 23,
  "prompt_payload": [...],
  "compressed_prompt_payload": [...],
  "response_payload": "...",
  "pii_in_payload": false,
  "prompt_tokens": 110,
  "completion_tokens": 280,
  "ttft_ms": 180,
  "total_latency_ms": 620,
  "actual_usd": 0.000204,
  "saved_usd": 0.004122,
  "injection_detected": false,
  "injection_risk": "none"
}
```

### LLM-as-Judge

2% of small-tier requests scored by Claude Opus (1–10). Score < 6 flags a potential under-routing event — the classifier may have sent a complex prompt to a small model. Results visible at `GET /admin/judge/stats`. The `llmgw_judge_underrouted_total` counter feeds the Grafana alerting rule for automatic notification.

### User Feedback

```bash
POST /v1/feedback
{"trace_id": "...", "rating": 4, "comment": "good but verbose"}
```

Ratings stored in `feedback` table. Provides ground-truth quality signal alongside the automated judge sampling.

---

## Admin Dashboard

```
GET /admin
```

Five tabs rendered as plain HTML (no external dependencies):

| Tab | Shows |
|-----|-------|
| Spend | Cost breakdown by user / model / provider / tier / tag, 1h–30d |
| Quality | LLM-as-judge scores, underrouting rate, flagged count by model |
| Providers | Active providers, models, pricing |
| Circuit Breakers | Per-provider status, failure counts |
| Health | DB, Redis, cache pool status |

---

## Quick Start

```bash
cp .env.example .env
# Add API keys to .env

docker compose up -d
```

| Service | URL |
|---------|-----|
| Gateway | http://localhost:8080 |
| Grafana | http://localhost:3000 (admin/admin) |
| Prometheus | http://localhost:9090 |

```bash
# Health
curl http://localhost:8080/health

# Request (auto-routes to cheapest capable model)
curl -X POST http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "X-User-Id: user_123" \
  -d '{"model": "auto", "messages": [{"role": "user", "content": "What is 2+2?"}]}'

# Judge stats (underrouting signal)
curl http://localhost:8080/admin/judge/stats

# Spend analytics
curl "http://localhost:8080/admin/spend?period=24h&by=model"
```

---

## Running Tests

```bash
pip install -r requirements.txt

# Unit tests
pytest tests/ -v

# Routing accuracy eval (no LLM calls)
python scripts/eval.py --verbose
```

Eval checks:
- Routing accuracy ≥ 80% (actual: 90% on 22-case golden dataset)
- Under-routing rate ≤ 10% excl. semantic gaps
- Injection detection rate ≥ 90% (actual: 100%)
- False positive rate ≤ 5% (actual: 0%)

**Note on eval coverage:** The 22-case golden dataset covers common patterns. It is not a production validation — a real accuracy number would require hundreds of real user requests.

---

## Existing Deployment Migration

If upgrading from v1, run the migration script against your existing database:

```bash
psql postgresql://llmgw:llmgw@localhost:5432/llmgateway -f scripts/migrate_v2.sql
```

---

## Stack

| Layer | Technology |
|-------|-----------|
| Runtime | Python 3.12 + FastAPI + uvicorn |
| LLM abstraction | LiteLLM (Anthropic, OpenAI, Gemini, Mistral) |
| Semantic cache | PostgreSQL + pgvector + fastembed (BAAI/bge-small-en-v1.5) |
| State / circuit breaker / budget | Redis |
| Traces | PostgreSQL (async SQLAlchemy) |
| Metrics + Alerting | Prometheus + Grafana |
| Infra | Docker Compose |

---

## Known Limitations

**Architectural:**
- Classifier uses structural proxies for complexity — a short plain-language question that is semantically hard may route to small. Near-boundary conservative routing (15–25 → medium) is the current mitigation.
- Mid-stream provider failure cannot fall back — partial chunks already sent; only pre-first-chunk failures retry.
- Streaming response payload not stored in traces (non-streaming requests store full payloads).

**Infrastructure:**
- Docker Compose only — no Kubernetes / Helm chart.
- pgvector IVFFlat index degrades as the cache table grows without periodic `REINDEX`.
- Budget enforcement has a soft race under concurrent requests from the same user (overspend by one request at most).

**Model advancement note:**
- Sliding window summarization is increasingly unnecessary with 128K–1M context windows.
- Prompt minification yields marginal savings as model inference costs drop.
- Regex injection detection does not catch sophisticated attacks (encoded, indirect, multilingual).

The durable value of this gateway is the **infrastructure layer**: multi-provider routing with cost optimization, circuit-breaker fallback, per-user budget enforcement, semantic caching, and full observability with payload storage. These are infrastructure concerns that must exist outside any individual model regardless of model capability.

## What Is Not Built

| Gap | Why It Matters | Effort |
|----|----------------|--------|
| Embedding-based fallback for near-boundary prompts | Closes the semantic classifier gap entirely | Large |
| Kubernetes / Helm chart | Required for real production deployment | Medium |
| Prometheus alertmanager + notification channels | Alerting rules exist, delivery channel needs wiring | Small |
| Load testing scripts (k6/locust) | No validated latency profile at > 100 req/s | Medium |
| A/B routing (shadow routing two models) | Test routing strategies without full deploy | Large |
| Streaming response payload capture | Currently only non-streaming requests store response text | Small |
| Semantic cache maintenance job | Index degrades at scale without REINDEX + eviction | Small |
