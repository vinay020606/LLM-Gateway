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
  │    Semantic (pgvector)  → cosine sim ≥ 0.92, last user message embedded
  │    (Redis exact cache removed — see Caching Architecture section)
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

## Caching Architecture

### Why We Removed Redis Exact Cache

The original design had two cache tiers:
- **L1 Redis exact** — SHA256 hash of the full request
- **L2 pgvector semantic** — cosine similarity on embeddings

After analysis, the Redis exact cache was removed. Here is why:

**Hit rate on real conversational traffic is under 2%.** SHA256 is a byte-for-byte comparison. Any character-level difference produces a completely different hash:

```
"What is 2+2?"        → hash A    MISS
"what is 2+2?"        → hash B    MISS  (capitalization)
"What is 2+2"         → hash C    MISS  (punctuation)
"2+2"                 → hash D    MISS  (shortened)
"What does 2+2 equal?"→ hash E    MISS  (rephrasing)
```

The only scenarios where it hit: retry storms (same client sending identical bytes twice) and programmatic batch jobs with duplicate rows. The semantic cache already subsumes both — identical requests produce cosine similarity of 1.0 and always hit the semantic cache.

**The semantic cache (pgvector) already handles everything exact cache did**, plus it catches paraphrases and rephrasing that exact cache never could. Running two cache tiers added Redis infrastructure cost and an extra network hop for every request, with no meaningful benefit over a single well-tuned semantic tier.

---

### Semantic Cache (pgvector)

Single cache tier backed by PostgreSQL + pgvector.

```
Request arrives
      │
      ▼
Extract last user message  ← only the query, not full conversation history
      │                       full-conversation embedding kills cross-session
      │                       hit rate — different sessions = different vectors
      ▼
Embed with BAAI/bge-small-en-v1.5 (384 dimensions, in-process, ~20ms)
      │
      ▼
pgvector cosine similarity search  (threshold ≥ 0.92)
      │
      ├── HIT  → return stored response instantly, no LLM call
      │
      └── MISS → call LLM → store response in background
```

**Threshold:** 0.92 (not 0.95). The difference:
- 0.95 misses "what is 2+2" vs "what's 2+2" (cosine ~0.93)
- 0.92 catches rephrasing while still rejecting genuinely different questions
- Sensitive domains (finance, medical, legal) should raise this to 0.95+ via config

**Context-dependent queries bypass cache entirely:**
Follow-up messages containing "it", "that", "this", "above", "fix", "make it" — these reference prior conversation context and must not serve a cached response from a different session.

---

### Anthropic Prefix Caching (provider-side)

This is separate from the gateway cache. Anthropic caches the KV (key-value attention) state of your static system prompt at their infrastructure level. When the same system prompt prefix arrives again, those tokens are not recomputed — they are read from Anthropic's cache.

**How it works:**

```
Your request structure:

  system: "You are a helpful assistant. Here are your guidelines:
           [2000 tokens of static instructions and context]"
           ← cache_control: {type: "ephemeral"} marker placed here

  messages: [
    { role: "user", content: "current question" }  ← not cached, changes each request
  ]

What Anthropic does:
  First request  → compute all 2000 tokens, store KV state, respond
                   billed: 2000 × 1.25× (cache write surcharge)

  Next request (same system prompt) → read KV state from cache, skip computation
                   billed: 2000 × 0.10× (10x cheaper than normal)
                   latency: significantly lower (no recomputation)
```

**Pricing:**

| Model | Min tokens | Cache write | Cache hit | TTL |
|-------|------------|-------------|-----------|-----|
| Sonnet 4.6 | 1,024 | 1.25× | 0.10× | 5 min |
| Haiku 4.5, Opus 4.5 | 4,096 | 1.25× | 0.10× | 5 min |
| Any model (extended) | same | 2.00× | 0.10× | 1 hour |

**How the gateway activates it:**
The gateway automatically adds `"cache_control": {"type": "ephemeral"}` to every system message when routing to an Anthropic model. `litellm.drop_params = True` strips it silently for OpenAI/Gemini/Mistral so the same code path works for all providers.

**Tracking hits in traces:**
Anthropic returns cache usage in the response:
```json
"usage": {
  "cache_creation_input_tokens": 2000,
  "cache_read_input_tokens": 2000,
  "input_tokens": 45
}
```
`cache_read_input_tokens > 0` means a prefix cache hit occurred. The gateway traces record this.

**Real-world savings example:**
1,000 requests/day with a 2,000-token system prompt:
- Without prefix cache: 2,000,000 tokens/day × $3.00/M = $6.00/day
- With prefix cache (after first request): ~1,999,000 × $0.30/M = $0.60/day
- **Saving: $5.40/day on system prompt tokens alone**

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
