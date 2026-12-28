# Developer Notes — LLM Gateway

Personal reference document. Honest state of the codebase, gotchas, and interview prep.
Not for external audiences.

---

## How to Read This Codebase

**Two entry points, one mental model:**

```
HTTP Request
    └─ app/main.py          ← FastAPI routes, auth, header parsing
         └─ app/proxy.py    ← Pipeline orchestrator (the brain)
              ├─ app/classifier.py
              ├─ app/budget.py
              ├─ app/rules/engine.py
              ├─ app/optimizer/pipeline.py
              └─ app/router.py     ← Provider selection + LiteLLM calls
                   └─ app/cache/semantic.py
```

`proxy.py` is the most important file. Everything else is a module it calls. If you understand `proxy.py:handle()` you understand 80% of the system.

The other dimension is **infrastructure**:
```
PostgreSQL  ← traces, semantic_cache, judge_scores, rules, providers, feedback, api_keys
Redis       ← budget counters, circuit breaker state, session summaries
Prometheus  ← metrics scraped from GET /metrics every 15s
Grafana     ← dashboards + 7 alert rules (reads Prometheus)
```

**Mental model for a request:** Every request is an envelope that picks up metadata as it moves through the pipeline. `TraceRecord` (defined in `app/models.py:71`) is that envelope — it starts empty at the top of `proxy.py:handle()` and gets filled in at every stage. At the very end (in a `finally` block so it always runs), the whole trace is written to PostgreSQL.

---

## File-by-File Reference

### `app/main.py`
FastAPI entrypoint. Defines all HTTP routes. Key things:

- `lifespan()` (line 24) — runs at startup. Sets provider API keys from settings into `os.environ` (LiteLLM reads from env), then calls `load_rules()` to populate the rules engine from DB.
- `chat_completions()` (line 51) — the main endpoint. Reads gateway-specific headers (`X-User-Id`, `X-Session-Id`, `X-Tag`, `X-Latency-Critical`, `traceparent`), optionally resolves auth via `require_api_key` dependency, then calls `handle()` or `handle_stream()`.
- Auth is a FastAPI `Depends` — if `auth_enabled=False` in config, `require_api_key` returns `None` immediately without touching the DB.
- `/metrics` (line 93) — Prometheus scrape endpoint. Uses a custom `REGISTRY` (not the default global one) to avoid metric conflicts.
- `/admin/judge/stats` — the endpoint that surfaces the underrouting signal. Query this after traffic to see if the classifier is sending hard prompts to small models.
- `/v1/feedback` — user feedback endpoint. Rating 1-5 + optional comment, keyed by trace_id.

**Watch out:** The `get_engine()` call in several admin endpoints is `await get_engine()` — it's async. If you add a new DB query endpoint and forget the await, you'll get a coroutine object instead of an engine and a confusing error.

---

### `app/proxy.py`
The pipeline orchestrator. Two functions: `handle()` (non-streaming) and `handle_stream()` (streaming). They are nearly identical for stages 1-4; they diverge at stage 5 (route vs route_stream).

The `TraceRecord` is created at the top and written in the `finally` block at the bottom. This means even failed requests (blocked injection, budget exceeded) write a trace. That's intentional — you want to see why requests were blocked.

**Critical ordering rule (line 69 comment):** Classification runs on ORIGINAL messages before optimization. If you ever move the `opt_pipeline.run()` call above `classify()`, you'll start under-routing complex prompts because the compressed token count looks small.

**Payload capture (lines 90-108):** After getting the response, the code serializes `request.messages` and `opt_result.compressed_messages` as JSON. If `rule_decision.pii_detected` is True, it runs them through `mask_messages()` before storing. The `response_payload` is the actual text the LLM returned.

**Streaming gap:** `handle_stream()` captures `prompt_payload` and `compressed_prompt_payload` before streaming starts (lines ~170-180), but `response_payload` is never captured — the content flows out chunk by chunk and is not reconstructed. So streaming traces have no stored response text.

---

### `app/classifier.py`
Pure function — no I/O, no network, runs in < 5ms.

`classify(request)` returns a `ClassifierResult` with:
- `original_tokens` — `len(full_text) // 4` (approximation, ±15%)
- `feature_scores` — dict of 9 raw scores (0-100 each)
- `composite_score` — weighted sum
- `tier` — SMALL / MEDIUM / LARGE
- `latency_ms` — how long the classifier itself took

**Token counting (line 70):** `len(text) // 4` is an intentional approximation. It avoids loading tiktoken (heavy) on the classification hot path. It's ±15% accurate. For the purpose of routing decisions, this is fine.

**Feature scoring gotcha:** `token_count` scoring (lines 83-89) has a weird formula: `(total_tokens - 200) / 48 * 100`. This means a 200-token prompt scores 0, a 248-token prompt scores ~100 on this feature alone, and anything > 248 tokens scales up but is capped at 100. The formula was hand-tuned. If token count feels wrong in routing, check this formula first.

**Near-boundary routing (lines 152-157):** Scores 15-25 route to MEDIUM (conservative). This was added to reduce under-routing on short prompts that the classifier is uncertain about. Before this change, score 19 → small and score 21 → medium, which was arbitrary.

**Code intent detection (lines 15-24, `_CODE_INTENT_PATTERN`):** The regex tries to detect "implement X" / "build a Y" patterns even when no code is present in the prompt. It's a long regex. If routing behaves unexpectedly for a "build me a..." prompt, check if this regex is matching.

---

### `app/router.py`
Handles provider selection and the actual LiteLLM call.

**Two functions:** `route()` for non-streaming, `route_stream()` for streaming. They share the same provider selection logic (duplicated — not ideal, but straightforward).

**Cache check is first** (line 129): Before any provider selection, the router checks the semantic cache. If it hits, no provider call is made and the cache response is returned directly. The metrics and trace are updated for the cache hit, but `prompt_tokens`/`completion_tokens` are 0 because no LLM was called.

**Provider ordering** (via `get_providers_for_tier()` in `registry.py:42`): Providers are sorted cheapest-first. So for small tier the order is: Gemini Flash ($0.10) → GPT-4o-mini ($0.15) → Haiku ($0.80). First one that isn't circuit-broken gets used.

**Fallback escalation** (lines 165-172): If NO providers are available at the requested tier (all circuit-broken or none with required capabilities), it escalates to medium, then large. This is tier escalation on unavailability, not on response quality.

**`litellm.drop_params = True` (line 33):** This is important. When routing to Anthropic, the code adds `"cache_control": {"type": "ephemeral"}` to system messages (in `_build_kwargs()`, line 104). For non-Anthropic providers, this field would cause an error — `drop_params=True` tells LiteLLM to silently strip any parameters the provider doesn't understand. Without this, Anthropic prefix caching would break OpenAI/Gemini routing.

**Streaming accumulation** (lines 311-335 in `route_stream()`): While yielding chunks to the caller, the code also accumulates content in `accumulated: list[str]`. After the stream finishes, it reconstructs a full response dict and writes it to the semantic cache as a background task. This is how cache-on-miss works for streaming — the response is cacheable even though it arrived as chunks.

**No per-request timeout:** If a provider hangs, the request hangs. There's no timeout parameter passed to `litellm.acompletion()`. Under mid-stream provider failure, the stream cannot fall back — partial chunks are already sent.

---

### `app/models.py`
All Pydantic models. Key ones:

- `ChatCompletionRequest` — the incoming request. Gateway-specific fields (`user_id`, `session_id`, `tag`, `latency_critical`) have `alias` for JSON compatibility but are populated from headers in `main.py`.
- `TraceRecord` — the envelope that gets filled throughout the pipeline. Everything that ends up in the `traces` PostgreSQL table comes from this.
- `ClassifierResult` — output of `classifier.py`
- `OptimizationResult` — output of `optimizer/pipeline.py`
- `RoutingDecision` — output of `router.py`
- `FeedbackRequest` — body for `POST /v1/feedback`
- `ApiKeyCreateRequest` — body for `POST /admin/api-keys`

**Pydantic V2 warning:** `ChatCompletionRequest` uses `class Config: populate_by_name = True` which is the V1 style. Pydantic V2 wants `model_config = ConfigDict(populate_by_name=True)`. Not broken, just deprecated.

---

### `app/config.py`
Pydantic-settings. All settings read from `.env` file or environment variables. The `@lru_cache` on `get_settings()` means settings are read once and cached — if you change `.env` while the app is running, nothing changes until restart.

**Default values to know:**
- `semantic_cache_threshold: 0.95` — very high, means near-identical queries only
- `dedup_similarity_threshold: 0.90` — messages with 90%+ cosine similarity are considered duplicates
- `sliding_window_trigger_turns: 8` — summarization only kicks in after 8 non-system turns
- `default_user_budget_usd: 5.0` — $5/day per user
- `auth_enabled: False` — auth off by default

---

### `app/db.py`
Single function: `get_engine()` — returns a singleton async SQLAlchemy engine.

**Critical:** It's `async def`. Every call must be `await get_engine()`. There was a bug in `judge.py` that called it without await (now fixed). If you add new DB code and see `coroutine object has no attribute 'begin'`, this is why.

The URL conversion (line 12): `postgresql://` → `postgresql+asyncpg://` happens here. The `.env` can use the simpler `postgresql://` format.

---

### `app/budget.py`
Redis-backed budget enforcement. Two controls per user:

1. **Daily spend** — `llmgw:budget:spend:{user_id}` — a float counter with 86400s TTL
2. **RPM** — `llmgw:budget:rpm:{user_id}` — an int counter with 60s TTL

`check_and_reserve()` (line 34): Checks both limits. If Redis is down, the `except Exception: pass` at line 63 catches everything and returns `(True, "")` — fail-open. The gateway never blocks requests due to Redis downtime.

**Race condition:** `check_and_reserve` reads-then-compares. `record_spend` runs async after the response returns. Under concurrent requests, two can both pass the check before either has recorded spend. The fix would be a Redis Lua script doing atomic read-compare-increment. Current behavior: soft overspend of one request's worth maximum.

---

### `app/judge.py`
LLM-as-judge quality scoring. 2% of small-tier responses are shadow-evaluated by Opus.

**Sampling (line 60):** `if random.random() > SAMPLE_RATE: return` — 98% of calls return immediately. Only 2% actually do anything.

**Only small tier** (line 58): `if tier != "small": return` — medium and large are assumed correct. The judge is specifically looking for under-routing (hard prompts sent to Haiku that Haiku answers poorly).

**The judge prompt** (lines 29-44): Gives Opus the original question and the small-model response, asks for a 1-10 score. `max_tokens=5` — it only needs to return a single digit. Temperature 0.

**What happens with the score:**
- Written to `judge_scores` PostgreSQL table with `flagged=True` if score < 6
- `judge_underrouted_total` Prometheus counter incremented if flagged
- Visible at `GET /admin/judge/stats`
- Grafana alert fires if > 10 flagged in 1 hour

**Previously broken:** The original code had `engine = get_engine()` without `await`. This returned a coroutine, not an engine, and the `async with engine.begin()` call would throw `AttributeError: 'coroutine' object has no attribute 'begin'`. It silently swallowed the error (the outer `except Exception` caught it). Judge scores were never actually written to the DB. Fixed to `engine = await get_engine()`.

---

### `app/rules/engine.py`
Two responsibilities that shouldn't be in the same file but are: routing rules evaluation AND PII detection.

**PII detection always runs** (line 85-90), regardless of what rules are configured. It uses 5 regex patterns: email, US phone, SSN, credit card, password. If PII is detected, `decision.restricted_providers` gets `["bedrock", "local"]` and `decision.pii_detected = True`.

**Rules are loaded at startup** (`load_rules()` called from `main.py:lifespan`). They're cached in `_rules: list[Rule]` in-process. Hot reload: `POST /admin/rules/reload`.

**Default seeded rules** (from `init.sql`):
1. `pii-restrict` — PII detected → restrict to non-cloud providers
2. `budget-cap` — daily spend > $5 → cap tier at small
3. `latency-critical` — `X-Latency-Critical: true` header → cache-then-tier1 strategy

Rule conditions are simple JSONB comparisons — no complex logic. First matching rule per rule type wins.

---

### `app/cache/semantic.py`
Pgvector semantic cache. Key design decisions:

**Embeds LAST USER MESSAGE ONLY** (line 46-57, `_last_user_message()`). Not the full conversation. Full-conversation embeddings kill cross-session hit rate — two users asking "what is 2+2?" in different conversations would have completely different full-conversation vectors, so they'd never match. Embedding just the query preserves cross-session matching.

**Two bypass conditions:**
1. `_is_time_sensitive()` — checks for "today", "right now", "stock price" etc.
2. `_is_context_reference()` — checks for "fix it", "make it shorter", "continue" etc. (added after initial build). Both `get()` and `set()` check these — you don't want to cache a context-dependent response either.

**Threshold:** 0.95 cosine similarity. The README said 0.92, the code uses 0.95 from `settings.semantic_cache_threshold`. They were inconsistent. 0.95 is what's enforced. It's conservative — only nearly-identical questions match.

**Hit tracking** (lines 84-88): On a cache hit, it increments `hit_count` on the cache row. This data is in the DB but nothing reads it yet. Could be useful for cache analytics.

**No eviction policy:** Rows with `expires_at < NOW()` are excluded from queries but never deleted. The table grows indefinitely. The IVFFlat index (`init.sql:19`) degrades as the table grows without `REINDEX`. No maintenance job exists.

---

### `app/optimizer/pipeline.py`
Runs three optimizations in sequence: dedup → sliding_window → minifier.

**The order matters.** Dedup runs first (removes duplicate messages). Sliding window runs second (summarizes old turns). Minifier runs last (trims the final prompt). Running minifier first and then dedup would be wrong — you'd dedup based on minified text which might make distinct messages look similar.

**All run after classification** — this is enforced by where `opt_pipeline.run()` is called in `proxy.py` (stage 4, after classify at stage 2). Never move this above classify.

---

### `app/optimizer/dedup.py`
Finds pairs of messages with cosine similarity ≥ 0.90 and removes the older one.

**Protected messages:** System messages and the last message are NEVER removed (lines 58-63). This is correct — removing the system prompt or the user's current question would break everything.

**Short circuit** (line 44): `if len(messages) <= 3: return messages, 0`. Added after the initial build — was `<= 2` before, meaning a 3-message conversation (system + user + assistant) would run the full embedding pipeline and find nothing to remove. Waste of ~20ms. Now correctly skips short conversations.

**Lazy imports** (line 46-47): `import numpy as np` and the embedder are imported inside the function only when dedup actually needs to run. This avoids loading heavy dependencies at module import time.

---

### `app/optimizer/sliding_window.py`
Per-session conversation summarization. Only triggers when a session has > 8 non-system turns.

**Zero-latency design:** On first trigger, it fires `asyncio.create_task(_summarize_initial(...))` — the current request gets uncompressed messages. The second request hits the Redis cache and gets the summary. This means: the first request in a long session is never compressed. That's intentional — zero latency at the cost of one un-optimized request.

**No session_id = naive truncation** (lines 216-221): If no `X-Session-Id` header was sent, there's no Redis state to maintain. It falls back to keeping the last N turns (truncation), which loses history. Use session IDs if you care about compression quality.

**Incremental re-summarization** (lines 234-248): When unsummarized turns after the cached summary grow > 6 (the `re_trigger` setting), a new Haiku call merges the existing summary with the new turns. This keeps the summary current as the conversation grows.

**Honest state:** Largely obsolete with 128K-1M context models. For most applications you can skip the sliding window and just send the full conversation. It's still useful for very long research sessions (20K+ tokens of history), but that's a minority case.

---

### `app/optimizer/minifier.py`
Two-pass prompt trimmer:
1. **Regex filler strip** (always free, `_strip_filler()`): Removes "Hey, ", "I was wondering if", "thanks!", etc.
2. **Haiku rewrite** (optional, expensive): Only runs if: > 150 tokens AND tier is MEDIUM or LARGE AND content_ratio < 0.42.

**content_ratio** (line 65-70): `non-stopword tokens / total tokens`. < 0.40 means 60%+ of words are filler. The Haiku rewrite only fires when ratio < 0.42 AND it's not a small-tier request (because Haiku rewrite cost > savings on small tier).

**Honest state:** The economics of the Haiku rewrite are marginal. At typical prompt sizes, the cost of calling Haiku to rewrite is roughly equal to the savings from the reduced token count on the downstream call. It only pays off consistently on very verbose 500+ token prompts going to Opus. At current declining model prices this is increasingly not worth the extra latency (200-400ms).

---

### `app/providers/registry.py`
Provider list. At startup, `load_rules()` in `main.py` doesn't load providers — providers are loaded lazily from `_DEFAULT_PROVIDERS` if `_registry` is empty. The `_registry` list would be populated from the `provider_registry` DB table, but there's no startup call that does this. So in practice, `_DEFAULT_PROVIDERS` is always used.

**Pricing in the code vs DB:** The hardcoded prices in `_DEFAULT_PROVIDERS` (line 32-38) may drift from actual current API pricing. Check `scripts/init.sql` for the DB-seeded prices — these also may be outdated.

---

### `app/providers/circuit_breaker.py`
Per-provider Redis circuit breaker. 3 failures within 60s → circuit OPEN → provider skipped for 60s.

**Keys:**
- `llmgw:cb:failures:{provider}` — failure count, TTL resets on each failure
- `llmgw:cb:open:{provider}` — "1" if open, 60s TTL

`is_open()` returns False if Redis is down — fail-open. This means Redis downtime = all providers treated as healthy. Correct tradeoff: Redis downtime should not cause gateway outage.

**No half-open in practice:** The design mentions HALF-OPEN state (first request after recovery tests the provider), but the implementation is just: after 60s, the `llmgw:cb:open:` key expires and `is_open()` returns False again. The first request will try the provider — if it fails again, the circuit re-opens immediately.

---

### `app/security/injection.py`
Fast regex scan on user messages only (not system messages — the caller controls system messages).

Three tiers: HIGH → block, MEDIUM → warn+allow, LOW → allow+log. Matching is first-tier-wins — if a HIGH pattern matches, MEDIUM and LOW are not checked.

**Honest limitations:**
- Regex only. No understanding.
- Misses: unicode lookalikes, base64-encoded attacks, indirect injection (attacker plants text in a document the model reads), multilingual attacks.
- Modern frontier models (Claude, GPT-4o) resist most of these patterns natively via safety training.
- The main value here is an audit trail of blocked attempts, not actual security.

---

### `app/security/masking.py`
Called by `proxy.py` before storing payloads when `rule_decision.pii_detected = True`.

Uses the same 5 patterns as `rules/engine.py`. Replaces matches with `[EMAIL]`, `[PHONE]`, `[SSN]`, `[CARD]`, `[PASSWORD]`. Works on both string content and list-of-blocks content (for multimodal messages).

**Gap:** The masking and detection use the same 5 patterns but are defined in two separate files. If someone adds a new PII pattern to `rules/engine.py` without adding it to `masking.py`, you'd detect but not mask it. The two files should reference a shared pattern list.

---

### `app/security/auth.py`
Optional API key auth. Keys stored as SHA-256 hashes in the `api_keys` table.

`require_api_key()` is a FastAPI Depends. When `auth_enabled=False`, returns `None` immediately. When enabled, reads the `Authorization: Bearer llmgw_...` header, hashes it, queries the DB.

The resolved `user_id` from the key takes precedence over the `X-User-Id` header in `main.py` (line ~72). This means: when auth is on, `X-User-Id` is untrusted and ignored.

**Key format:** `llmgw_` + 32 bytes of `secrets.token_urlsafe`. SHA-256 of the full string is stored.

---

### `app/telemetry/metrics.py`
13 Prometheus metrics. All in a custom `REGISTRY` (not the global default). This is important — the `/metrics` endpoint uses `generate_latest(REGISTRY)` to export only these metrics, not any default Python/process metrics.

**New metrics added:**
- `llmgw_judge_underrouted_total` — counter per model, incremented when judge score < 6
- `llmgw_user_feedback_total` — counter per rating value

The `llmgw_cost_actual` counter has a `tag` label for cost attribution by feature/team. This is wired through the whole stack but no Grafana panel shows it yet.

---

### `app/telemetry/trace.py`
Writes `TraceRecord` to the `traces` PostgreSQL table. Single function: `write()` (async) and `write_background()` (sync wrapper that creates an asyncio task).

**Always called in finally block:** `proxy.py:handle()` and `handle_stream()` both call `tracer.write_background(trace)` in `finally`. This guarantees every request writes a trace, including errors, budget denials, and injection blocks.

**What gets written:** Everything in `TraceRecord`. Including payload columns added recently: `prompt_payload` (JSONB), `compressed_prompt_payload` (JSONB), `response_payload` (TEXT), `pii_in_payload` (BOOL).

---

## Full Request Lifecycle (Non-Streaming, Line by Line)

```
POST /v1/chat/completions
    │
    ├─ main.py:51   require_api_key dependency — returns None if auth disabled
    ├─ main.py:62   resolved_user or x_user_id → body.user_id
    ├─ main.py:84   handle(body, parent_trace_id=traceparent) called
    │
    ├─ proxy.py:34  t0 = time.perf_counter()
    ├─ proxy.py:36  TraceRecord created with new UUID
    │
    ├─ proxy.py:46  detect_injection(request.messages)
    │                 injection.py:61  scans user message text with regex
    │                 returns InjectionResult {detected, risk_level, action}
    ├─ proxy.py:50  if detected: increment prometheus counter
    ├─ proxy.py:53  if action=="block": raise ValueError → 503
    │
    ├─ proxy.py:56  classify(request)
    │                 classifier.py:74  extracts full text from all messages
    │                 classifier.py:78  token count approx = len(text)//4
    │                 classifier.py:82  scores 9 features (0-100 each)
    │                 classifier.py:138 weighted sum → composite_score
    │                 classifier.py:152 15→small, 15-25→medium(conservative), 25-65→medium, 65+→large
    │                 returns ClassifierResult
    ├─ proxy.py:57  trace.original_tokens, tier, composite_score updated
    │
    ├─ proxy.py:63  check_and_reserve(user_id, original_tokens)
    │                 budget.py:34  Redis INCR on rpm_key, check vs 60 rpm limit
    │                 budget.py:55  Redis GET on spend_key, check vs $5 daily limit
    │                 fail-open: Redis down → (True, "")
    ├─ proxy.py:64  if not allowed: raise ValueError → 503
    │
    ├─ proxy.py:68  evaluate_rules(messages, latency_critical)
    │                 engine.py:85  PII detection always runs first
    │                 engine.py:93  iterates _rules list (loaded from DB at startup)
    │                 returns RuleDecision {restricted_providers, max_tier, pii_detected}
    │
    ├─ proxy.py:73  t_opt = perf_counter()
    ├─ proxy.py:74  opt_pipeline.run(request, original_tokens, tier)
    │                 pipeline.py:31  dedup.deduplicate(messages)
    │                   dedup.py:44    if len <= 3: return unchanged
    │                   dedup.py:49    fastembed batch embed all messages
    │                   dedup.py:65    cosine similarity pairwise check
    │                   dedup.py:78    keep newer of near-duplicate pairs
    │                 pipeline.py:36  sliding_window.apply(messages, session_id)
    │                   sw.py:213      if len(non_system) <= 8: return unchanged
    │                   sw.py:224      _load_state(session_id) from Redis
    │                   sw.py:226      if state: inject summary + unsummarized turns
    │                   sw.py:257      if no state: return unchanged, fire background summarize
    │                 pipeline.py:41  minifier.minify(messages, tier)
    │                   minifier.py:105 if tokens < 50 or ratio >= 0.60: return unchanged
    │                   minifier.py:113 regex filler strip
    │                   minifier.py:118 if large prompt + medium/large tier: Haiku rewrite
    │                 returns OptimizationResult {compressed_messages, ratio, techniques}
    ├─ proxy.py:75  trace.optimizer_ms = ms since t_opt
    │
    ├─ proxy.py:81  route(request, classifier, opt_result.compressed_messages, rule_decision, trace)
    │                 router.py:124  t_start = perf_counter()
    │                 router.py:129  semantic_cache.get(model, messages)
    │                   semantic.py:62  _last_user_message(messages) → last user text
    │                   semantic.py:63  if time_sensitive or context_reference: return None
    │                   semantic.py:67  _embed(last_user) → 384-dim vector
    │                   semantic.py:69  pgvector cosine query, threshold 0.95
    │                   returns stored response dict or None
    │                 router.py:130  if cache hit: update trace, return cached response
    │                 router.py:146  _tier_from_rule_max: apply max_tier rule if set
    │                 router.py:157  get_providers_for_tier(tier) → sorted by cost
    │                 router.py:177  for provider in candidates:
    │                   router.py:178  if await is_open(provider): skip (circuit breaker)
    │                   router.py:181  _build_kwargs(model_id, messages, request, stream=False)
    │                     router.py:104  if Anthropic: add cache_control to system messages
    │                   router.py:85   litellm.acompletion(**kwargs)
    │                   router.py:191  record actual cost, build RoutingDecision
    │                   router.py:196  semantic_cache.set(...) → asyncio.create_task
    │                   router.py:199  update prometheus metrics
    │                   router.py:226  record_success(provider) → reset circuit breaker
    │                   returns (response_dict, RoutingDecision)
    │                 on exception: record_failure(provider), try next provider
    │
    ├─ proxy.py:86  record_spend(user_id, actual_usd) → asyncio.create_task
    ├─ proxy.py:94  maybe_evaluate(messages, response_content, tier, trace_id, model) → asyncio.create_task
    │                 judge.py:58   if tier != "small": return
    │                 judge.py:60   if random() > 0.02: return
    │                 judge.py:62   asyncio.create_task(_evaluate(...))
    │                   judge.py:91  litellm.acompletion(claude-opus-4-5, score 1-10)
    │                   judge.py:107 INSERT INTO judge_scores
    │                   judge.py:112 if flagged: judge_underrouted_total.inc()
    │
    ├─ proxy.py:97  capture prompt_payload, compressed_prompt_payload, response_payload
    ├─ proxy.py:103 PII masking if rule_decision.pii_detected
    ├─ proxy.py:111 response["_gateway"] = {trace_id, tier, provider, cost, ...}
    │
    └─ proxy.py:119 finally: tracer.write_background(trace)
                      trace.py:79   asyncio.create_task(write(record))
                        trace.py:16  INSERT INTO traces (...all fields...)
```

---

## Database Schema

### `traces`
One row per request. The core audit table.

Key columns to understand:
- `original_tokens` — before optimization (classifier used this)
- `compressed_tokens` — after optimization (actual tokens sent to LLM)
- `compression_ratio` — `1 - (compressed/original)`. 0 = no compression. 0.7 = 70% reduction.
- `techniques_applied` — TEXT array: ["semantic_dedup", "sliding_window_cached", "prompt_minify"]
- `cache_hit` / `cache_level` — if True, `prompt_tokens` and `completion_tokens` will be 0 (no LLM call)
- `actual_usd` vs `projected_usd` — projected is what it would have cost at Opus pricing. `saved_usd = projected - actual`.
- `parent_trace_id` — W3C traceparent from caller, for correlation with upstream tracing systems
- `prompt_payload` / `response_payload` — actual text (NULL for streaming, masked if PII)
- `pii_in_payload` — True means payloads were masked before storage

**Query patterns that work well:**
```sql
-- Cost by user last 24h
SELECT user_id, SUM(actual_usd) FROM traces
WHERE created_at > NOW() - INTERVAL '24h' GROUP BY user_id ORDER BY 2 DESC;

-- Underrouted requests (flagged by judge)
SELECT t.trace_id, t.prompt_payload, j.score
FROM traces t JOIN judge_scores j ON t.trace_id::text = j.trace_id
WHERE j.flagged = true ORDER BY j.created_at DESC LIMIT 20;

-- Cache effectiveness
SELECT COUNT(*) FILTER (WHERE cache_hit) * 100.0 / COUNT(*) AS hit_rate
FROM traces WHERE created_at > NOW() - INTERVAL '24h';
```

### `semantic_cache`
- `embedding` — vector(384) — fastembed BAAI/bge-small-en-v1.5
- `model` — provider model string (used in WHERE clause so cache is per-model)
- `request_body` — full messages array (stored but not used for lookup — lookup is by embedding)
- `response_body` — the full response dict returned on cache hit
- `hit_count` — incremented on each cache hit (data exists, nothing reads it yet)
- `expires_at` — TTL-based expiry (default 2 hours). Rows expire from queries but are never deleted.

IVFFlat index with `lists=100` — good for < 1M rows, degrades above that without REINDEX.

### `judge_scores`
- `trace_id` — TEXT (not UUID FK — loose coupling intentional)
- `score` — FLOAT 1.0-10.0
- `flagged` — TRUE when score < 6.0
- Primary key is `trace_id` with ON CONFLICT DO UPDATE — re-evaluating a trace overwrites the score

### `routing_rules`
- `condition` / `action` — JSONB. Condition keys: `pii_detected`, `daily_spend_gt_usd`, `header_x_latency_critical`. Action keys: `restrict_providers`, `max_tier`, `strategy`.
- Hot-reloaded via `POST /admin/rules/reload` without restart.

### `api_keys`
- `key_hash` — SHA-256 of the raw key. The raw key is never stored.
- `user_id` — format `key_{first_8_chars_of_uuid}` — this is what shows up in traces
- Partial index on `key_hash WHERE is_active = TRUE` — only active keys are fast-lookupable

### `feedback`
Simple: trace_id + rating (1-5) + optional comment. No FK constraint on trace_id — won't break if the trace is deleted.

---

## Redis Key Reference

| Key | Type | TTL | Purpose |
|-----|------|-----|---------|
| `llmgw:budget:spend:{user_id}` | float | 86400s (24h) | Daily USD spend |
| `llmgw:budget:rpm:{user_id}` | int | 60s | Requests per minute |
| `llmgw:cb:failures:{provider}` | int | 60s | Circuit breaker failure count |
| `llmgw:cb:open:{provider}` | "1" | 60s | Circuit breaker open flag |
| `llmgw:summary:{session_id}` | JSON | 3600s (1h) | Sliding window summary state |

**Summary JSON structure:**
```json
{
  "summary": "Earlier conversation was about...",
  "summarized_through": 12,
  "created_at": 1700000000
}
```
`summarized_through` is the 0-based index of the last non-system turn included in the summary.

---

## Honest State of Each Component

| Component | State | Notes |
|-----------|-------|-------|
| Classifier | Good | Near-boundary conservative routing added. Main gap: short plain-language hard questions. |
| Semantic cache | Good | Sound design, 0.95 threshold is conservative. No eviction policy is a maintenance problem at scale. |
| Circuit breaker | Good | Correct fail-open behavior. No true half-open state (TTL expiry acts as half-open). |
| Budget enforcement | Good | Soft race condition under concurrency. Fail-open is correct design. |
| Routing + fallback | Good | Cheapest-first, escalates on unavailability. No per-request timeout. |
| Prometheus metrics | Good | 13 metrics with correct label cardinality. OTel GenAI naming convention. |
| PostgreSQL traces | Good | Full payload storage now. Streaming path missing response_payload. |
| Alerting rules | Good | 7 rules auto-provisioned. Notification channels (Slack/email) need manual setup. |
| Injection detection | Weak | Regex only. Covers obvious patterns, misses sophisticated attacks. |
| Sliding window | Obsolete | 128K-1M context windows make this unnecessary for most cases. Still useful for 20K+ token sessions. |
| Prompt minifier | Marginal | Regex strip is free and harmless. Haiku rewrite has marginal economics at current pricing. |
| Semantic dedup | Marginal | Useful for genuinely repetitive multi-turn conversations. Overhead on short ones was fixed (<=3 skip). |
| Judge feedback loop | Newly fixed | Was broken (missing await). Now correctly increments counter and surfaces at /admin/judge/stats. |
| Auth | New | Opt-in. Works. No key rotation mechanism. |
| Payload masking | New | PII masked before storage. Masking and detection patterns are in separate files — keep them in sync. |

---

## Things That Will Bite You

**1. get_engine() is async everywhere except where you forget**
Every new DB-touching function must `await get_engine()`. The original `judge.py` got this wrong and silently swallowed errors for all judge scores. If DB writes seem to silently not work, check for missing await.

**2. The semantic cache model parameter is the full model string**
`semantic_cache.get(request.model, messages)` — `request.model` is whatever the client sent (usually `"auto"`). The cache stores and queries by this model string. If a client sends `"gpt-4o"` as the model, it won't hit cache entries stored under `"auto"`. Check what model string your client sends.

**3. litellm.drop_params=True hides Anthropic fields from non-Anthropic logs**
The `cache_control` added to system messages for Anthropic prefix caching is stripped for other providers. This is correct behavior but can be confusing when debugging — the messages dict you log may not be what actually went to OpenAI/Gemini.

**4. Pydantic V2 populate_by_name warning**
`ChatCompletionRequest` uses V1-style `class Config`. It works but emits deprecation warnings. When you see `PydanticDeprecatedSince20` in test output, this is why.

**5. The eval script's 90% accuracy is on 22 constructed cases**
Don't cite this as validation. It's a smoke test. The 2 documented misses are both short plain-language prompts with no structural signals.

**6. Provider prices in code may be stale**
`_DEFAULT_PROVIDERS` in `registry.py` has hardcoded prices. LLM API prices change frequently. The cost savings calculations depend on these being accurate. Check against actual current pricing if the numbers matter.

**7. Streaming traces have no response_payload**
`proxy.py:handle_stream()` captures `prompt_payload` and `compressed_prompt_payload` but never sets `response_payload`. Streaming traces will have `response_payload = NULL` in the DB. If you query traces for payload data and get a lot of NULLs, this is why.

**8. Session summaries have 1-hour TTL in Redis**
`llmgw:summary:{session_id}` expires after 1 hour. If a user comes back after 1 hour, the first request in the resumed session gets uncompressed (no summary available), and a fresh summarization is queued. The second request gets the summary. This is by design but may surprise you.

**9. PII detection and masking use separate pattern lists**
`rules/engine.py:_PII_PATTERNS` and `security/masking.py:_MASKS` both define the same 5 patterns independently. If you add a new PII pattern to one, add it to both.

**10. The admin UI's showTab() was rewritten to fix the new Quality tab**
The original tab switching used `t.textContent.toLowerCase().includes(name)` — a text match. This broke with "Circuit Breakers" and "Quality". The new version uses `onclick` attribute matching. If you add a new tab, make sure the `onclick` attribute matches the tab ID exactly.

---

## If You Change X, Also Change Y

| If you change... | Also change... |
|-----------------|----------------|
| Classifier thresholds (`classifier.py:152`) | Update eval dataset expected tiers, re-run `eval.py` |
| TraceRecord fields (`models.py`) | `telemetry/trace.py` INSERT statement, `scripts/init.sql` CREATE TABLE, `scripts/migrate_v2.sql` ALTER TABLE |
| PII patterns (`rules/engine.py:_PII_PATTERNS`) | `security/masking.py:_MASKS` |
| Provider list (`providers/registry.py:_DEFAULT_PROVIDERS`) | `scripts/init.sql` provider_registry INSERT, check that tier strings match `RoutingTier` enum |
| Prometheus metric names (`telemetry/metrics.py`) | `grafana/dashboards/llm-gateway.json` panel queries, `grafana/provisioning/alerting/rules.yaml` PromQL expressions |
| `semantic_cache_threshold` default (`config.py`) | README documents it as 0.92 — keep them consistent |
| Budget key format (`budget.py:_SPEND_PREFIX`) | Redis keys in DEVELOPER_NOTES (this file) |
| Auth logic (`security/auth.py`) | `main.py:chat_completions` Depends parameter, `scripts/init.sql` api_keys table |
| Sliding window Redis key (`sliding_window.py:_PREFIX`) | `main.py:invalidate_session_summary` which hardcodes `llmgw:summary:` |

---

## Interview Questions — Answer These Cold

**Q: Why classify before optimizing?**
If you compressed the prompt first, the token count would look smaller and you'd under-route. A 500-token complex question that compresses to 150 tokens would score 0 on `token_count` and potentially route to small. Classification must see the original prompt.

**Q: Why embed only the last user message in the semantic cache?**
If you embedded the full conversation, two users asking the same question in different sessions would have completely different vectors (different conversation histories). The cache would never hit across sessions. Embedding just the query preserves cross-session matching.

**Q: What happens if Redis goes down?**
Budget checks fail-open (requests pass through). Circuit breaker checks fail-open (all providers treated as healthy). Session summaries are unavailable (sliding window falls back to naive truncation). The gateway continues serving requests — Redis downtime does not cause gateway downtime.

**Q: How does Anthropic prefix caching work here?**
`_build_kwargs()` in `router.py` adds `"cache_control": {"type": "ephemeral"}` to system messages when routing to Anthropic models. `litellm.drop_params=True` silently strips this for non-Anthropic providers. First request pays 1.25×. Subsequent requests where the system prompt hasn't changed pay 0.10× on those tokens.

**Q: What's the judge feedback loop?**
2% of small-tier responses are shadow-evaluated by Opus (1-10 scale). Score < 6 → flagged as potential underrouting. The flag increments `llmgw_judge_underrouted_total`, which feeds a Grafana alert (> 10 flagged/hour → alert fires). `GET /admin/judge/stats` shows the aggregate. The loop does NOT auto-recalibrate classifier thresholds — that's a known gap.

**Q: What's the race condition in budget enforcement?**
`check_and_reserve` reads current spend and compares against limit. `record_spend` runs async after the response returns. Under concurrent requests, two can both read spend before either has written. Worst case: overspend of one request. Fix would be Redis Lua script for atomic read-compare-increment. Current behavior is acceptable for soft enforcement.

**Q: How does the circuit breaker work?**
3 consecutive failures within 60s → `llmgw:cb:open:{provider}` set to "1" with 60s TTL → `is_open()` returns True → provider skipped in routing loop → gateway tries next provider in tier. After 60s the key expires → `is_open()` returns False → provider is eligible again. Fail-open: Redis down → all providers treated as closed (healthy).

**Q: What does `litellm.drop_params=True` do?**
Tells LiteLLM to silently ignore any parameters that a provider doesn't support. The specific use case here: Anthropic prefix caching adds `cache_control` to messages. OpenAI and Gemini don't support this field — without `drop_params`, they'd return an error. With it, the field is stripped before the API call.

**Q: Why was the Redis exact cache removed?**
SHA-256 hash of the full request — any character difference (capitalization, punctuation, minor rephrasing) produces a miss. Real conversational traffic hit rate < 2%. The semantic cache (pgvector cosine similarity) handles all the cases the exact cache would, plus paraphrases. Two cache tiers added infra complexity and an extra network hop with no meaningful benefit.

**Q: What does the classifier get wrong?**
Short plain-language questions that are semantically complex but have no structural signals: no code, no keywords from the list, under 200 tokens. Example: "Is linearizability always necessary for a consistent user experience?" — this would score near 0 and route to small. Near-boundary conservative routing (15-25 → medium) reduces these failures but doesn't eliminate them. The correct fix is embedding-based routing for near-boundary prompts.
