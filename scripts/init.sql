CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS "uuid-ossp";

-- Semantic cache store
CREATE TABLE IF NOT EXISTS semantic_cache (
    id          UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    cache_key   TEXT NOT NULL,
    prompt_hash TEXT NOT NULL,
    embedding   vector(384),
    request_body JSONB NOT NULL,
    response_body JSONB NOT NULL,
    model       TEXT NOT NULL,
    provider    TEXT NOT NULL,
    hit_count   INTEGER DEFAULT 0,
    created_at  TIMESTAMPTZ DEFAULT NOW(),
    expires_at  TIMESTAMPTZ
);

CREATE INDEX IF NOT EXISTS idx_semantic_cache_embedding
    ON semantic_cache USING ivfflat (embedding vector_cosine_ops) WITH (lists = 100);
CREATE INDEX IF NOT EXISTS idx_semantic_cache_key ON semantic_cache (cache_key);
CREATE INDEX IF NOT EXISTS idx_semantic_cache_expires ON semantic_cache (expires_at);

-- Full request traces
CREATE TABLE IF NOT EXISTS traces (
    trace_id        UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    session_id      TEXT,
    user_id         TEXT,
    tag             TEXT,
    created_at      TIMESTAMPTZ DEFAULT NOW(),

    -- Distributed tracing
    parent_trace_id TEXT,

    -- Classifier
    original_tokens     INTEGER,
    composite_score     INTEGER,
    tier                TEXT,
    classifier_latency_ms INTEGER,

    -- Optimization
    compressed_tokens   INTEGER,
    techniques_applied  TEXT[],
    compression_ratio   FLOAT,

    -- Latency breakdown
    cache_lookup_ms     INTEGER DEFAULT 0,
    optimizer_ms        INTEGER DEFAULT 0,

    -- Routing
    method          INTEGER,
    provider        TEXT,
    model           TEXT,
    cache_hit       BOOLEAN DEFAULT FALSE,
    cache_level     TEXT,

    -- Execution
    prompt_tokens       INTEGER,
    completion_tokens   INTEGER,
    ttft_ms             INTEGER,
    total_latency_ms    INTEGER,
    finish_reason       TEXT,
    error               TEXT,

    -- Cost
    actual_usd          FLOAT,
    projected_usd       FLOAT,
    saved_usd           FLOAT,

    -- Security
    injection_detected  BOOLEAN DEFAULT FALSE,
    injection_risk      TEXT DEFAULT 'none',

    -- Budget
    budget_remaining_usd FLOAT,

    -- Payload storage (PII masked when pii_in_payload=true)
    pii_in_payload          BOOLEAN DEFAULT FALSE,
    prompt_payload          JSONB,
    response_payload        TEXT,
    compressed_prompt_payload JSONB
);

CREATE INDEX IF NOT EXISTS idx_traces_created ON traces (created_at DESC);
CREATE INDEX IF NOT EXISTS idx_traces_user ON traces (user_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_traces_provider ON traces (provider, created_at DESC);

-- LLM-as-judge quality scores (2% sample of small-tier responses)
CREATE TABLE IF NOT EXISTS judge_scores (
    trace_id    TEXT PRIMARY KEY,
    model_id    TEXT NOT NULL,
    score       FLOAT NOT NULL,       -- 1.0–10.0 quality score from Opus
    flagged     BOOLEAN DEFAULT FALSE, -- true when score < 6 (likely underrouted)
    created_at  TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_judge_flagged ON judge_scores (flagged, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_judge_model ON judge_scores (model_id, created_at DESC);

-- User feedback on responses
CREATE TABLE IF NOT EXISTS feedback (
    id          UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    trace_id    TEXT NOT NULL,
    user_id     TEXT,
    rating      INTEGER CHECK (rating BETWEEN 1 AND 5),
    comment     TEXT,
    created_at  TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_feedback_trace ON feedback (trace_id);
CREATE INDEX IF NOT EXISTS idx_feedback_created ON feedback (created_at DESC);

-- API key authentication
CREATE TABLE IF NOT EXISTS api_keys (
    id          UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    key_hash    TEXT UNIQUE NOT NULL,
    user_id     TEXT NOT NULL,
    description TEXT DEFAULT '',
    is_active   BOOLEAN DEFAULT TRUE,
    created_at  TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_api_keys_hash ON api_keys (key_hash) WHERE is_active = TRUE;

-- Routing rules
CREATE TABLE IF NOT EXISTS routing_rules (
    id          UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    name        TEXT UNIQUE NOT NULL,
    priority    INTEGER NOT NULL,
    condition   JSONB NOT NULL,
    action      JSONB NOT NULL,
    enabled     BOOLEAN DEFAULT TRUE,
    created_at  TIMESTAMPTZ DEFAULT NOW(),
    updated_at  TIMESTAMPTZ DEFAULT NOW()
);

-- Seed default rules
INSERT INTO routing_rules (name, priority, condition, action) VALUES
('pii-restrict',     1, '{"pii_detected": true}',              '{"restrict_providers": ["bedrock", "local"]}'),
('budget-cap',       2, '{"daily_spend_gt_usd": 5.0}',         '{"max_tier": "small"}'),
('latency-critical', 3, '{"header_x_latency_critical": true}', '{"strategy": "cache_then_tier1"}')
ON CONFLICT (name) DO NOTHING;

-- Provider registry
CREATE TABLE IF NOT EXISTS provider_registry (
    id              UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    provider        TEXT NOT NULL,
    model_id        TEXT NOT NULL UNIQUE,
    display_name    TEXT,
    tier            TEXT NOT NULL,
    cost_per_m_input  FLOAT NOT NULL,
    cost_per_m_output FLOAT NOT NULL,
    context_window  INTEGER NOT NULL,
    supports_tools  BOOLEAN DEFAULT FALSE,
    supports_vision BOOLEAN DEFAULT FALSE,
    is_active       BOOLEAN DEFAULT TRUE,
    updated_at      TIMESTAMPTZ DEFAULT NOW()
);

INSERT INTO provider_registry (provider, model_id, display_name, tier, cost_per_m_input, cost_per_m_output, context_window, supports_tools, supports_vision) VALUES
('anthropic', 'claude-haiku-4-5',   'Claude Haiku 4.5',   'small',  0.80,  4.00,  200000, TRUE,  FALSE),
('openai',    'gpt-4o-mini',        'GPT-4o mini',        'small',  0.15,  0.60,  128000, TRUE,  TRUE),
('google',    'gemini-2.0-flash',   'Gemini 2.0 Flash',   'small',  0.10,  0.40, 1000000, TRUE,  TRUE),
('anthropic', 'claude-sonnet-4-5',  'Claude Sonnet 4.5',  'medium', 3.00, 15.00,  200000, TRUE,  TRUE),
('openai',    'gpt-4o',             'GPT-4o',             'medium', 2.50, 10.00,  128000, TRUE,  TRUE),
('anthropic', 'claude-opus-4-5',    'Claude Opus 4.5',    'large', 15.00, 75.00,  200000, TRUE,  TRUE),
('openai',    'gpt-4.5-preview',    'GPT-4.5',            'large', 75.00,150.00,  128000, TRUE,  TRUE),
('mistral',   'codestral-latest',   'Codestral',          'specialized', 1.00, 3.00, 32000, TRUE, FALSE)
ON CONFLICT (model_id) DO NOTHING;
