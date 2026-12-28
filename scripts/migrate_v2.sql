-- Migration: v1 → v2 (run once on existing deployments)
-- init.sql already includes these for fresh setups.

DO $$ BEGIN

    -- Traces: distributed tracing
    IF NOT EXISTS (SELECT 1 FROM information_schema.columns WHERE table_name='traces' AND column_name='parent_trace_id') THEN
        ALTER TABLE traces ADD COLUMN parent_trace_id TEXT;
    END IF;

    -- Traces: latency breakdown
    IF NOT EXISTS (SELECT 1 FROM information_schema.columns WHERE table_name='traces' AND column_name='cache_lookup_ms') THEN
        ALTER TABLE traces ADD COLUMN cache_lookup_ms INTEGER DEFAULT 0;
    END IF;
    IF NOT EXISTS (SELECT 1 FROM information_schema.columns WHERE table_name='traces' AND column_name='optimizer_ms') THEN
        ALTER TABLE traces ADD COLUMN optimizer_ms INTEGER DEFAULT 0;
    END IF;

    -- Traces: payload storage
    IF NOT EXISTS (SELECT 1 FROM information_schema.columns WHERE table_name='traces' AND column_name='pii_in_payload') THEN
        ALTER TABLE traces ADD COLUMN pii_in_payload BOOLEAN DEFAULT FALSE;
    END IF;
    IF NOT EXISTS (SELECT 1 FROM information_schema.columns WHERE table_name='traces' AND column_name='prompt_payload') THEN
        ALTER TABLE traces ADD COLUMN prompt_payload JSONB;
    END IF;
    IF NOT EXISTS (SELECT 1 FROM information_schema.columns WHERE table_name='traces' AND column_name='response_payload') THEN
        ALTER TABLE traces ADD COLUMN response_payload TEXT;
    END IF;
    IF NOT EXISTS (SELECT 1 FROM information_schema.columns WHERE table_name='traces' AND column_name='compressed_prompt_payload') THEN
        ALTER TABLE traces ADD COLUMN compressed_prompt_payload JSONB;
    END IF;

END $$;

-- New tables (safe to run multiple times)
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

CREATE TABLE IF NOT EXISTS api_keys (
    id          UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    key_hash    TEXT UNIQUE NOT NULL,
    user_id     TEXT NOT NULL,
    description TEXT DEFAULT '',
    is_active   BOOLEAN DEFAULT TRUE,
    created_at  TIMESTAMPTZ DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_api_keys_hash ON api_keys (key_hash) WHERE is_active = TRUE;
