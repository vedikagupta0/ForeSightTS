-- ===============================================================================
-- ForeSightTS Database Schema
-- ===============================================================================
--
-- Access Control Architecture:
--   * App Service Role: The backend connects via the project's direct `postgres`
--     connection string. That role bypasses Row-Level Security (RLS), so backend
--     Python logic (core/workspace.py -> require_role) acts as the real gatekeeper.
--   * REST API / Client Access: Supabase exposes tables in `public` via REST,
--     reachable via the public "anon" key. RLS is enabled on EVERY table with
--     read-only SELECT policies for verified workspace members and NO write
--     policies (no external client can insert/update/delete directly).
--
-- Storage Notice:
--   * Dataset rows themselves are NOT stored here. They live as Parquet files
--     in Supabase Storage (bucket: `datasets`).
--   * The `datasets` table stores metadata, schemas, parameters, and storage paths.
-- ===============================================================================


-- ===============================================================================
-- 1. PROFILES, WORKSPACES & MEMBERS
-- ===============================================================================

-- User Profiles (mirrors auth.users)
CREATE TABLE IF NOT EXISTS profiles (
    user_id      UUID PRIMARY KEY REFERENCES auth.users (id) ON DELETE CASCADE,
    display_name TEXT NOT NULL,
    email        TEXT,
    created_at   TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- Workspaces
CREATE TABLE IF NOT EXISTS workspaces (
    id           UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    name         TEXT NOT NULL CHECK (char_length(btrim(name)) BETWEEN 1 AND 80),
    code         TEXT NOT NULL UNIQUE CHECK (code ~ '^[A-Z0-9]{8}$'), -- 8-character share code
    default_role TEXT NOT NULL DEFAULT 'editor' CHECK (default_role IN ('viewer', 'editor')),
    created_by   UUID REFERENCES profiles (user_id) ON DELETE SET NULL,
    created_at   TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- Workspace Membership
CREATE TABLE IF NOT EXISTS members (
    workspace_id UUID NOT NULL REFERENCES workspaces (id) ON DELETE CASCADE,
    user_id      UUID NOT NULL REFERENCES profiles (user_id) ON DELETE CASCADE,
    role         TEXT NOT NULL CHECK (role IN ('viewer', 'editor', 'owner')),
    joined_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (workspace_id, user_id)
);

CREATE INDEX IF NOT EXISTS members_user_idx ON members (user_id);


-- ===============================================================================
-- 2. DATASETS & STORAGE
-- ===============================================================================
-- kind = 'raw'      : File as uploaded by user (stored as Parquet).
-- kind = 'prepared' : Cleaned long table [unique_id, ds, y] produced from raw
--                     files after join, schema confirmation, and missing-value fill.
--                     Never overwrites existing rows; always generates a new row.

CREATE TABLE IF NOT EXISTS datasets (
    id           UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    workspace_id UUID NOT NULL REFERENCES workspaces (id) ON DELETE CASCADE,
    name         TEXT NOT NULL,
    kind         TEXT NOT NULL CHECK (kind IN ('raw', 'prepared')),
    parent_id    UUID REFERENCES datasets (id) ON DELETE CASCADE,     -- Main source of a prepared dataset
    version      INT NOT NULL DEFAULT 1,
    source_ids   JSONB NOT NULL DEFAULT '[]'::jsonb,                  -- All raw dataset IDs that contributed
    params_hash  TEXT,                                                -- SHA hash of join + schema + fill settings
    params       JSONB,
    schema_json  JSONB,
    fill_summary JSONB,
    join_sql     TEXT,
    content_hash TEXT NOT NULL,                                       -- SHA-256 of stored Parquet payload
    storage_path TEXT NOT NULL,
    size_bytes   BIGINT NOT NULL CHECK (size_bytes >= 0),
    n_rows       BIGINT NOT NULL CHECK (n_rows >= 0),
    created_by   UUID REFERENCES profiles (user_id) ON DELETE SET NULL,
    created_at   TIMESTAMPTZ NOT NULL DEFAULT now(),

    -- Constraints on raw vs. prepared datasets
    CHECK (
        (kind = 'raw' AND parent_id IS NULL)
        OR
        (kind = 'prepared' AND parent_id IS NOT NULL AND params_hash IS NOT NULL)
    )
);

CREATE INDEX IF NOT EXISTS datasets_ws_idx ON datasets (workspace_id, created_at);

-- De-duplication: Re-uploading the identical file or re-applying identical settings reuses the existing row
CREATE UNIQUE INDEX IF NOT EXISTS datasets_raw_unique
    ON datasets (workspace_id, content_hash)
    WHERE kind = 'raw';

CREATE UNIQUE INDEX IF NOT EXISTS datasets_prepared_unique
    ON datasets (parent_id, params_hash)
    WHERE kind = 'prepared';

-- Single-editor lock per dataset: Leases expire automatically (see store.acquire_lease)
CREATE TABLE IF NOT EXISTS edit_leases (
    dataset_id UUID PRIMARY KEY REFERENCES datasets (id) ON DELETE CASCADE,
    user_id    UUID NOT NULL REFERENCES profiles (user_id) ON DELETE CASCADE,
    expires_at TIMESTAMPTZ NOT NULL
);


-- ===============================================================================
-- 3. RUNS, METRICS & FORECASTS
-- ===============================================================================

-- Experimentation / Training Runs
CREATE TABLE IF NOT EXISTS runs (
    id           UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    workspace_id UUID NOT NULL REFERENCES workspaces (id) ON DELETE CASCADE,
    dataset_id   UUID NOT NULL REFERENCES datasets (id) ON DELETE CASCADE,
    run_by       UUID REFERENCES profiles (user_id) ON DELETE SET NULL,
    horizon      INT NOT NULL CHECK (horizon > 0),
    n_windows    INT NOT NULL CHECK (n_windows > 0),
    config       JSONB NOT NULL DEFAULT '{}'::jsonb,
    best_model   TEXT,
    best_mase    DOUBLE PRECISION,
    created_at   TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS runs_ws_idx ON runs (workspace_id, created_at DESC);

-- Model Leaderboard Metrics (one entry per model per run)
CREATE TABLE IF NOT EXISTS metrics (
    run_id          UUID NOT NULL REFERENCES runs (id) ON DELETE CASCADE,
    model           TEXT NOT NULL,
    tier            TEXT,
    rank            INT,
    mae             DOUBLE PRECISION,
    rmse            DOUBLE PRECISION,
    mape            DOUBLE PRECISION,
    mase            DOUBLE PRECISION,
    dir_acc         DOUBLE PRECISION,
    lift_vs_snaive  DOUBLE PRECISION,
    beats_baseline  BOOLEAN,
    fit_seconds     DOUBLE PRECISION,
    predict_seconds DOUBLE PRECISION,
    peak_ram_mb     DOUBLE PRECISION,
    size_kb         DOUBLE PRECISION,
    n_params        BIGINT,
    PRIMARY KEY (run_id, model)
);

-- Point and Prediction Intervals (for the chosen winning model)
CREATE TABLE IF NOT EXISTS forecasts (
    run_id    UUID NOT NULL REFERENCES runs (id) ON DELETE CASCADE,
    model     TEXT NOT NULL,
    unique_id TEXT NOT NULL,
    ds        TIMESTAMP NOT NULL,
    yhat      DOUBLE PRECISION,
    lo80      DOUBLE PRECISION,
    hi80      DOUBLE PRECISION,
    lo95      DOUBLE PRECISION,
    hi95      DOUBLE PRECISION,
    PRIMARY KEY (run_id, unique_id, ds)
);


-- ===============================================================================
-- 4. CHAT & COLLABORATION
-- ===============================================================================

CREATE TABLE IF NOT EXISTS chat_threads (
    id           UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    workspace_id UUID NOT NULL REFERENCES workspaces (id) ON DELETE CASCADE,
    owner_id     UUID NOT NULL REFERENCES profiles (user_id) ON DELETE CASCADE,
    title        TEXT NOT NULL,
    shared       BOOLEAN NOT NULL DEFAULT FALSE, -- FALSE = private to owner; TRUE = shared with workspace
    created_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at   TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS chat_threads_ws_idx ON chat_threads (workspace_id, updated_at DESC);

CREATE TABLE IF NOT EXISTS chat_messages (
    id         BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    thread_id  UUID NOT NULL REFERENCES chat_threads (id) ON DELETE CASCADE,
    role       TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
    content    TEXT NOT NULL,
    tools_used JSONB NOT NULL DEFAULT '[]'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS chat_messages_thread_idx ON chat_messages (thread_id, id);


-- ===============================================================================
-- 5. ROW-LEVEL SECURITY (RLS) & HELPER FUNCTIONS
-- ===============================================================================

-- Helper function: Returns TRUE if the requesting user belongs to the given workspace
CREATE OR REPLACE FUNCTION is_member(ws UUID)
RETURNS BOOLEAN
LANGUAGE sql
STABLE
SECURITY DEFINER
SET search_path = ''
AS $$
    SELECT EXISTS (
        SELECT 1
        FROM public.members m
        WHERE m.workspace_id = ws
          AND m.user_id = (SELECT auth.uid())
    );
$$;

-- Enable Row-Level Security across all tables
ALTER TABLE profiles      ENABLE ROW LEVEL SECURITY;
ALTER TABLE workspaces    ENABLE ROW LEVEL SECURITY;
ALTER TABLE members       ENABLE ROW LEVEL SECURITY;
ALTER TABLE datasets      ENABLE ROW LEVEL SECURITY;
ALTER TABLE edit_leases   ENABLE ROW LEVEL SECURITY;
ALTER TABLE runs          ENABLE ROW LEVEL SECURITY;
ALTER TABLE metrics       ENABLE ROW LEVEL SECURITY;
ALTER TABLE forecasts     ENABLE ROW LEVEL SECURITY;
ALTER TABLE chat_threads  ENABLE ROW LEVEL SECURITY;
ALTER TABLE chat_messages ENABLE ROW LEVEL SECURITY;

-- Reset existing read policies
DROP POLICY IF EXISTS profiles_read_own     ON profiles;
DROP POLICY IF EXISTS workspaces_read       ON workspaces;
DROP POLICY IF EXISTS members_read          ON members;
DROP POLICY IF EXISTS datasets_read         ON datasets;
DROP POLICY IF EXISTS edit_leases_read      ON edit_leases;
DROP POLICY IF EXISTS runs_read             ON runs;
DROP POLICY IF EXISTS metrics_read          ON metrics;
DROP POLICY IF EXISTS forecasts_read        ON forecasts;
DROP POLICY IF EXISTS chat_threads_read     ON chat_threads;
DROP POLICY IF EXISTS chat_messages_read    ON chat_messages;

-- Define SELECT (read-only) policies for authenticated members
CREATE POLICY profiles_read_own ON profiles
    FOR SELECT
    USING (user_id = (SELECT auth.uid()));

CREATE POLICY workspaces_read ON workspaces
    FOR SELECT
    USING (is_member(id));

CREATE POLICY members_read ON members
    FOR SELECT
    USING (is_member(workspace_id));

CREATE POLICY datasets_read ON datasets
    FOR SELECT
    USING (is_member(workspace_id));

CREATE POLICY runs_read ON runs
    FOR SELECT
    USING (is_member(workspace_id));

-- Child tables: Visible when their parent record is visible to the member
CREATE POLICY edit_leases_read ON edit_leases
    FOR SELECT
    USING (EXISTS (SELECT 1 FROM datasets d WHERE d.id = dataset_id));

CREATE POLICY metrics_read ON metrics
    FOR SELECT
    USING (EXISTS (SELECT 1 FROM runs r WHERE r.id = run_id));

CREATE POLICY forecasts_read ON forecasts
    FOR SELECT
    USING (EXISTS (SELECT 1 FROM runs r WHERE r.id = run_id));

-- Chat policies: Private by default; viewable by workspace if shared = true
CREATE POLICY chat_threads_read ON chat_threads
    FOR SELECT
    USING (
        owner_id = (SELECT auth.uid())
        OR (shared AND is_member(workspace_id))
    );

CREATE POLICY chat_messages_read ON chat_messages
    FOR SELECT
    USING (EXISTS (SELECT 1 FROM chat_threads t WHERE t.id = thread_id));

-- NOTE: No INSERT / UPDATE / DELETE policies are declared.
-- Direct client mutations are blocked; all writes must go through the trusted backend server.
