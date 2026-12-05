-- Atlas v2 Postgres DDL (isolated atlas_v2_* namespace; zero collision with live rl_data_catalog tables)

CREATE TABLE IF NOT EXISTS atlas_v2_source_registry (
    source_id TEXT PRIMARY KEY,
    status TEXT NOT NULL CHECK (status IN ('Pending', 'Available', 'Excluded', 'Deprecated', 'Removed')),
    exclusion_reason TEXT,
    replacement_source_id TEXT,
    parent_source_id TEXT,
    spec_digest TEXT,
    upstream_digest TEXT,
    converter_digest TEXT,
    env_digest TEXT,
    grader_digest TEXT,
    modes_digest TEXT,
    modes_json JSONB,
    spec_commit_sha TEXT,
    on_main BOOLEAN NOT NULL DEFAULT FALSE,
    upstream_json JSONB,
    final_tasks_uri TEXT,
    final_tasks_sha256 TEXT,
    final_task_count INTEGER,
    commit_receipt_id UUID,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS atlas_v2_repackager_origins (
    source_id TEXT NOT NULL,
    upstream_repo TEXT NOT NULL,
    origin_host TEXT NOT NULL,
    origin_repo TEXT NOT NULL,
    origin_revision TEXT NOT NULL,
    PRIMARY KEY (source_id, upstream_repo)
);

CREATE TABLE IF NOT EXISTS atlas_v2_source_locks (
    source_id TEXT PRIMARY KEY,
    stage TEXT NOT NULL,
    run_id UUID NOT NULL,
    iris_job_id TEXT,
    acquired_at TIMESTAMPTZ NOT NULL,
    lease_expires_at TIMESTAMPTZ NOT NULL
);

CREATE TABLE IF NOT EXISTS atlas_v2_stage_receipts (
    receipt_id UUID PRIMARY KEY,
    source_id TEXT NOT NULL,
    stage TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('valid', 'revoked')),
    stage_commit_sha TEXT NOT NULL,
    input_pin JSONB NOT NULL,
    output_ref JSONB NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    revoked_by_stage TEXT,
    revoked_at TIMESTAMPTZ,
    revoked_reason TEXT
);

CREATE UNIQUE INDEX IF NOT EXISTS atlas_v2_stage_receipts_valid_uidx
    ON atlas_v2_stage_receipts (source_id, stage)
    WHERE status = 'valid';

CREATE INDEX IF NOT EXISTS atlas_v2_stage_receipts_source_stage_idx
    ON atlas_v2_stage_receipts (source_id, stage, created_at DESC);

CREATE TABLE IF NOT EXISTS atlas_v2_ingest_action_items (
    item_id UUID PRIMARY KEY,
    run_id UUID NOT NULL,
    source_id TEXT NOT NULL,
    stage TEXT NOT NULL,
    signature TEXT NOT NULL,
    diagnosis TEXT NOT NULL,
    affected_task_count INTEGER NOT NULL,
    evidence_uri TEXT NOT NULL,
    evidence_sha256 TEXT NOT NULL,
    resolved_at TIMESTAMPTZ,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS atlas_v2_ingest_action_items_run_idx
    ON atlas_v2_ingest_action_items (run_id, signature);

CREATE TABLE IF NOT EXISTS atlas_v2_release_locks (
    lock_key TEXT PRIMARY KEY,
    stage TEXT NOT NULL,
    run_id UUID NOT NULL,
    iris_job_id TEXT,
    acquired_at TIMESTAMPTZ NOT NULL,
    lease_expires_at TIMESTAMPTZ NOT NULL
);

CREATE TABLE IF NOT EXISTS atlas_v2_loads (
    load_id TEXT PRIMARY KEY,
    main_commit_sha TEXT NOT NULL,
    run_id UUID NOT NULL,
    available_sources INTEGER NOT NULL,
    pending_sources INTEGER NOT NULL,
    excluded_sources INTEGER NOT NULL,
    deprecated_sources INTEGER NOT NULL DEFAULT 0,
    total_tasks INTEGER NOT NULL,
    open_action_items_json JSONB NOT NULL DEFAULT '[]'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS atlas_v2_load_sources (
    load_id TEXT NOT NULL REFERENCES atlas_v2_loads (load_id),
    source_id TEXT NOT NULL,
    status TEXT NOT NULL,
    exclusion_reason TEXT,
    replacement_source_id TEXT,
    duplicate_group_id TEXT,
    parent_source_id TEXT,
    overlap_fraction DOUBLE PRECISION,
    relation TEXT,
    final_tasks_uri TEXT,
    final_tasks_sha256 TEXT,
    final_task_count INTEGER,
    commit_receipt_id UUID,
    receipts_json JSONB NOT NULL,
    PRIMARY KEY (load_id, source_id)
);

CREATE TABLE IF NOT EXISTS atlas_v2_release_receipts (
    receipt_id UUID PRIMARY KEY,
    load_id TEXT NOT NULL,
    stage TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('valid', 'revoked')),
    stage_commit_sha TEXT NOT NULL,
    input_pin JSONB NOT NULL,
    output_ref JSONB NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    revoked_by_stage TEXT,
    revoked_at TIMESTAMPTZ,
    revoked_reason TEXT
);

CREATE UNIQUE INDEX IF NOT EXISTS atlas_v2_release_receipts_valid_uidx
    ON atlas_v2_release_receipts (load_id, stage)
    WHERE status = 'valid';

CREATE TABLE IF NOT EXISTS atlas_v2_current (
    singleton_id INTEGER PRIMARY KEY CHECK (singleton_id = 1),
    load_id TEXT NOT NULL,
    previous_load_id TEXT,
    flipped_by_run_id UUID NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS atlas_v2_duplicate_groups (
    group_id TEXT NOT NULL,
    source_id TEXT NOT NULL,
    parent_source_id TEXT,
    overlap_fraction DOUBLE PRECISION NOT NULL,
    relation TEXT NOT NULL,
    computed_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (group_id, source_id)
);

CREATE INDEX IF NOT EXISTS atlas_v2_duplicate_groups_source_idx
    ON atlas_v2_duplicate_groups (source_id);
