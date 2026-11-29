CREATE TABLE atlas_ledger.execution (
    id UUID PRIMARY KEY,
    workflow TEXT NOT NULL CHECK (workflow IN ('ingest','repair','drift','build','qc','difficulty','legacy_import')),
    source_id UUID REFERENCES atlas_ledger.source,
    intended_use TEXT CHECK (intended_use IN ('train','eval')),
    policy_id UUID NOT NULL REFERENCES atlas_ledger.definition,
    requested_by TEXT NOT NULL CHECK (requested_by <> ''),
    request_sha256 atlas_ledger.sha256 NOT NULL,
    retry_budget INTEGER NOT NULL CHECK (retry_budget >= 0),
    cost_budget_microunits BIGINT NOT NULL CHECK (cost_budget_microunits >= 0),
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    CHECK (workflow NOT IN ('ingest','repair') OR (source_id IS NOT NULL AND intended_use IS NOT NULL))
);

CREATE TABLE atlas_ledger.work_item (
    id UUID PRIMARY KEY,
    execution_id UUID NOT NULL REFERENCES atlas_ledger.execution,
    source_id UUID REFERENCES atlas_ledger.source,
    source_version_id UUID REFERENCES atlas_ledger.source_version,
    kind TEXT NOT NULL CHECK (kind IN ('intake','repair','review','difficulty','remediation','build','drift')),
    priority INTEGER NOT NULL,
    idempotency_key TEXT NOT NULL UNIQUE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE atlas_ledger.run (
    id UUID PRIMARY KEY,
    execution_id UUID NOT NULL REFERENCES atlas_ledger.execution,
    work_item_id UUID NOT NULL REFERENCES atlas_ledger.work_item,
    stage_key TEXT NOT NULL CHECK (stage_key <> ''),
    attempt INTEGER NOT NULL CHECK (attempt > 0),
    code_revision TEXT NOT NULL CHECK (code_revision ~ '^[0-9a-f]{40,64}$'),
    code_tree_sha256 atlas_ledger.sha256 NOT NULL,
    code_clean BOOLEAN NOT NULL,
    reuse_key atlas_ledger.sha256 NOT NULL,
    output_contract_id UUID NOT NULL REFERENCES atlas_ledger.definition,
    retry_of_run_id UUID REFERENCES atlas_ledger.run,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE (execution_id, stage_key, attempt),
    UNIQUE (id, execution_id, stage_key),
    UNIQUE (id, work_item_id)
);

CREATE TABLE atlas_ledger.run_binding (
    id UUID PRIMARY KEY,
    run_id UUID NOT NULL REFERENCES atlas_ledger.run,
    role TEXT NOT NULL CHECK (role <> ''),
    source_version_id UUID REFERENCES atlas_ledger.source_version,
    population_id UUID,
    artifact_id UUID,
    definition_id UUID REFERENCES atlas_ledger.definition,
    digest atlas_ledger.sha256 NOT NULL,
    CHECK (num_nonnulls(source_version_id,population_id,artifact_id,definition_id) = 1)
);

CREATE TABLE atlas_ledger.command_receipt (
    request_id UUID PRIMARY KEY,
    command TEXT NOT NULL CHECK (command IN (
        'start_work','register_output','finish_stage','record_measurement',
        'transition_source','seal_release','publish_release','record_decision'
    )),
    request_sha256 atlas_ledger.sha256 NOT NULL,
    actor TEXT NOT NULL CHECK (actor <> ''),
    policy_id UUID NOT NULL REFERENCES atlas_ledger.definition,
    recorded_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

-- Intent is durable before submission; its UUID is also the scheduler correlation identity.
CREATE TABLE atlas_ledger.dispatch_intent (
    id UUID PRIMARY KEY,
    execution_id UUID NOT NULL REFERENCES atlas_ledger.execution,
    run_id UUID NOT NULL REFERENCES atlas_ledger.run,
    command_request_id UUID NOT NULL REFERENCES atlas_ledger.command_receipt,
    target_cluster TEXT NOT NULL,
    entrypoint_definition_id UUID NOT NULL REFERENCES atlas_ledger.definition,
    request_sha256 atlas_ledger.sha256 NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE (run_id)
);

CREATE TABLE atlas_ledger.dispatch_observation (
    id UUID PRIMARY KEY,
    intent_id UUID NOT NULL REFERENCES atlas_ledger.dispatch_intent,
    outcome TEXT NOT NULL CHECK (outcome IN ('accepted','reconciled','ambiguous','rejected','terminal')),
    scheduler_job TEXT,
    observed_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    reason TEXT NOT NULL,
    CHECK (outcome NOT IN ('accepted','reconciled','terminal') OR scheduler_job IS NOT NULL)
);

CREATE TABLE atlas_ledger.run_usage (
    id UUID PRIMARY KEY,
    run_id UUID NOT NULL REFERENCES atlas_ledger.run,
    external_event_id TEXT NOT NULL,
    chip_milliseconds BIGINT NOT NULL CHECK (chip_milliseconds >= 0),
    input_tokens BIGINT NOT NULL CHECK (input_tokens >= 0),
    output_tokens BIGINT NOT NULL CHECK (output_tokens >= 0),
    cost_microunits BIGINT NOT NULL CHECK (cost_microunits >= 0),
    observed_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE (run_id, external_event_id)
);
