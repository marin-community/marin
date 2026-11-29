CREATE TABLE atlas_ledger.artifact (
    id UUID PRIMARY KEY,
    kind TEXT NOT NULL CHECK (kind <> ''),
    uri TEXT NOT NULL,
    object_version TEXT NOT NULL,
    region TEXT NOT NULL CHECK (region <> ''),
    sha256 atlas_ledger.sha256 NOT NULL,
    bytes BIGINT NOT NULL CHECK (bytes >= 0),
    rows BIGINT CHECK (rows >= 0),
    produced_by_run_id UUID REFERENCES atlas_ledger.run,
    imported_by_run_id UUID REFERENCES atlas_ledger.run,
    group_artifact_id UUID REFERENCES atlas_ledger.artifact DEFERRABLE INITIALLY DEFERRED,
    output_contract_id UUID NOT NULL REFERENCES atlas_ledger.definition,
    retention_until TIMESTAMPTZ,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE (uri, object_version),
    CHECK (num_nonnulls(produced_by_run_id, imported_by_run_id) = 1),
    CHECK (group_artifact_id IS NULL OR group_artifact_id <> id)
);

-- A candidate is durable for reconciliation but cannot be consumed until stage completion.
CREATE TABLE atlas_ledger.output_registration (
    id UUID PRIMARY KEY,
    artifact_id UUID NOT NULL REFERENCES atlas_ledger.artifact,
    run_id UUID NOT NULL REFERENCES atlas_ledger.run,
    role TEXT NOT NULL CHECK (role <> ''),
    verification_event_id UUID NOT NULL,
    work_item_id UUID NOT NULL REFERENCES atlas_ledger.work_item,
    fencing_token BIGINT NOT NULL CHECK (fencing_token > 0),
    owner TEXT NOT NULL CHECK (btrim(owner) <> ''),
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE (id, run_id),
    UNIQUE (artifact_id, run_id, role),
    FOREIGN KEY (run_id, work_item_id) REFERENCES atlas_ledger.run (id, work_item_id)
);

CREATE TABLE atlas_ledger.stage_completion (
    id UUID PRIMARY KEY,
    execution_id UUID NOT NULL REFERENCES atlas_ledger.execution,
    stage_key TEXT NOT NULL,
    run_id UUID NOT NULL UNIQUE REFERENCES atlas_ledger.run,
    generation BIGINT NOT NULL CHECK (generation > 0),
    supersedes_id UUID UNIQUE REFERENCES atlas_ledger.stage_completion,
    command_request_id UUID NOT NULL REFERENCES atlas_ledger.command_receipt,
    reuse_key atlas_ledger.sha256 NOT NULL,
    work_item_id UUID NOT NULL REFERENCES atlas_ledger.work_item,
    fencing_token BIGINT NOT NULL CHECK (fencing_token > 0),
    owner TEXT NOT NULL CHECK (btrim(owner) <> ''),
    completed_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE (execution_id, stage_key, generation),
    UNIQUE (id, run_id),
    FOREIGN KEY (run_id, execution_id, stage_key) REFERENCES atlas_ledger.run (id, execution_id, stage_key),
    FOREIGN KEY (run_id, work_item_id) REFERENCES atlas_ledger.run (id, work_item_id),
    CHECK ((generation = 1) = (supersedes_id IS NULL))
);

CREATE UNIQUE INDEX stage_completion_initial ON atlas_ledger.stage_completion (execution_id,stage_key)
    WHERE supersedes_id IS NULL;

CREATE TABLE atlas_ledger.stage_output (
    completion_id UUID NOT NULL REFERENCES atlas_ledger.stage_completion,
    registration_id UUID NOT NULL UNIQUE REFERENCES atlas_ledger.output_registration,
    role TEXT NOT NULL CHECK (role <> ''),
    run_id UUID NOT NULL,
    PRIMARY KEY (completion_id, role, registration_id),
    FOREIGN KEY (completion_id, run_id) REFERENCES atlas_ledger.stage_completion (id, run_id),
    FOREIGN KEY (registration_id, run_id) REFERENCES atlas_ledger.output_registration (id, run_id)
);

CREATE TABLE atlas_ledger.population (
    id UUID PRIMARY KEY,
    source_version_id UUID NOT NULL REFERENCES atlas_ledger.source_version,
    role TEXT NOT NULL CHECK (role IN (
        'raw','converted','normalized','unique','retained','admitted',
        'sample_panel','full_review','difficulty_cohort'
    )),
    task_count BIGINT NOT NULL CHECK (task_count >= 0),
    membership_digest atlas_ledger.sha256 NOT NULL,
    membership_artifact_id UUID NOT NULL REFERENCES atlas_ledger.artifact,
    parent_population_id UUID REFERENCES atlas_ledger.population,
    selection_definition_id UUID REFERENCES atlas_ledger.definition,
    produced_by_run_id UUID NOT NULL REFERENCES atlas_ledger.run,
    UNIQUE (id, source_version_id)
);

-- The pinned protocol defines canonical behavioral content, excluding provenance.
-- Task IDs are content digests; producer/execution IDs belong only to occurrences.
CREATE TABLE atlas_ledger.task_identity (
    task_id atlas_ledger.sha256 NOT NULL,
    identity_definition_id UUID NOT NULL REFERENCES atlas_ledger.definition,
    PRIMARY KEY (task_id,identity_definition_id)
);

CREATE TABLE atlas_ledger.task_index (
    population_id UUID NOT NULL REFERENCES atlas_ledger.population,
    task_id atlas_ledger.sha256 NOT NULL,
    identity_definition_id UUID NOT NULL REFERENCES atlas_ledger.definition,
    task_version atlas_ledger.sha256 NOT NULL,
    payload_artifact_id UUID NOT NULL REFERENCES atlas_ledger.artifact,
    payload_row BIGINT NOT NULL CHECK (payload_row >= 0),
    task_type TEXT,
    grader_definition_id UUID REFERENCES atlas_ledger.definition,
    PRIMARY KEY (population_id, task_id),
    UNIQUE (population_id, task_id, task_version),
    FOREIGN KEY (task_id,identity_definition_id) REFERENCES atlas_ledger.task_identity
);

CREATE TABLE atlas_ledger.task_occurrence (
    population_id UUID NOT NULL REFERENCES atlas_ledger.population,
    ordinal BIGINT NOT NULL CHECK (ordinal>=0),
    task_id atlas_ledger.sha256 NOT NULL,
    upstream_task_id TEXT NOT NULL,
    source_row TEXT,
    task_version atlas_ledger.sha256 NOT NULL,
    payload_artifact_id UUID NOT NULL REFERENCES atlas_ledger.artifact,
    payload_row BIGINT NOT NULL CHECK (payload_row>=0),
    PRIMARY KEY (population_id,ordinal),
    UNIQUE (population_id,ordinal,task_id),
    FOREIGN KEY (population_id,task_id) REFERENCES atlas_ledger.task_index
);

CREATE TABLE atlas_ledger.task_facet (
    population_id UUID NOT NULL,
    task_id TEXT NOT NULL,
    facet TEXT NOT NULL,
    value TEXT NOT NULL,
    PRIMARY KEY (population_id, task_id, facet, value),
    FOREIGN KEY (population_id, task_id) REFERENCES atlas_ledger.task_index
);

CREATE INDEX task_facet_lookup ON atlas_ledger.task_facet (facet, value, population_id, task_id);
CREATE INDEX run_binding_artifact ON atlas_ledger.run_binding (artifact_id) WHERE artifact_id IS NOT NULL;
CREATE INDEX population_source ON atlas_ledger.population (source_version_id, role);
