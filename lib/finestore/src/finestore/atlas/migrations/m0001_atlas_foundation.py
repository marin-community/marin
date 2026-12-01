# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The immutable Atlas foundation schema, frozen before any work authority.

Frozen snapshot: immutable once applied; later changes are new numbered
migrations recorded in `atlas_ledger.schema_migrations`.
"""

from sqlalchemy import Connection

STATEMENTS = (
    """
-- Namespace and migration ledger are created under the installer lock.

CREATE DOMAIN atlas_ledger.sha256 AS TEXT
    CHECK (VALUE ~ '^[0-9a-f]{64}$');

CREATE TABLE atlas_ledger.definition (
    id UUID PRIMARY KEY,
    kind TEXT NOT NULL CHECK (kind IN (
        'converter','grader','environment_image','reviewer','solver','judge',
        'policy','taxonomy','config','backend_profile','output_contract','protocol','rubric','sampling'
    )),
    name TEXT NOT NULL CHECK (name <> ''),
    version TEXT NOT NULL CHECK (version <> ''),
    digest atlas_ledger.sha256 NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE (kind, name, version),
    UNIQUE (id, kind)
);

CREATE TABLE atlas_ledger.source (
    id UUID PRIMARY KEY,
    canonical_id TEXT NOT NULL UNIQUE CHECK (canonical_id <> ''),
    display_name TEXT NOT NULL,
    upstream_url TEXT NOT NULL,
    publisher TEXT,
    parent_source_id UUID REFERENCES atlas_ledger.source,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE atlas_ledger.source_alias (
    alias TEXT PRIMARY KEY CHECK (alias <> ''),
    source_id UUID NOT NULL REFERENCES atlas_ledger.source
);

CREATE TABLE atlas_ledger.source_tag (
    source_id UUID NOT NULL REFERENCES atlas_ledger.source,
    tag TEXT NOT NULL,
    PRIMARY KEY (source_id, tag)
);

CREATE TABLE atlas_ledger.source_version (
    id UUID PRIMARY KEY,
    source_id UUID NOT NULL REFERENCES atlas_ledger.source,
    intended_use TEXT NOT NULL CHECK (intended_use IN ('train','eval')),
    upstream_repository TEXT NOT NULL,
    full_revision TEXT NOT NULL CHECK (full_revision ~ '^[0-9a-f]{40,64}$'),
    identity_sha256 atlas_ledger.sha256 NOT NULL,
    files_manifest_sha256 atlas_ledger.sha256 NOT NULL,
    derived_from_version_id UUID REFERENCES atlas_ledger.source_version,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE (source_id, intended_use, identity_sha256),
    UNIQUE (id, source_id),
    UNIQUE (id, source_id, intended_use)
);

CREATE TABLE atlas_ledger.version_definition (
    source_version_id UUID NOT NULL REFERENCES atlas_ledger.source_version,
    role TEXT NOT NULL CHECK (role IN ('converter','grader','environment_image','output_contract')),
    definition_id UUID NOT NULL,
    PRIMARY KEY (source_version_id, role, definition_id),
    FOREIGN KEY (definition_id, role) REFERENCES atlas_ledger.definition (id, kind)
);

-- Catalog loads contain unpinned intake and excluded metadata. They are not data releases.
CREATE TABLE atlas_ledger.catalog_snapshot (
    id UUID PRIMARY KEY,
    legacy_load_id TEXT NOT NULL UNIQUE,
    snapshot_sha256 atlas_ledger.sha256 NOT NULL,
    imported_by_run_id UUID NOT NULL,
    imported_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE atlas_ledger.catalog_entry (
    snapshot_id UUID NOT NULL REFERENCES atlas_ledger.catalog_snapshot,
    source_id UUID NOT NULL REFERENCES atlas_ledger.source,
    status TEXT NOT NULL CHECK (status IN ('Available','Pending','Excluded','Deprecated')),
    pending_stage TEXT,
    owner TEXT,
    source_version_id UUID REFERENCES atlas_ledger.source_version,
    original_row_uri TEXT NOT NULL,
    original_row_sha256 atlas_ledger.sha256 NOT NULL,
    PRIMARY KEY (snapshot_id, source_id),
    CHECK ((status = 'Pending' AND pending_stage IS NOT NULL) OR
           (status <> 'Pending' AND pending_stage IS NULL))
);

""",
    """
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

""",
    """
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

""",
    """
CREATE TABLE atlas_ledger.output_contract_definition (
    definition_id UUID PRIMARY KEY,
    kind TEXT NOT NULL DEFAULT 'output_contract' CHECK (kind = 'output_contract'),
    schema_name TEXT NOT NULL,
    schema_version INTEGER NOT NULL CHECK (schema_version > 0),
    format TEXT NOT NULL,
    FOREIGN KEY (definition_id, kind) REFERENCES atlas_ledger.definition (id, kind)
);

CREATE TABLE atlas_ledger.converter_definition (
    definition_id UUID PRIMARY KEY,
    kind TEXT NOT NULL DEFAULT 'converter' CHECK (kind = 'converter'),
    entrypoint TEXT NOT NULL,
    code_revision TEXT NOT NULL,
    output_contract_id UUID NOT NULL REFERENCES atlas_ledger.output_contract_definition,
    FOREIGN KEY (definition_id, kind) REFERENCES atlas_ledger.definition (id, kind)
);

CREATE TABLE atlas_ledger.environment_image_definition (
    definition_id UUID PRIMARY KEY,
    kind TEXT NOT NULL DEFAULT 'environment_image' CHECK (kind = 'environment_image'),
    image_digest TEXT NOT NULL,
    lockfile_text TEXT NOT NULL,
    lockfile_sha256 atlas_ledger.sha256 NOT NULL,
    build_context_artifact_id UUID REFERENCES atlas_ledger.artifact,
    FOREIGN KEY (definition_id, kind) REFERENCES atlas_ledger.definition (id, kind)
);

CREATE TABLE atlas_ledger.grader_definition (
    definition_id UUID PRIMARY KEY,
    kind TEXT NOT NULL DEFAULT 'grader' CHECK (kind = 'grader'),
    entrypoint TEXT NOT NULL,
    code_revision TEXT NOT NULL,
    minimum_reward DOUBLE PRECISION NOT NULL,
    maximum_reward DOUBLE PRECISION NOT NULL CHECK (maximum_reward>=minimum_reward),
    success_threshold DOUBLE PRECISION NOT NULL,
    timeout_seconds DOUBLE PRECISION NOT NULL CHECK (timeout_seconds > 0),
    environment_definition_id UUID REFERENCES atlas_ledger.environment_image_definition,
    FOREIGN KEY (definition_id, kind) REFERENCES atlas_ledger.definition (id, kind)
);

CREATE TABLE atlas_ledger.rubric_definition (
    definition_id UUID PRIMARY KEY,
    kind TEXT NOT NULL DEFAULT 'rubric' CHECK (kind = 'rubric'),
    rubric_text TEXT NOT NULL,
    parser_contract_id UUID NOT NULL REFERENCES atlas_ledger.output_contract_definition,
    FOREIGN KEY (definition_id, kind) REFERENCES atlas_ledger.definition (id, kind)
);

CREATE TABLE atlas_ledger.backend_profile_definition (
    definition_id UUID PRIMARY KEY,
    kind TEXT NOT NULL DEFAULT 'backend_profile' CHECK (kind = 'backend_profile'),
    backend TEXT NOT NULL,
    region TEXT NOT NULL,
    cpu_millicores INTEGER NOT NULL CHECK (cpu_millicores > 0),
    memory_bytes BIGINT NOT NULL CHECK (memory_bytes > 0),
    disk_bytes BIGINT NOT NULL CHECK (disk_bytes >= 0),
    gpu_count INTEGER NOT NULL CHECK (gpu_count >= 0),
    network_mode TEXT NOT NULL CHECK (network_mode IN ('disabled','restricted','enabled')),
    container_profile TEXT NOT NULL,
    FOREIGN KEY (definition_id, kind) REFERENCES atlas_ledger.definition (id, kind)
);

CREATE TABLE atlas_ledger.reviewer_definition (
    definition_id UUID PRIMARY KEY,
    kind TEXT NOT NULL DEFAULT 'reviewer' CHECK (kind = 'reviewer'),
    model_identity TEXT NOT NULL,
    model_revision TEXT NOT NULL,
    tokenizer_revision TEXT NOT NULL,
    chat_template_sha256 atlas_ledger.sha256 NOT NULL,
    prompt_text TEXT NOT NULL,
    rubric_definition_id UUID NOT NULL REFERENCES atlas_ledger.rubric_definition,
    serving_profile_id UUID NOT NULL REFERENCES atlas_ledger.backend_profile_definition,
    FOREIGN KEY (definition_id, kind) REFERENCES atlas_ledger.definition (id, kind)
);

CREATE TABLE atlas_ledger.solver_definition (
    definition_id UUID PRIMARY KEY,
    kind TEXT NOT NULL DEFAULT 'solver' CHECK (kind = 'solver'),
    model_identity TEXT NOT NULL,
    model_revision TEXT NOT NULL,
    tokenizer_revision TEXT NOT NULL,
    chat_template_sha256 atlas_ledger.sha256 NOT NULL,
    serving_profile_id UUID NOT NULL REFERENCES atlas_ledger.backend_profile_definition,
    FOREIGN KEY (definition_id, kind) REFERENCES atlas_ledger.definition (id, kind)
);

CREATE TABLE atlas_ledger.judge_definition (
    definition_id UUID PRIMARY KEY,
    kind TEXT NOT NULL DEFAULT 'judge' CHECK (kind = 'judge'),
    model_identity TEXT NOT NULL,
    model_revision TEXT NOT NULL,
    rubric_definition_id UUID NOT NULL REFERENCES atlas_ledger.rubric_definition,
    serving_profile_id UUID NOT NULL REFERENCES atlas_ledger.backend_profile_definition,
    FOREIGN KEY (definition_id, kind) REFERENCES atlas_ledger.definition (id, kind)
);

CREATE TABLE atlas_ledger.policy_definition (
    definition_id UUID PRIMARY KEY,
    kind TEXT NOT NULL DEFAULT 'policy' CHECK (kind = 'policy'),
    policy_description TEXT NOT NULL,
    evaluator_entrypoint TEXT NOT NULL,
    evaluator_revision TEXT NOT NULL,
    FOREIGN KEY (definition_id, kind) REFERENCES atlas_ledger.definition (id, kind)
);

CREATE TABLE atlas_ledger.taxonomy_definition (
    definition_id UUID PRIMARY KEY,
    kind TEXT NOT NULL DEFAULT 'taxonomy' CHECK (kind = 'taxonomy'),
    taxonomy_description TEXT NOT NULL,
    FOREIGN KEY (definition_id, kind) REFERENCES atlas_ledger.definition (id, kind)
);

CREATE TABLE atlas_ledger.config_definition (
    definition_id UUID PRIMARY KEY,
    kind TEXT NOT NULL DEFAULT 'config' CHECK (kind = 'config'),
    source_id UUID REFERENCES atlas_ledger.source,
    intended_use TEXT CHECK (intended_use IN ('train','eval')),
    workflow TEXT NOT NULL CHECK (workflow IN ('ingest','repair','drift','build','qc','difficulty')),
    cluster TEXT NOT NULL,
    region TEXT NOT NULL,
    FOREIGN KEY (definition_id, kind) REFERENCES atlas_ledger.definition (id, kind)
);

CREATE TABLE atlas_ledger.protocol_definition (
    definition_id UUID PRIMARY KEY,
    kind TEXT NOT NULL DEFAULT 'protocol' CHECK (kind = 'protocol'),
    protocol_description TEXT NOT NULL,
    required_count BIGINT NOT NULL CHECK (required_count>=0),
    freshness_seconds DOUBLE PRECISION CHECK (freshness_seconds>0),
    evaluator_entrypoint TEXT NOT NULL,
    evaluator_revision TEXT NOT NULL,
    FOREIGN KEY (definition_id, kind) REFERENCES atlas_ledger.definition (id, kind)
);

CREATE TABLE atlas_ledger.sampling_definition (
    definition_id UUID PRIMARY KEY,
    kind TEXT NOT NULL DEFAULT 'sampling' CHECK (kind = 'sampling'),
    method TEXT NOT NULL,
    seed BIGINT NOT NULL,
    requested_count BIGINT NOT NULL CHECK (requested_count >= 0),
    FOREIGN KEY (definition_id, kind) REFERENCES atlas_ledger.definition (id, kind)
);

CREATE TABLE atlas_ledger.policy_requirement (
    definition_id UUID NOT NULL REFERENCES atlas_ledger.policy_definition,
    requirement TEXT NOT NULL,
    applicable_use TEXT NOT NULL CHECK (applicable_use IN ('train','eval','all')),
    required BOOLEAN NOT NULL,
    threshold DOUBLE PRECISION,
    explanation TEXT NOT NULL,
    PRIMARY KEY (definition_id,requirement,applicable_use)
);
CREATE TABLE atlas_ledger.taxonomy_node (
    definition_id UUID NOT NULL REFERENCES atlas_ledger.taxonomy_definition,
    node TEXT NOT NULL,
    parent TEXT,
    description TEXT NOT NULL,
    PRIMARY KEY (definition_id,node),
    FOREIGN KEY (definition_id,parent) REFERENCES atlas_ledger.taxonomy_node
);

""",
    """
CREATE TABLE atlas_ledger.measurement (
    id UUID PRIMARY KEY,
    kind TEXT NOT NULL CHECK (kind IN (
        'census','dedup','overlap','oracle_control','contamination',
        'qc','difficulty','curriculum','backend_qualification','drift_check'
    )),
    protocol_definition_id UUID NOT NULL REFERENCES atlas_ledger.protocol_definition,
    run_id UUID NOT NULL REFERENCES atlas_ledger.run,
    outcome TEXT NOT NULL CHECK (outcome IN ('measured','unavailable','failed','infra')),
    reason_code TEXT CHECK (reason_code IS NULL OR btrim(reason_code) <> ''),
    subject_population_id UUID REFERENCES atlas_ledger.population,
    subject_version_id UUID REFERENCES atlas_ledger.source_version,
    verified BOOLEAN NOT NULL,
    verification_event_id UUID,
    supersedes_id UUID UNIQUE REFERENCES atlas_ledger.measurement,
    recorded_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE (id, kind),
    CHECK (num_nonnulls(subject_population_id, subject_version_id) = 1),
    CHECK (verified = (verification_event_id IS NOT NULL)),
    CHECK (NOT verified OR outcome = 'measured'),
    CHECK (outcome = 'measured' OR reason_code IS NOT NULL),
    CHECK (supersedes_id IS NULL OR supersedes_id <> id)
);

CREATE TABLE atlas_ledger.measurement_evidence (
    measurement_id UUID NOT NULL REFERENCES atlas_ledger.measurement,
    role TEXT NOT NULL,
    evidence_id UUID NOT NULL,
    PRIMARY KEY (measurement_id, role, evidence_id)
);

CREATE TABLE atlas_ledger.census_measurement (
    measurement_id UUID PRIMARY KEY,
    kind TEXT NOT NULL DEFAULT 'census' CHECK (kind = 'census'),
    population_id UUID NOT NULL REFERENCES atlas_ledger.population,
    assessed_count BIGINT CHECK (assessed_count >= 0),
    FOREIGN KEY (measurement_id, kind) REFERENCES atlas_ledger.measurement (id, kind)
);

CREATE TABLE atlas_ledger.dedup_measurement (
    measurement_id UUID PRIMARY KEY,
    kind TEXT NOT NULL DEFAULT 'dedup' CHECK (kind = 'dedup'),
    input_population_id UUID NOT NULL REFERENCES atlas_ledger.population,
    retained_population_id UUID REFERENCES atlas_ledger.population,
    FOREIGN KEY (measurement_id, kind) REFERENCES atlas_ledger.measurement (id, kind)
);

CREATE TABLE atlas_ledger.overlap_measurement (
    measurement_id UUID PRIMARY KEY,
    kind TEXT NOT NULL DEFAULT 'overlap' CHECK (kind = 'overlap'),
    left_population_id UUID NOT NULL REFERENCES atlas_ledger.population,
    right_population_id UUID NOT NULL REFERENCES atlas_ledger.population,
    sample_count BIGINT CHECK (sample_count >= 0),
    match_count BIGINT CHECK (match_count BETWEEN 0 AND sample_count),
    FOREIGN KEY (measurement_id, kind) REFERENCES atlas_ledger.measurement (id, kind),
    CHECK (left_population_id <> right_population_id)
);

CREATE TABLE atlas_ledger.oracle_control_measurement (
    measurement_id UUID PRIMARY KEY,
    kind TEXT NOT NULL DEFAULT 'oracle_control' CHECK (kind = 'oracle_control'),
    population_id UUID NOT NULL REFERENCES atlas_ledger.population,
    grader_definition_id UUID NOT NULL REFERENCES atlas_ledger.grader_definition,
    FOREIGN KEY (measurement_id, kind) REFERENCES atlas_ledger.measurement (id, kind)
);

CREATE TABLE atlas_ledger.contamination_measurement (
    measurement_id UUID PRIMARY KEY,
    kind TEXT NOT NULL DEFAULT 'contamination' CHECK (kind = 'contamination'),
    input_population_id UUID NOT NULL REFERENCES atlas_ledger.population,
    retained_population_id UUID REFERENCES atlas_ledger.population,
    evaluation_corpus_artifact_id UUID NOT NULL REFERENCES atlas_ledger.artifact,
    FOREIGN KEY (measurement_id, kind) REFERENCES atlas_ledger.measurement (id, kind)
);

CREATE TABLE atlas_ledger.qc_measurement (
    measurement_id UUID PRIMARY KEY,
    kind TEXT NOT NULL DEFAULT 'qc' CHECK (kind = 'qc'),
    population_id UUID NOT NULL REFERENCES atlas_ledger.population,
    reviewer_definition_id UUID NOT NULL REFERENCES atlas_ledger.reviewer_definition,
    rubric_definition_id UUID NOT NULL REFERENCES atlas_ledger.rubric_definition,
    qualification_measurement_id UUID REFERENCES atlas_ledger.qc_measurement DEFERRABLE INITIALLY DEFERRED,
    scope TEXT NOT NULL CHECK (scope IN ('canary','QUICK','SAMPLE','FULL')),
    attempted_count BIGINT CHECK (attempted_count >= 0),
    returned_count BIGINT CHECK (returned_count BETWEEN 0 AND attempted_count),
    conclusive_count BIGINT CHECK (conclusive_count BETWEEN 0 AND returned_count),
    quality_result TEXT CHECK (quality_result IN ('good','some_issues','bad','unknown')),
    FOREIGN KEY (measurement_id, kind) REFERENCES atlas_ledger.measurement (id, kind),
    CHECK ((scope = 'canary' AND qualification_measurement_id IS NULL) OR
           (scope <> 'canary' AND qualification_measurement_id IS NOT NULL))
);

CREATE TABLE atlas_ledger.difficulty_measurement (
    measurement_id UUID PRIMARY KEY,
    kind TEXT NOT NULL DEFAULT 'difficulty' CHECK (kind = 'difficulty'),
    population_id UUID NOT NULL REFERENCES atlas_ledger.population,
    solver_definition_id UUID NOT NULL REFERENCES atlas_ledger.solver_definition,
    judge_definition_id UUID REFERENCES atlas_ledger.judge_definition,
    grader_definition_id UUID NOT NULL REFERENCES atlas_ledger.grader_definition,
    attempted_count BIGINT CHECK (attempted_count >= 0),
    scored_count BIGINT CHECK (scored_count BETWEEN 0 AND attempted_count),
    solved_count BIGINT CHECK (solved_count BETWEEN 0 AND scored_count),
    trials_artifact_id UUID REFERENCES atlas_ledger.artifact,
    FOREIGN KEY (measurement_id, kind) REFERENCES atlas_ledger.measurement (id, kind)
);

CREATE TABLE atlas_ledger.curriculum_measurement (
    measurement_id UUID PRIMARY KEY,
    kind TEXT NOT NULL DEFAULT 'curriculum' CHECK (kind = 'curriculum'),
    population_id UUID NOT NULL REFERENCES atlas_ledger.population,
    taxonomy_definition_id UUID NOT NULL REFERENCES atlas_ledger.taxonomy_definition,
    embedding_definition_id UUID NOT NULL REFERENCES atlas_ledger.definition,
    FOREIGN KEY (measurement_id, kind) REFERENCES atlas_ledger.measurement (id, kind)
);

CREATE TABLE atlas_ledger.backend_qualification_measurement (
    measurement_id UUID PRIMARY KEY,
    kind TEXT NOT NULL DEFAULT 'backend_qualification' CHECK (kind = 'backend_qualification'),
    population_id UUID NOT NULL REFERENCES atlas_ledger.population,
    backend_definition_id UUID NOT NULL REFERENCES atlas_ledger.backend_profile_definition,
    role TEXT NOT NULL CHECK (role IN ('agent','oracle','verifier')),
    support TEXT NOT NULL CHECK (support IN ('supported','unsupported','unassessed','inapplicable')),
    FOREIGN KEY (measurement_id, kind) REFERENCES atlas_ledger.measurement (id, kind)
);

CREATE TABLE atlas_ledger.drift_check_measurement (
    measurement_id UUID PRIMARY KEY,
    kind TEXT NOT NULL DEFAULT 'drift_check' CHECK (kind = 'drift_check'),
    source_version_id UUID NOT NULL REFERENCES atlas_ledger.source_version,
    baseline_measurement_id UUID NOT NULL REFERENCES atlas_ledger.measurement,
    observed_definition_id UUID NOT NULL REFERENCES atlas_ledger.definition,
    changed BOOLEAN,
    FOREIGN KEY (measurement_id, kind) REFERENCES atlas_ledger.measurement (id, kind)
);

""",
    """
CREATE TABLE atlas_ledger.decision (
    id UUID PRIMARY KEY,
    kind TEXT NOT NULL CHECK (kind IN (
        'transition','admission','exclusion_claim','claim_clearance','license','privacy',
        'waiver','inclusion_obligation','frozen_version_authorization','repair_outcome','correction'
    )),
    source_id UUID NOT NULL REFERENCES atlas_ledger.source,
    source_version_id UUID REFERENCES atlas_ledger.source_version,
    authority TEXT NOT NULL CHECK (authority <> ''),
    policy_id UUID NOT NULL REFERENCES atlas_ledger.policy_definition,
    reason_code TEXT NOT NULL CHECK (btrim(reason_code) <> ''),
    reason_text TEXT NOT NULL CHECK (btrim(reason_text)<>''),
    supersedes_id UUID UNIQUE REFERENCES atlas_ledger.decision,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE (id, kind),
    UNIQUE (id, source_version_id),
    UNIQUE (id, source_id),
    FOREIGN KEY (source_version_id, source_id) REFERENCES atlas_ledger.source_version (id, source_id),
    CHECK (supersedes_id IS NULL OR supersedes_id <> id)
);

CREATE TABLE atlas_ledger.decision_citation (
    decision_id UUID NOT NULL REFERENCES atlas_ledger.decision,
    measurement_id UUID NOT NULL REFERENCES atlas_ledger.measurement,
    role TEXT NOT NULL,
    PRIMARY KEY (decision_id, measurement_id, role)
);

CREATE TABLE atlas_ledger.decision_evidence (
    decision_id UUID NOT NULL REFERENCES atlas_ledger.decision,
    evidence_id UUID NOT NULL,
    role TEXT NOT NULL,
    PRIMARY KEY (decision_id, evidence_id, role)
);

CREATE TABLE atlas_ledger.transition_decision (
    decision_id UUID PRIMARY KEY,
    kind TEXT NOT NULL DEFAULT 'transition' CHECK (kind = 'transition'),
    source_id UUID NOT NULL REFERENCES atlas_ledger.source,
    source_version_id UUID REFERENCES atlas_ledger.source_version,
    from_state TEXT NOT NULL CHECK (from_state IN ('Unknown','Pending','Admitted','Excluded')),
    to_state TEXT NOT NULL CHECK (to_state IN ('Pending','Admitted','Excluded')),
    expected_revision BIGINT NOT NULL CHECK (expected_revision >= 0),
    admitted_population_id UUID,
    FOREIGN KEY (decision_id, kind) REFERENCES atlas_ledger.decision (id, kind),
    FOREIGN KEY (admitted_population_id, source_version_id) REFERENCES atlas_ledger.population (id, source_version_id),
    CHECK ((to_state = 'Admitted') = (admitted_population_id IS NOT NULL)),
    FOREIGN KEY (decision_id, source_version_id) REFERENCES atlas_ledger.decision (id, source_version_id),
    UNIQUE (decision_id, admitted_population_id),
    FOREIGN KEY (decision_id,source_id) REFERENCES atlas_ledger.decision (id,source_id),
    CHECK (to_state<>'Admitted' OR source_version_id IS NOT NULL),
    UNIQUE NULLS NOT DISTINCT (source_id,source_version_id,expected_revision)
);

CREATE TABLE atlas_ledger.admission_decision (
    decision_id UUID PRIMARY KEY,
    kind TEXT NOT NULL DEFAULT 'admission' CHECK (kind = 'admission'),
    population_id UUID NOT NULL REFERENCES atlas_ledger.population,
    transition_decision_id UUID NOT NULL,
    FOREIGN KEY (transition_decision_id, population_id)
        REFERENCES atlas_ledger.transition_decision (decision_id, admitted_population_id),
    UNIQUE (decision_id, population_id),
    FOREIGN KEY (decision_id, kind) REFERENCES atlas_ledger.decision (id, kind)
);

CREATE TABLE atlas_ledger.exclusion_claim_decision (
    decision_id UUID PRIMARY KEY,
    kind TEXT NOT NULL DEFAULT 'exclusion_claim' CHECK (kind = 'exclusion_claim'),
    exclusion_reason TEXT NOT NULL,
    repairable BOOLEAN NOT NULL,
    FOREIGN KEY (decision_id, kind) REFERENCES atlas_ledger.decision (id, kind)
);

-- A replacement inherits claims. Clearing it does not claim the old broken bytes were fixed.
CREATE TABLE atlas_ledger.claim_application (
    claim_id UUID NOT NULL REFERENCES atlas_ledger.exclusion_claim_decision,
    source_version_id UUID NOT NULL REFERENCES atlas_ledger.source_version,
    inherited_from_version_id UUID REFERENCES atlas_ledger.source_version,
    PRIMARY KEY (claim_id, source_version_id)
);

CREATE TABLE atlas_ledger.claim_clearance_decision (
    decision_id UUID PRIMARY KEY,
    kind TEXT NOT NULL DEFAULT 'claim_clearance' CHECK (kind = 'claim_clearance'),
    claim_id UUID NOT NULL,
    source_version_id UUID NOT NULL,
    FOREIGN KEY (claim_id, source_version_id) REFERENCES atlas_ledger.claim_application,
    FOREIGN KEY (decision_id, kind) REFERENCES atlas_ledger.decision (id, kind),
    UNIQUE (claim_id, source_version_id)
);

CREATE TABLE atlas_ledger.license_decision (
    decision_id UUID PRIMARY KEY,
    kind TEXT NOT NULL DEFAULT 'license' CHECK (kind = 'license'),
    intended_use TEXT NOT NULL CHECK (intended_use IN ('train','eval')),
    permission TEXT NOT NULL CHECK (permission IN ('approved','banned','unresolved')),
    resolver_definition_id UUID NOT NULL REFERENCES atlas_ledger.policy_definition,
    FOREIGN KEY (decision_id, kind) REFERENCES atlas_ledger.decision (id, kind)
);

CREATE TABLE atlas_ledger.privacy_decision (
    decision_id UUID PRIMARY KEY,
    kind TEXT NOT NULL DEFAULT 'privacy' CHECK (kind = 'privacy'),
    restriction TEXT NOT NULL CHECK (restriction IN ('open','private_always')),
    evidence_destination TEXT NOT NULL CHECK (evidence_destination IN ('private_hf','incompatible','unresolved')),
    applies_to_history BOOLEAN NOT NULL,
    FOREIGN KEY (decision_id, kind) REFERENCES atlas_ledger.decision (id, kind)
);

CREATE TABLE atlas_ledger.waiver_decision (
    decision_id UUID PRIMARY KEY,
    kind TEXT NOT NULL DEFAULT 'waiver' CHECK (kind = 'waiver'),
    waived_requirement TEXT NOT NULL,
    intended_use TEXT CHECK (intended_use IN ('train','eval')),
    effective_at TIMESTAMPTZ NOT NULL,
    expires_at TIMESTAMPTZ,
    expires_on_release_id UUID,
    FOREIGN KEY (decision_id, kind) REFERENCES atlas_ledger.decision (id, kind),
    CHECK (num_nonnulls(expires_at, expires_on_release_id) = 1),
    CHECK (expires_at IS NULL OR expires_at > effective_at)
);

CREATE TABLE atlas_ledger.inclusion_obligation_decision (
    decision_id UUID PRIMARY KEY,
    kind TEXT NOT NULL DEFAULT 'inclusion_obligation' CHECK (kind = 'inclusion_obligation'),
    release_id UUID,
    release_policy_id UUID REFERENCES atlas_ledger.policy_definition,
    FOREIGN KEY (decision_id, kind) REFERENCES atlas_ledger.decision (id, kind),
    CHECK (num_nonnulls(release_id, release_policy_id) = 1)
);

CREATE TABLE atlas_ledger.frozen_version_authorization_decision (
    decision_id UUID PRIMARY KEY,
    kind TEXT NOT NULL DEFAULT 'frozen_version_authorization' CHECK (kind = 'frozen_version_authorization'),
    source_version_id UUID NOT NULL REFERENCES atlas_ledger.source_version,
    release_id UUID NOT NULL,
    expires_at TIMESTAMPTZ NOT NULL,
    FOREIGN KEY (decision_id, kind) REFERENCES atlas_ledger.decision (id, kind)
);

CREATE TABLE atlas_ledger.repair_outcome_decision (
    decision_id UUID PRIMARY KEY,
    kind TEXT NOT NULL DEFAULT 'repair_outcome' CHECK (kind = 'repair_outcome'),
    original_version_id UUID NOT NULL REFERENCES atlas_ledger.source_version,
    repaired_version_id UUID NOT NULL REFERENCES atlas_ledger.source_version,
    work_item_id UUID NOT NULL REFERENCES atlas_ledger.work_item,
    FOREIGN KEY (decision_id, kind) REFERENCES atlas_ledger.decision (id, kind)
);

CREATE TABLE atlas_ledger.correction_decision (
    decision_id UUID PRIMARY KEY,
    kind TEXT NOT NULL DEFAULT 'correction' CHECK (kind = 'correction'),
    corrected_decision_id UUID NOT NULL REFERENCES atlas_ledger.decision,
    FOREIGN KEY (decision_id, kind) REFERENCES atlas_ledger.decision (id, kind)
);

CREATE TABLE atlas_ledger.source_selection (
    id UUID PRIMARY KEY,
    source_id UUID NOT NULL REFERENCES atlas_ledger.source,
    intended_use TEXT NOT NULL CHECK (intended_use IN ('train','eval')),
    source_version_id UUID NOT NULL,
    decision_id UUID NOT NULL REFERENCES atlas_ledger.transition_decision,
    supersedes_id UUID UNIQUE REFERENCES atlas_ledger.source_selection,
    selected_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (source_version_id, source_id, intended_use)
        REFERENCES atlas_ledger.source_version (id, source_id, intended_use)
);

CREATE UNIQUE INDEX source_selection_initial ON atlas_ledger.source_selection (source_id, intended_use)
    WHERE supersedes_id IS NULL;

CREATE TABLE atlas_ledger.measurement_selection (
    id UUID PRIMARY KEY,
    population_id UUID REFERENCES atlas_ledger.population,
    source_version_id UUID REFERENCES atlas_ledger.source_version,
    measurement_id UUID NOT NULL REFERENCES atlas_ledger.measurement,
    protocol_definition_id UUID NOT NULL REFERENCES atlas_ledger.protocol_definition,
    policy_id UUID NOT NULL REFERENCES atlas_ledger.policy_definition,
    supersedes_id UUID UNIQUE REFERENCES atlas_ledger.measurement_selection,
    reason TEXT NOT NULL,
    selected_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    CHECK (num_nonnulls(population_id, source_version_id) = 1)
);

CREATE UNIQUE INDEX measurement_selection_initial
    ON atlas_ledger.measurement_selection (population_id, protocol_definition_id)
    WHERE supersedes_id IS NULL;

CREATE UNIQUE INDEX measurement_version_selection_initial
    ON atlas_ledger.measurement_selection (source_version_id, protocol_definition_id)
    WHERE supersedes_id IS NULL;

""",
    """
CREATE TABLE atlas_ledger.release (
    id UUID PRIMARY KEY,
    name TEXT NOT NULL UNIQUE,
    plan_definition_id UUID NOT NULL REFERENCES atlas_ledger.config_definition,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE atlas_ledger.release_member (
    release_id UUID NOT NULL REFERENCES atlas_ledger.release,
    source_version_id UUID NOT NULL REFERENCES atlas_ledger.source_version,
    population_id UUID NOT NULL,
    admission_decision_id UUID NOT NULL REFERENCES atlas_ledger.admission_decision,
    intended_use TEXT NOT NULL CHECK (intended_use IN ('train','eval')),
    PRIMARY KEY (release_id, source_version_id, population_id),
    FOREIGN KEY (admission_decision_id, population_id) REFERENCES atlas_ledger.admission_decision (decision_id, population_id),
    FOREIGN KEY (population_id, source_version_id) REFERENCES atlas_ledger.population (id, source_version_id)
);

CREATE TABLE atlas_ledger.release_artifact (
    release_id UUID NOT NULL REFERENCES atlas_ledger.release,
    role TEXT NOT NULL,
    artifact_id UUID NOT NULL REFERENCES atlas_ledger.artifact,
    PRIMARY KEY (release_id, role, artifact_id)
);

CREATE TABLE atlas_ledger.release_seal (
    id UUID PRIMARY KEY,
    release_id UUID NOT NULL UNIQUE REFERENCES atlas_ledger.release,
    membership_sha256 atlas_ledger.sha256 NOT NULL,
    authority_revision BIGINT NOT NULL CHECK (authority_revision >= 0),
    command_request_id UUID NOT NULL REFERENCES atlas_ledger.command_receipt,
    sealed_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE atlas_ledger.release_publication (
    release_id UUID PRIMARY KEY REFERENCES atlas_ledger.release,
    seal_id UUID NOT NULL UNIQUE REFERENCES atlas_ledger.release_seal,
    authority_revision BIGINT NOT NULL CHECK (authority_revision >= 0),
    command_request_id UUID NOT NULL REFERENCES atlas_ledger.command_receipt,
    published_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE atlas_ledger.obligation_satisfaction (
    obligation_id UUID NOT NULL REFERENCES atlas_ledger.inclusion_obligation_decision,
    release_id UUID NOT NULL REFERENCES atlas_ledger.release_publication,
    PRIMARY KEY (obligation_id, release_id)
);

-- Lock this derived head when applying revocations or publishing a release.
-- The command transaction records an event for every revision increment.
CREATE TABLE atlas_ledger.authority_head (
    singleton BOOLEAN PRIMARY KEY DEFAULT TRUE CHECK (singleton),
    revision BIGINT NOT NULL CHECK (revision >= 0),
    event_id UUID
);
INSERT INTO atlas_ledger.authority_head (singleton, revision) VALUES (TRUE, 0);

ALTER TABLE atlas_ledger.waiver_decision ADD FOREIGN KEY (expires_on_release_id) REFERENCES atlas_ledger.release;
ALTER TABLE atlas_ledger.inclusion_obligation_decision ADD FOREIGN KEY (release_id) REFERENCES atlas_ledger.release;
ALTER TABLE atlas_ledger.frozen_version_authorization_decision ADD FOREIGN KEY (release_id) REFERENCES atlas_ledger.release;

""",
    """
CREATE SEQUENCE atlas_ledger.fencing_token;

CREATE TABLE atlas_ledger.aggregate_head (
    aggregate_type TEXT NOT NULL CHECK (aggregate_type IN (
        'source_registration','source_lifecycle','source_version','execution','run','artifact','work_item','release','measurement'
    )),
    aggregate_id UUID NOT NULL,
    revision BIGINT NOT NULL DEFAULT 0 CHECK (revision >= 0),
    event_id UUID,
    state TEXT NOT NULL DEFAULT 'uninitialized',
    fencing_token BIGINT NOT NULL DEFAULT 0 CHECK (fencing_token >= 0),
    owner TEXT,
    lease_expires_at TIMESTAMPTZ,
    PRIMARY KEY (aggregate_type, aggregate_id),
    CHECK (num_nonnulls(owner, lease_expires_at) IN (0,2))
);

CREATE TABLE atlas_ledger.transition (
    id UUID PRIMARY KEY,
    aggregate_type TEXT NOT NULL,
    aggregate_id UUID NOT NULL,
    revision BIGINT NOT NULL CHECK (revision > 0),
    expected_revision BIGINT NOT NULL CHECK (expected_revision >= 0),
    previous_event_id UUID REFERENCES atlas_ledger.transition,
    event TEXT NOT NULL CHECK (event IN (
        'created','registered','claimed','renewed','released','started','verified',
        'invalidated','completed','failed','cancelled','sealed','published','budget_exhausted'
    )),
    from_state TEXT NOT NULL,
    to_state TEXT NOT NULL,
    fencing_token BIGINT NOT NULL CHECK (fencing_token >= 0),
    actor TEXT NOT NULL CHECK (actor <> ''),
    reason TEXT NOT NULL CHECK (btrim(reason) <> ''),
    owner TEXT,
    lease_expires_at TIMESTAMPTZ,
    scheduler_job TEXT,
    error_class TEXT CHECK (error_class IN ('data','policy','infra','integration')),
    error_code TEXT,
    decision_id UUID REFERENCES atlas_ledger.decision,
    command_request_id UUID REFERENCES atlas_ledger.command_receipt,
    at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE (aggregate_type, aggregate_id, revision),
    FOREIGN KEY (aggregate_type, aggregate_id) REFERENCES atlas_ledger.aggregate_head,
    CHECK (revision = expected_revision + 1),
    CHECK (num_nonnulls(owner, lease_expires_at) IN (0,2)),
    CHECK (event NOT IN ('claimed','renewed') OR owner IS NOT NULL),
    CHECK (event NOT IN ('failed','budget_exhausted') OR error_class IS NOT NULL)
);

ALTER TABLE atlas_ledger.aggregate_head ADD FOREIGN KEY (event_id) REFERENCES atlas_ledger.transition
    DEFERRABLE INITIALLY DEFERRED;

CREATE FUNCTION atlas_ledger.check_aggregate() RETURNS TRIGGER LANGUAGE plpgsql AS $$
DECLARE
    target_table TEXT;
    present BOOLEAN;
BEGIN
    target_table := CASE NEW.aggregate_type
        WHEN 'source_registration' THEN 'source'
        WHEN 'source_lifecycle' THEN 'source'
        WHEN 'source_version' THEN 'source_version'
        ELSE NEW.aggregate_type
    END;
    EXECUTE format('SELECT EXISTS (SELECT 1 FROM atlas_ledger.%I WHERE id=$1)', target_table)
        INTO present USING NEW.aggregate_id;
    IF NOT present THEN
        RAISE EXCEPTION 'aggregate target does not exist: %', NEW.aggregate_type USING ERRCODE='23503';
    END IF;
    RETURN NEW;
END;
$$;

CREATE TRIGGER aggregate_target BEFORE INSERT ON atlas_ledger.aggregate_head
    FOR EACH ROW EXECUTE FUNCTION atlas_ledger.check_aggregate();

CREATE TABLE atlas_ledger.command_event (
    request_id UUID NOT NULL REFERENCES atlas_ledger.command_receipt,
    event_id UUID NOT NULL REFERENCES atlas_ledger.transition,
    PRIMARY KEY (request_id, event_id)
);

CREATE VIEW atlas_ledger.registered_source AS
    SELECT s.*, COALESCE(h.state='registered',FALSE) AS registered
    FROM atlas_ledger.source s LEFT JOIN atlas_ledger.aggregate_head h
        ON h.aggregate_type='source_registration' AND h.aggregate_id=s.id;

CREATE VIEW atlas_ledger.committed_output AS
    SELECT o.artifact_id,o.run_id,o.role,c.id AS completion_id
    FROM atlas_ledger.output_registration o
    JOIN atlas_ledger.stage_output so ON so.registration_id=o.id
    JOIN atlas_ledger.stage_completion c ON c.id=so.completion_id;

CREATE VIEW atlas_ledger.current_source_selection AS
    SELECT s.* FROM atlas_ledger.source_selection s
    WHERE NOT EXISTS (SELECT 1 FROM atlas_ledger.source_selection n WHERE n.supersedes_id=s.id);

""",
    """
ALTER TABLE atlas_ledger.catalog_snapshot ADD FOREIGN KEY (imported_by_run_id)
    REFERENCES atlas_ledger.run DEFERRABLE INITIALLY DEFERRED;
ALTER TABLE atlas_ledger.run_binding ADD FOREIGN KEY (population_id) REFERENCES atlas_ledger.population;
ALTER TABLE atlas_ledger.run_binding ADD FOREIGN KEY (artifact_id) REFERENCES atlas_ledger.artifact;
ALTER TABLE atlas_ledger.output_registration ADD FOREIGN KEY (verification_event_id) REFERENCES atlas_ledger.transition;

CREATE FUNCTION atlas_ledger.reject_mutation() RETURNS TRIGGER LANGUAGE plpgsql AS $$
BEGIN
    RAISE EXCEPTION 'immutable Atlas fact: %.%', TG_TABLE_SCHEMA,TG_TABLE_NAME USING ERRCODE='55000';
END;
$$;

-- The CHECK on the parent kind and the child's composite FK constrain this dispatch.
CREATE FUNCTION atlas_ledger.require_kind_child() RETURNS TRIGGER LANGUAGE plpgsql AS $$
DECLARE
    present BOOLEAN;
BEGIN
    EXECUTE format('SELECT EXISTS (SELECT 1 FROM atlas_ledger.%I WHERE %I=$1)',
        NEW.kind || '_' || TG_ARGV[0], TG_ARGV[1]) INTO present USING NEW.id;
    IF NOT present THEN
        RAISE EXCEPTION 'missing typed child for % %', TG_ARGV[0],NEW.kind USING ERRCODE='23514';
    END IF;
    RETURN NULL;
END;
$$;

CREATE CONSTRAINT TRIGGER definition_child AFTER INSERT ON atlas_ledger.definition
    DEFERRABLE INITIALLY DEFERRED FOR EACH ROW
    EXECUTE FUNCTION atlas_ledger.require_kind_child('definition','definition_id');
CREATE CONSTRAINT TRIGGER measurement_child AFTER INSERT ON atlas_ledger.measurement
    DEFERRABLE INITIALLY DEFERRED FOR EACH ROW
    EXECUTE FUNCTION atlas_ledger.require_kind_child('measurement','measurement_id');
CREATE CONSTRAINT TRIGGER decision_child AFTER INSERT ON atlas_ledger.decision
    DEFERRABLE INITIALLY DEFERRED FOR EACH ROW
    EXECUTE FUNCTION atlas_ledger.require_kind_child('decision','decision_id');

CREATE FUNCTION atlas_ledger.check_selection_chain() RETURNS TRIGGER LANGUAGE plpgsql AS $$
DECLARE
    prior atlas_ledger.source_selection%ROWTYPE;
BEGIN
    IF NEW.supersedes_id IS NULL THEN RETURN NEW; END IF;
    SELECT * INTO STRICT prior FROM atlas_ledger.source_selection WHERE id=NEW.supersedes_id;
    IF (prior.source_id,prior.intended_use) IS DISTINCT FROM (NEW.source_id,NEW.intended_use) THEN
        RAISE EXCEPTION 'selection supersedes a different subject' USING ERRCODE='23514';
    END IF;
    RETURN NEW;
END;
$$;

CREATE TRIGGER source_selection_chain BEFORE INSERT ON atlas_ledger.source_selection
    FOR EACH ROW EXECUTE FUNCTION atlas_ledger.check_selection_chain();

CREATE FUNCTION atlas_ledger.check_alias() RETURNS TRIGGER LANGUAGE plpgsql AS $$
BEGIN
    IF EXISTS (SELECT 1 FROM atlas_ledger.source WHERE canonical_id=NEW.alias AND id<>NEW.source_id) THEN
        RAISE EXCEPTION 'alias names a different canonical source' USING ERRCODE='23505';
    END IF;
    RETURN NEW;
END;
$$;

CREATE TRIGGER source_alias_identity BEFORE INSERT ON atlas_ledger.source_alias
    FOR EACH ROW EXECUTE FUNCTION atlas_ledger.check_alias();

CREATE FUNCTION atlas_ledger.reserve_canonical_name() RETURNS TRIGGER LANGUAGE plpgsql AS $$
BEGIN
    INSERT INTO atlas_ledger.source_alias (alias,source_id) VALUES (NEW.canonical_id,NEW.id);
    RETURN NEW;
END;
$$;

CREATE TRIGGER canonical_name_reservation AFTER INSERT ON atlas_ledger.source
    FOR EACH ROW EXECUTE FUNCTION atlas_ledger.reserve_canonical_name();

""",
    """
ALTER TABLE atlas_ledger.command_receipt ADD UNIQUE (request_id, command);

CREATE TABLE atlas_ledger.start_work_result (
    request_id UUID PRIMARY KEY,
    command TEXT NOT NULL DEFAULT 'start_work' CHECK (command = 'start_work'),
    execution_id UUID NOT NULL REFERENCES atlas_ledger.execution,
    run_id UUID NOT NULL REFERENCES atlas_ledger.run,
    work_item_id UUID NOT NULL REFERENCES atlas_ledger.work_item,
    lease_event_id UUID NOT NULL REFERENCES atlas_ledger.transition,
    FOREIGN KEY (request_id, command) REFERENCES atlas_ledger.command_receipt (request_id, command)
);

CREATE TABLE atlas_ledger.register_output_result (
    request_id UUID PRIMARY KEY,
    command TEXT NOT NULL DEFAULT 'register_output' CHECK (command = 'register_output'),
    registration_id UUID NOT NULL REFERENCES atlas_ledger.output_registration,
    FOREIGN KEY (request_id, command) REFERENCES atlas_ledger.command_receipt (request_id, command)
);

CREATE TABLE atlas_ledger.finish_stage_result (
    request_id UUID PRIMARY KEY,
    command TEXT NOT NULL DEFAULT 'finish_stage' CHECK (command = 'finish_stage'),
    completion_id UUID NOT NULL REFERENCES atlas_ledger.stage_completion,
    FOREIGN KEY (request_id, command) REFERENCES atlas_ledger.command_receipt (request_id, command)
);

CREATE TABLE atlas_ledger.record_measurement_result (
    request_id UUID PRIMARY KEY,
    command TEXT NOT NULL DEFAULT 'record_measurement' CHECK (command = 'record_measurement'),
    measurement_id UUID NOT NULL REFERENCES atlas_ledger.measurement,
    selection_id UUID REFERENCES atlas_ledger.measurement_selection,
    selection_reason TEXT NOT NULL,
    FOREIGN KEY (request_id, command) REFERENCES atlas_ledger.command_receipt (request_id, command)
);

CREATE TABLE atlas_ledger.transition_source_result (
    request_id UUID PRIMARY KEY,
    command TEXT NOT NULL DEFAULT 'transition_source' CHECK (command = 'transition_source'),
    decision_id UUID NOT NULL REFERENCES atlas_ledger.transition_decision,
    selection_id UUID REFERENCES atlas_ledger.source_selection,
    lifecycle_revision BIGINT NOT NULL CHECK (lifecycle_revision > 0),
    selection_revision BIGINT CHECK (selection_revision > 0),
    CHECK ((selection_id IS NULL) = (selection_revision IS NULL)),
    FOREIGN KEY (request_id, command) REFERENCES atlas_ledger.command_receipt (request_id, command)
);

CREATE TABLE atlas_ledger.seal_release_result (
    request_id UUID PRIMARY KEY,
    command TEXT NOT NULL DEFAULT 'seal_release' CHECK (command = 'seal_release'),
    seal_id UUID NOT NULL REFERENCES atlas_ledger.release_seal,
    revision BIGINT NOT NULL CHECK (revision > 0),
    FOREIGN KEY (request_id, command) REFERENCES atlas_ledger.command_receipt (request_id, command)
);

CREATE TABLE atlas_ledger.publish_release_result (
    request_id UUID PRIMARY KEY,
    command TEXT NOT NULL DEFAULT 'publish_release' CHECK (command = 'publish_release'),
    release_id UUID NOT NULL REFERENCES atlas_ledger.release_publication,
    revision BIGINT NOT NULL CHECK (revision > 0),
    FOREIGN KEY (request_id, command) REFERENCES atlas_ledger.command_receipt (request_id, command)
);

CREATE FUNCTION atlas_ledger.require_command_result() RETURNS TRIGGER LANGUAGE plpgsql AS $$
DECLARE
    present BOOLEAN;
BEGIN
    EXECUTE format('SELECT EXISTS (SELECT 1 FROM atlas_ledger.%I WHERE request_id=$1)',
        NEW.command || '_result') INTO present USING NEW.request_id;
    IF NOT present THEN
        RAISE EXCEPTION 'missing typed command result for %',NEW.command USING ERRCODE='23514';
    END IF;
    RETURN NULL;
END;
$$;

CREATE CONSTRAINT TRIGGER command_result AFTER INSERT ON atlas_ledger.command_receipt
    DEFERRABLE INITIALLY DEFERRED FOR EACH ROW EXECUTE FUNCTION atlas_ledger.require_command_result();

ALTER TABLE atlas_ledger.execution ADD FOREIGN KEY (policy_id)
    REFERENCES atlas_ledger.policy_definition DEFERRABLE INITIALLY DEFERRED;
ALTER TABLE atlas_ledger.command_receipt ADD FOREIGN KEY (policy_id)
    REFERENCES atlas_ledger.policy_definition DEFERRABLE INITIALLY DEFERRED;
ALTER TABLE atlas_ledger.run ADD FOREIGN KEY (output_contract_id)
    REFERENCES atlas_ledger.output_contract_definition DEFERRABLE INITIALLY DEFERRED;
ALTER TABLE atlas_ledger.artifact ADD FOREIGN KEY (output_contract_id)
    REFERENCES atlas_ledger.output_contract_definition DEFERRABLE INITIALLY DEFERRED;
ALTER TABLE atlas_ledger.population ADD FOREIGN KEY (selection_definition_id)
    REFERENCES atlas_ledger.sampling_definition;

CREATE FUNCTION atlas_ledger.check_completion_chain() RETURNS TRIGGER LANGUAGE plpgsql AS $$
DECLARE
    prior atlas_ledger.stage_completion%ROWTYPE;
BEGIN
    IF NEW.supersedes_id IS NULL THEN RETURN NEW; END IF;
    SELECT * INTO STRICT prior FROM atlas_ledger.stage_completion WHERE id=NEW.supersedes_id;
    IF (prior.execution_id,prior.stage_key,prior.generation+1)
        IS DISTINCT FROM (NEW.execution_id,NEW.stage_key,NEW.generation) THEN
        RAISE EXCEPTION 'completion supersedes another stage or generation' USING ERRCODE='23514';
    END IF;
    RETURN NEW;
END;
$$;

CREATE TRIGGER stage_completion_chain BEFORE INSERT ON atlas_ledger.stage_completion
    FOR EACH ROW EXECUTE FUNCTION atlas_ledger.check_completion_chain();

ALTER TABLE atlas_ledger.task_identity ADD FOREIGN KEY (identity_definition_id)
    REFERENCES atlas_ledger.protocol_definition;

""",
    """
-- Derived heads can be written only by their event triggers.
CREATE FUNCTION atlas_ledger.guard_head() RETURNS TRIGGER LANGUAGE plpgsql AS $$
BEGIN
    IF TG_OP='DELETE' OR (TG_OP='UPDATE' AND pg_trigger_depth()<2) THEN
        RAISE EXCEPTION 'head changes require an event' USING ERRCODE='55000';
    END IF;
    IF TG_OP='INSERT' THEN
        IF NEW.revision<>0 OR NEW.event_id IS NOT NULL OR NEW.state<>'uninitialized'
           OR NEW.fencing_token<>0 OR NEW.owner IS NOT NULL OR NEW.lease_expires_at IS NOT NULL THEN
            RAISE EXCEPTION 'head must begin at revision zero' USING ERRCODE='23514';
        END IF;
    END IF;
    RETURN NEW;
END;
$$;
CREATE TRIGGER derived_head BEFORE INSERT OR UPDATE OR DELETE ON atlas_ledger.aggregate_head
    FOR EACH ROW EXECUTE FUNCTION atlas_ledger.guard_head();
CREATE TRIGGER derived_authority BEFORE UPDATE OR DELETE ON atlas_ledger.authority_head
    FOR EACH ROW EXECUTE FUNCTION atlas_ledger.guard_head();

CREATE FUNCTION atlas_ledger.check_work_fence() RETURNS TRIGGER LANGUAGE plpgsql AS $$
DECLARE
    held atlas_ledger.aggregate_head%ROWTYPE;
BEGIN
    SELECT * INTO STRICT held FROM atlas_ledger.aggregate_head
        WHERE aggregate_type='work_item' AND aggregate_id=NEW.work_item_id FOR UPDATE;
    IF held.owner IS DISTINCT FROM NEW.owner OR held.fencing_token<>NEW.fencing_token
       OR held.lease_expires_at IS NULL OR held.lease_expires_at<clock_timestamp() THEN
        RAISE EXCEPTION 'stale output or completion fence' USING ERRCODE='40001';
    END IF;
    RETURN NEW;
END;
$$;
CREATE TRIGGER output_fence BEFORE INSERT ON atlas_ledger.output_registration
    FOR EACH ROW EXECUTE FUNCTION atlas_ledger.check_work_fence();
CREATE TRIGGER completion_fence BEFORE INSERT ON atlas_ledger.stage_completion
    FOR EACH ROW EXECUTE FUNCTION atlas_ledger.check_work_fence();

ALTER TABLE atlas_ledger.transition ADD UNIQUE (id,aggregate_type,aggregate_id,event);
ALTER TABLE atlas_ledger.output_registration ADD COLUMN verification_type TEXT NOT NULL DEFAULT 'artifact'
    CHECK (verification_type='artifact');
ALTER TABLE atlas_ledger.output_registration ADD COLUMN verification_event TEXT NOT NULL DEFAULT 'verified'
    CHECK (verification_event='verified');
ALTER TABLE atlas_ledger.output_registration ADD FOREIGN KEY
    (verification_event_id,verification_type,artifact_id,verification_event)
    REFERENCES atlas_ledger.transition (id,aggregate_type,aggregate_id,event);
ALTER TABLE atlas_ledger.measurement ADD COLUMN verification_type TEXT NOT NULL DEFAULT 'measurement'
    CHECK (verification_type='measurement');
ALTER TABLE atlas_ledger.measurement ADD COLUMN verification_event TEXT NOT NULL DEFAULT 'verified'
    CHECK (verification_event='verified');
ALTER TABLE atlas_ledger.measurement ADD FOREIGN KEY
    (verification_event_id,verification_type,id,verification_event)
    REFERENCES atlas_ledger.transition (id,aggregate_type,aggregate_id,event) DEFERRABLE INITIALLY DEFERRED;

CREATE TABLE atlas_ledger.definition_retirement (
    definition_id UUID PRIMARY KEY REFERENCES atlas_ledger.definition,
    reason_code TEXT NOT NULL CHECK (btrim(reason_code)<>''),
    reason_text TEXT NOT NULL CHECK (btrim(reason_text)<>''),
    actor TEXT NOT NULL CHECK (btrim(actor)<>''),
    retired_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE atlas_ledger.authority_event (
    id UUID PRIMARY KEY,
    revision BIGINT NOT NULL UNIQUE CHECK (revision>0),
    previous_event_id UUID UNIQUE REFERENCES atlas_ledger.authority_event,
    decision_id UUID REFERENCES atlas_ledger.decision,
    transition_id UUID REFERENCES atlas_ledger.transition,
    retired_definition_id UUID REFERENCES atlas_ledger.definition_retirement,
    source_selection_id UUID REFERENCES atlas_ledger.source_selection,
    measurement_selection_id UUID REFERENCES atlas_ledger.measurement_selection,
    privacy_evidence_id UUID,
    applied_claim_id UUID,
    applied_version_id UUID,
    FOREIGN KEY (applied_claim_id,applied_version_id) REFERENCES atlas_ledger.claim_application,
    CHECK ((applied_claim_id IS NULL)=(applied_version_id IS NULL)),
    at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    CHECK (num_nonnulls(decision_id,transition_id,retired_definition_id,source_selection_id,
        measurement_selection_id,privacy_evidence_id,applied_claim_id)=1),
    CHECK ((revision=1)=(previous_event_id IS NULL))
);
ALTER TABLE atlas_ledger.authority_head ADD FOREIGN KEY (event_id) REFERENCES atlas_ledger.authority_event
    DEFERRABLE INITIALLY DEFERRED;

CREATE FUNCTION atlas_ledger.advance_authority() RETURNS TRIGGER LANGUAGE plpgsql AS $$
DECLARE
    prior atlas_ledger.authority_head%ROWTYPE;
BEGIN
    SELECT * INTO STRICT prior FROM atlas_ledger.authority_head WHERE singleton FOR UPDATE;
    IF (NEW.revision,NEW.previous_event_id) IS DISTINCT FROM (prior.revision+1,prior.event_id) THEN
        RAISE EXCEPTION 'stale authority revision' USING ERRCODE='40001';
    END IF;
    UPDATE atlas_ledger.authority_head SET revision=NEW.revision,event_id=NEW.id WHERE singleton;
    RETURN NEW;
END;
$$;
CREATE TRIGGER authority_projection BEFORE INSERT ON atlas_ledger.authority_event
    FOR EACH ROW EXECUTE FUNCTION atlas_ledger.advance_authority();

CREATE FUNCTION atlas_ledger.record_authority_change() RETURNS TRIGGER LANGUAGE plpgsql AS $$
DECLARE
    prior atlas_ledger.authority_head%ROWTYPE;
    decision UUID;
    transition UUID;
    retirement UUID;
    source_selection UUID;
    measurement_selection UUID;
    privacy_evidence UUID;
    applied_claim UUID;
    applied_version UUID;
BEGIN
    IF TG_TABLE_NAME='decision' THEN decision := NEW.id;
    ELSIF TG_TABLE_NAME='transition' THEN transition := NEW.id;
    ELSIF TG_TABLE_NAME='source_selection' THEN source_selection := NEW.id;
    ELSIF TG_TABLE_NAME='measurement_selection' THEN measurement_selection := NEW.id;
    ELSIF TG_TABLE_NAME='privacy_evidence' THEN privacy_evidence := NEW.evidence_id;
    ELSIF TG_TABLE_NAME='claim_application' THEN applied_claim := NEW.claim_id; applied_version := NEW.source_version_id;
    ELSE retirement := NEW.definition_id;
    END IF;
    SELECT * INTO STRICT prior FROM atlas_ledger.authority_head WHERE singleton FOR UPDATE;
    INSERT INTO atlas_ledger.authority_event
        (id,revision,previous_event_id,decision_id,transition_id,retired_definition_id,
         source_selection_id,measurement_selection_id,privacy_evidence_id,applied_claim_id,applied_version_id)
    VALUES (gen_random_uuid(),prior.revision+1,prior.event_id,
        decision,transition,retirement,source_selection,measurement_selection,privacy_evidence,applied_claim,applied_version);
    RETURN NEW;
END;
$$;
CREATE TRIGGER decision_authority AFTER INSERT ON atlas_ledger.decision
    FOR EACH ROW EXECUTE FUNCTION atlas_ledger.record_authority_change();
CREATE TRIGGER invalidation_authority AFTER INSERT ON atlas_ledger.transition
    FOR EACH ROW WHEN (NEW.event='invalidated') EXECUTE FUNCTION atlas_ledger.record_authority_change();
CREATE TRIGGER retirement_authority AFTER INSERT ON atlas_ledger.definition_retirement
    FOR EACH ROW EXECUTE FUNCTION atlas_ledger.record_authority_change();

CREATE TRIGGER source_selection_authority AFTER INSERT ON atlas_ledger.source_selection
    FOR EACH ROW EXECUTE FUNCTION atlas_ledger.record_authority_change();
CREATE TRIGGER measurement_selection_authority AFTER INSERT ON atlas_ledger.measurement_selection
    FOR EACH ROW EXECUTE FUNCTION atlas_ledger.record_authority_change();

CREATE TRIGGER claim_application_authority AFTER INSERT ON atlas_ledger.claim_application
    FOR EACH ROW EXECUTE FUNCTION atlas_ledger.record_authority_change();

""",
    """
-- Bulk payloads remain artifacts. Decision evidence and imported provenance are relational.
CREATE TABLE atlas_ledger.evidence (
    id UUID PRIMARY KEY,
    kind TEXT NOT NULL CHECK (kind IN ('receipt','license','privacy','exclusion')),
    run_id UUID NOT NULL REFERENCES atlas_ledger.run,
    source_uri TEXT,
    source_sha256 atlas_ledger.sha256,
    imported_by_run_id UUID REFERENCES atlas_ledger.run,
    CHECK ((source_uri IS NULL)=(source_sha256 IS NULL)),
    CHECK ((source_uri IS NULL)=(imported_by_run_id IS NULL)),
    UNIQUE (id,kind)
);
CREATE TABLE atlas_ledger.receipt_evidence (
    evidence_id UUID PRIMARY KEY,
    kind TEXT NOT NULL DEFAULT 'receipt' CHECK (kind='receipt'),
    contract_id UUID NOT NULL REFERENCES atlas_ledger.output_contract_definition,
    stage_key TEXT NOT NULL,
    input_sha256 atlas_ledger.sha256 NOT NULL,
    output_sha256 atlas_ledger.sha256 NOT NULL,
    producer_revision TEXT NOT NULL,
    verified BOOLEAN NOT NULL,
    FOREIGN KEY (evidence_id,kind) REFERENCES atlas_ledger.evidence (id,kind)
);
CREATE TABLE atlas_ledger.receipt_output (
    evidence_id UUID NOT NULL REFERENCES atlas_ledger.receipt_evidence,
    role TEXT NOT NULL,
    artifact_id UUID NOT NULL REFERENCES atlas_ledger.artifact,
    PRIMARY KEY (evidence_id,role,artifact_id)
);
CREATE TABLE atlas_ledger.license_evidence (
    evidence_id UUID PRIMARY KEY,
    kind TEXT NOT NULL DEFAULT 'license' CHECK (kind='license'),
    source_id UUID NOT NULL REFERENCES atlas_ledger.source,
    license_identifier TEXT NOT NULL,
    license_text TEXT NOT NULL,
    license_sha256 atlas_ledger.sha256 NOT NULL,
    upstream_uri TEXT NOT NULL,
    upstream_revision TEXT,
    permission TEXT NOT NULL CHECK (permission IN ('approved','banned','unresolved')),
    explanation TEXT NOT NULL,
    FOREIGN KEY (evidence_id,kind) REFERENCES atlas_ledger.evidence (id,kind)
);
CREATE TABLE atlas_ledger.privacy_evidence (
    evidence_id UUID PRIMARY KEY,
    kind TEXT NOT NULL DEFAULT 'privacy' CHECK (kind='privacy'),
    source_id UUID NOT NULL REFERENCES atlas_ledger.source,
    restriction TEXT NOT NULL CHECK (restriction IN ('open','private_always')),
    evidence_destination TEXT NOT NULL CHECK (evidence_destination IN ('private_hf','incompatible','unresolved')),
    restriction_basis TEXT NOT NULL,
    upstream_uri TEXT,
    applies_to_history BOOLEAN NOT NULL,
    FOREIGN KEY (evidence_id,kind) REFERENCES atlas_ledger.evidence (id,kind)
);
ALTER TABLE atlas_ledger.authority_event ADD FOREIGN KEY (privacy_evidence_id)
    REFERENCES atlas_ledger.privacy_evidence;
CREATE TRIGGER privacy_evidence_authority AFTER INSERT ON atlas_ledger.privacy_evidence
    FOR EACH ROW WHEN (NEW.evidence_destination IN ('unresolved','incompatible'))
    EXECUTE FUNCTION atlas_ledger.record_authority_change();
CREATE TABLE atlas_ledger.exclusion_evidence (
    evidence_id UUID PRIMARY KEY,
    kind TEXT NOT NULL DEFAULT 'exclusion' CHECK (kind='exclusion'),
    source_id UUID NOT NULL REFERENCES atlas_ledger.source,
    source_version_id UUID REFERENCES atlas_ledger.source_version,
    reason_code TEXT NOT NULL CHECK (btrim(reason_code)<>''),
    claim_text TEXT NOT NULL,
    observed_behavior TEXT NOT NULL,
    expected_behavior TEXT NOT NULL,
    FOREIGN KEY (evidence_id,kind) REFERENCES atlas_ledger.evidence (id,kind)
);
ALTER TABLE atlas_ledger.measurement_evidence ADD FOREIGN KEY (evidence_id) REFERENCES atlas_ledger.evidence;
ALTER TABLE atlas_ledger.decision_evidence ADD FOREIGN KEY (evidence_id) REFERENCES atlas_ledger.evidence;
CREATE CONSTRAINT TRIGGER evidence_child AFTER INSERT ON atlas_ledger.evidence
    DEFERRABLE INITIALLY DEFERRED FOR EACH ROW
    EXECUTE FUNCTION atlas_ledger.require_kind_child('evidence','evidence_id');

CREATE TABLE atlas_ledger.measurement_import (
    measurement_id UUID PRIMARY KEY REFERENCES atlas_ledger.measurement,
    source_uri TEXT NOT NULL,
    source_sha256 atlas_ledger.sha256 NOT NULL,
    imported_by_run_id UUID NOT NULL REFERENCES atlas_ledger.run
);
CREATE TABLE atlas_ledger.source_file (
    source_version_id UUID NOT NULL REFERENCES atlas_ledger.source_version,
    path TEXT NOT NULL,
    sha256 atlas_ledger.sha256 NOT NULL,
    bytes BIGINT NOT NULL CHECK (bytes>=0),
    payload_artifact_id UUID REFERENCES atlas_ledger.artifact,
    PRIMARY KEY (source_version_id,path)
);
CREATE TABLE atlas_ledger.census_count (
    measurement_id UUID NOT NULL REFERENCES atlas_ledger.census_measurement,
    dimension TEXT NOT NULL,
    value TEXT NOT NULL,
    count BIGINT NOT NULL CHECK (count>=0),
    PRIMARY KEY (measurement_id,dimension,value)
);
CREATE TABLE atlas_ledger.dedup_task (
    measurement_id UUID NOT NULL REFERENCES atlas_ledger.dedup_measurement,
    population_id UUID NOT NULL,
    task_id TEXT NOT NULL,
    retained_task_id TEXT NOT NULL,
    ordinal BIGINT NOT NULL CHECK (ordinal>=0),
    retained_ordinal BIGINT NOT NULL CHECK (retained_ordinal>=0),
    match_sha256 atlas_ledger.sha256 NOT NULL,
    PRIMARY KEY (measurement_id,population_id,ordinal),
    FOREIGN KEY (population_id,ordinal,task_id) REFERENCES atlas_ledger.task_occurrence (population_id,ordinal,task_id),
    FOREIGN KEY (population_id,retained_ordinal,retained_task_id) REFERENCES atlas_ledger.task_occurrence (population_id,ordinal,task_id),
    FOREIGN KEY (population_id,task_id) REFERENCES atlas_ledger.task_index,
    FOREIGN KEY (population_id,retained_task_id) REFERENCES atlas_ledger.task_index
);
CREATE TABLE atlas_ledger.overlap_match (
    measurement_id UUID NOT NULL REFERENCES atlas_ledger.overlap_measurement,
    left_population_id UUID NOT NULL,
    left_task_id TEXT NOT NULL,
    right_population_id UUID NOT NULL,
    right_task_id TEXT NOT NULL,
    match_kind TEXT NOT NULL,
    score DOUBLE PRECISION NOT NULL,
    PRIMARY KEY (measurement_id,left_task_id,right_task_id,match_kind),
    FOREIGN KEY (left_population_id,left_task_id) REFERENCES atlas_ledger.task_index,
    FOREIGN KEY (right_population_id,right_task_id) REFERENCES atlas_ledger.task_index
);
CREATE TABLE atlas_ledger.oracle_observation (
    measurement_id UUID NOT NULL REFERENCES atlas_ledger.oracle_control_measurement,
    population_id UUID NOT NULL,
    task_id TEXT NOT NULL,
    control TEXT NOT NULL CHECK (control IN ('oracle','noop')),
    outcome TEXT NOT NULL CHECK (outcome IN ('pass','fail','infra','unavailable','inapplicable')),
    reward DOUBLE PRECISION,
    reason_code TEXT NOT NULL CHECK (btrim(reason_code)<>''),
    explanation TEXT NOT NULL,
    transcript_artifact_id UUID REFERENCES atlas_ledger.artifact,
    PRIMARY KEY (measurement_id,task_id,control),
    FOREIGN KEY (population_id,task_id) REFERENCES atlas_ledger.task_index
);
CREATE TABLE atlas_ledger.lexical_summary (
    measurement_id UUID NOT NULL REFERENCES atlas_ledger.contamination_measurement,
    corpus TEXT NOT NULL,
    assessed_count BIGINT NOT NULL CHECK (assessed_count>=0),
    matched_count BIGINT NOT NULL CHECK (matched_count BETWEEN 0 AND assessed_count),
    retained_count BIGINT NOT NULL CHECK (retained_count BETWEEN 0 AND assessed_count),
    threshold DOUBLE PRECISION NOT NULL,
    PRIMARY KEY (measurement_id,corpus)
);
CREATE TABLE atlas_ledger.lexical_match (
    measurement_id UUID NOT NULL REFERENCES atlas_ledger.contamination_measurement,
    population_id UUID NOT NULL,
    task_id TEXT NOT NULL,
    corpus TEXT NOT NULL,
    evaluation_task_id TEXT NOT NULL,
    score DOUBLE PRECISION NOT NULL,
    excluded BOOLEAN NOT NULL,
    PRIMARY KEY (measurement_id,task_id,corpus,evaluation_task_id),
    FOREIGN KEY (population_id,task_id) REFERENCES atlas_ledger.task_index
);
CREATE TABLE atlas_ledger.qc_observation (
    measurement_id UUID NOT NULL REFERENCES atlas_ledger.qc_measurement,
    population_id UUID NOT NULL,
    task_id TEXT NOT NULL,
    verdict TEXT NOT NULL CHECK (verdict IN ('good','some_issues','bad','unknown')),
    status TEXT NOT NULL CHECK (status IN ('reviewed','unavailable')),
    response_status TEXT NOT NULL CHECK (response_status IN ('returned','dropped','timeout','rejected','unavailable')),
    confidence TEXT CHECK (confidence IN ('high','medium','low')),
    reference_status TEXT CHECK (reference_status IN ('consistent','conflict','unknown')),
    conclusive BOOLEAN NOT NULL,
    explanation TEXT NOT NULL,
    response_sha256 atlas_ledger.sha256,
    input_tokens BIGINT CHECK (input_tokens>=0),
    output_tokens BIGINT CHECK (output_tokens>=0),
    PRIMARY KEY (measurement_id,task_id),
    FOREIGN KEY (population_id,task_id) REFERENCES atlas_ledger.task_index,
    CHECK ((response_status='returned')=(response_sha256 IS NOT NULL)),
    CHECK (NOT conclusive OR (response_status='returned' AND status='reviewed' AND verdict<>'unknown')),
    CHECK (status<>'unavailable' OR (NOT conclusive AND verdict='unknown'))
);
CREATE TABLE atlas_ledger.qc_issue (
    measurement_id UUID NOT NULL,
    task_id TEXT NOT NULL,
    issue_code TEXT NOT NULL CHECK (btrim(issue_code)<>''),
    explanation TEXT NOT NULL,
    PRIMARY KEY (measurement_id,task_id,issue_code),
    FOREIGN KEY (measurement_id,task_id) REFERENCES atlas_ledger.qc_observation
);
CREATE TABLE atlas_ledger.difficulty_score (
    measurement_id UUID NOT NULL REFERENCES atlas_ledger.difficulty_measurement,
    population_id UUID NOT NULL,
    task_id TEXT NOT NULL,
    solver_definition_id UUID NOT NULL REFERENCES atlas_ledger.solver_definition,
    trial INTEGER NOT NULL CHECK (trial>=0),
    outcome TEXT NOT NULL CHECK (outcome IN ('scored','infra','unavailable','failed')),
    score DOUBLE PRECISION,
    solved BOOLEAN,
    explanation TEXT NOT NULL,
    transcript_artifact_id UUID REFERENCES atlas_ledger.artifact,
    PRIMARY KEY (measurement_id,task_id,solver_definition_id,trial),
    FOREIGN KEY (population_id,task_id) REFERENCES atlas_ledger.task_index,
    CHECK ((outcome='scored')=(score IS NOT NULL AND solved IS NOT NULL))
);
CREATE TABLE atlas_ledger.curriculum_match (
    measurement_id UUID NOT NULL REFERENCES atlas_ledger.curriculum_measurement,
    population_id UUID NOT NULL,
    task_id TEXT NOT NULL,
    taxonomy_node TEXT NOT NULL,
    score DOUBLE PRECISION NOT NULL,
    PRIMARY KEY (measurement_id,task_id,taxonomy_node),
    FOREIGN KEY (population_id,task_id) REFERENCES atlas_ledger.task_index
);
CREATE TABLE atlas_ledger.backend_probe (
    measurement_id UUID NOT NULL REFERENCES atlas_ledger.backend_qualification_measurement,
    probe TEXT NOT NULL,
    outcome TEXT NOT NULL CHECK (outcome IN ('pass','fail','infra','unavailable')),
    observed TEXT NOT NULL,
    expected TEXT NOT NULL,
    PRIMARY KEY (measurement_id,probe)
);
CREATE TABLE atlas_ledger.drift_observation (
    measurement_id UUID NOT NULL REFERENCES atlas_ledger.drift_check_measurement,
    component TEXT NOT NULL,
    baseline_sha256 atlas_ledger.sha256 NOT NULL,
    observed_sha256 atlas_ledger.sha256,
    reason_code TEXT NOT NULL CHECK (btrim(reason_code)<>''),
    explanation TEXT NOT NULL,
    PRIMARY KEY (measurement_id,component)
);

CREATE TABLE atlas_ledger.stage_evidence (
    completion_id UUID NOT NULL REFERENCES atlas_ledger.stage_completion,
    role TEXT NOT NULL,
    evidence_id UUID REFERENCES atlas_ledger.evidence,
    measurement_id UUID REFERENCES atlas_ledger.measurement,
    PRIMARY KEY (completion_id,role),
    CHECK (num_nonnulls(evidence_id,measurement_id)=1)
);

""",
    """
-- Network work is outside transactions. A prepare is not a visible seal/publication.
CREATE TABLE atlas_ledger.release_prepare (
    id UUID PRIMARY KEY,
    release_id UUID NOT NULL REFERENCES atlas_ledger.release,
    operation TEXT NOT NULL CHECK (operation IN ('seal','publish')),
    command_request_id UUID NOT NULL UNIQUE,
    request_sha256 atlas_ledger.sha256 NOT NULL,
    authority_revision BIGINT NOT NULL CHECK (authority_revision>=0),
    membership_sha256 atlas_ledger.sha256 NOT NULL,
    code_revision TEXT NOT NULL CHECK (code_revision ~ '^[0-9a-f]{40,64}$'),
    code_tree_sha256 atlas_ledger.sha256 NOT NULL,
    code_clean BOOLEAN NOT NULL DEFAULT TRUE CHECK (code_clean),
    prepared_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE (id,release_id)
);
CREATE TABLE atlas_ledger.prepared_release_member (
    prepare_id UUID NOT NULL REFERENCES atlas_ledger.release_prepare,
    source_version_id UUID NOT NULL REFERENCES atlas_ledger.source_version,
    population_id UUID NOT NULL,
    admission_decision_id UUID NOT NULL,
    intended_use TEXT NOT NULL CHECK (intended_use IN ('train','eval')),
    PRIMARY KEY (prepare_id,source_version_id,population_id),
    FOREIGN KEY (population_id,source_version_id) REFERENCES atlas_ledger.population (id,source_version_id),
    FOREIGN KEY (admission_decision_id,population_id) REFERENCES atlas_ledger.admission_decision (decision_id,population_id)
);
CREATE TABLE atlas_ledger.backup_intent (
    id UUID PRIMARY KEY,
    prepare_id UUID UNIQUE REFERENCES atlas_ledger.release_prepare,
    phase_cutover TEXT,
    schema_sha256 atlas_ledger.sha256 NOT NULL,
    authority_revision BIGINT NOT NULL CHECK (authority_revision>=0),
    code_revision TEXT NOT NULL CHECK (code_revision ~ '^[0-9a-f]{40,64}$'),
    code_tree_sha256 atlas_ledger.sha256 NOT NULL,
    code_clean BOOLEAN NOT NULL DEFAULT TRUE CHECK (code_clean),
    repository TEXT NOT NULL CHECK (repository LIKE 'open-athena/%'),
    private_only BOOLEAN NOT NULL CHECK (private_only),
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    CHECK (num_nonnulls(prepare_id,phase_cutover)=1)
);
CREATE TABLE atlas_ledger.backup_receipt (
    id UUID PRIMARY KEY,
    intent_id UUID NOT NULL UNIQUE REFERENCES atlas_ledger.backup_intent,
    dump_artifact_id UUID NOT NULL UNIQUE REFERENCES atlas_ledger.artifact,
    dump_sha256 atlas_ledger.sha256 NOT NULL,
    hf_commit TEXT NOT NULL CHECK (hf_commit ~ '^[0-9a-f]{40,64}$'),
    hf_manifest_path TEXT NOT NULL CHECK (btrim(hf_manifest_path)<>''),
    manifest_sha256 atlas_ledger.sha256 NOT NULL,
    snapshot_identity TEXT NOT NULL CHECK (btrim(snapshot_identity)<>''),
    restored_at TIMESTAMPTZ NOT NULL,
    private_verified_at TIMESTAMPTZ NOT NULL,
    verified_by TEXT NOT NULL CHECK (btrim(verified_by)<>''),
    recorded_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE (id,intent_id)
);
CREATE TABLE atlas_ledger.backup_table_count (
    receipt_id UUID NOT NULL REFERENCES atlas_ledger.backup_receipt,
    schema_name TEXT NOT NULL,
    table_name TEXT NOT NULL,
    row_count BIGINT NOT NULL CHECK (row_count>=0),
    PRIMARY KEY (receipt_id,schema_name,table_name)
);
CREATE TABLE atlas_ledger.backup_invariant (
    receipt_id UUID NOT NULL REFERENCES atlas_ledger.backup_receipt,
    invariant TEXT NOT NULL,
    expected_sha256 atlas_ledger.sha256 NOT NULL,
    restored_sha256 atlas_ledger.sha256 NOT NULL,
    PRIMARY KEY (receipt_id,invariant),
    CHECK (expected_sha256=restored_sha256)
);
CREATE TABLE atlas_ledger.release_operation_failure (
    id UUID PRIMARY KEY,
    prepare_id UUID NOT NULL REFERENCES atlas_ledger.release_prepare,
    backup_intent_id UUID REFERENCES atlas_ledger.backup_intent,
    step TEXT NOT NULL CHECK (step IN ('prepare','backup','validate','finalize')),
    error_class TEXT NOT NULL CHECK (error_class IN ('data','policy','infra','integration')),
    reason_code TEXT NOT NULL CHECK (btrim(reason_code)<>''),
    explanation TEXT NOT NULL,
    at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);
ALTER TABLE atlas_ledger.release_seal ADD COLUMN prepare_id UUID NOT NULL REFERENCES atlas_ledger.release_prepare;
ALTER TABLE atlas_ledger.release_seal ADD COLUMN backup_receipt_id UUID NOT NULL UNIQUE REFERENCES atlas_ledger.backup_receipt;
ALTER TABLE atlas_ledger.release_publication ADD COLUMN prepare_id UUID NOT NULL REFERENCES atlas_ledger.release_prepare;
ALTER TABLE atlas_ledger.release_publication ADD COLUMN backup_receipt_id UUID NOT NULL UNIQUE REFERENCES atlas_ledger.backup_receipt;

CREATE TABLE atlas_ledger.prepared_release_artifact (
    prepare_id UUID NOT NULL REFERENCES atlas_ledger.release_prepare,
    role TEXT NOT NULL,
    artifact_id UUID NOT NULL REFERENCES atlas_ledger.artifact,
    PRIMARY KEY (prepare_id,role,artifact_id)
);

ALTER TABLE atlas_ledger.release_seal ADD UNIQUE (id,release_id);
ALTER TABLE atlas_ledger.release_publication ADD FOREIGN KEY (seal_id,release_id)
    REFERENCES atlas_ledger.release_seal (id,release_id);

""",
    """
ALTER TABLE atlas_ledger.qc_measurement ADD COLUMN qualification_passed BOOLEAN;
CREATE FUNCTION atlas_ledger.check_qc_qualification() RETURNS TRIGGER LANGUAGE plpgsql AS $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM atlas_ledger.reviewer_definition r
        WHERE r.definition_id=NEW.reviewer_definition_id AND r.rubric_definition_id=NEW.rubric_definition_id) THEN
        RAISE EXCEPTION 'QC rubric differs from reviewer definition' USING ERRCODE='23514';
    END IF;
    IF NEW.scope<>'canary' AND NOT EXISTS (
        SELECT 1 FROM atlas_ledger.qc_measurement q
        WHERE q.measurement_id=NEW.qualification_measurement_id
            AND q.scope='canary' AND q.reviewer_definition_id=NEW.reviewer_definition_id
            AND q.rubric_definition_id=NEW.rubric_definition_id
    ) THEN
        RAISE EXCEPTION 'QC qualification must be canary for same reviewer' USING ERRCODE='23514';
    END IF;
    RETURN NULL;
END;
$$;
CREATE CONSTRAINT TRIGGER qc_qualification AFTER INSERT ON atlas_ledger.qc_measurement
    DEFERRABLE INITIALLY DEFERRED FOR EACH ROW EXECUTE FUNCTION atlas_ledger.check_qc_qualification();

CREATE FUNCTION atlas_ledger.check_measurement_subject() RETURNS TRIGGER LANGUAGE plpgsql AS $$
DECLARE
    subject_column TEXT;
    subject_id UUID;
BEGIN
    subject_column := CASE NEW.kind
        WHEN 'dedup' THEN 'input_population_id' WHEN 'overlap' THEN 'left_population_id'
        WHEN 'contamination' THEN 'input_population_id' WHEN 'drift_check' THEN 'source_version_id'
        ELSE 'population_id' END;
    EXECUTE format('SELECT %I FROM atlas_ledger.%I WHERE measurement_id=$1',
        subject_column,NEW.kind || '_measurement') INTO STRICT subject_id USING NEW.id;
    IF subject_id IS DISTINCT FROM COALESCE(NEW.subject_population_id,NEW.subject_version_id)
       OR (NEW.kind='drift_check')<>(NEW.subject_version_id IS NOT NULL) THEN
        RAISE EXCEPTION 'measurement child subject mismatch' USING ERRCODE='23514';
    END IF;
    IF NEW.supersedes_id IS NOT NULL AND NOT EXISTS (
        SELECT 1 FROM atlas_ledger.measurement m WHERE m.id=NEW.supersedes_id AND
            (m.kind,m.subject_population_id,m.subject_version_id,m.protocol_definition_id)
            IS NOT DISTINCT FROM (NEW.kind,NEW.subject_population_id,NEW.subject_version_id,NEW.protocol_definition_id)
    ) THEN
        RAISE EXCEPTION 'measurement supersedes a different subject or protocol' USING ERRCODE='23514';
    END IF;
    RETURN NULL;
END;
$$;
CREATE CONSTRAINT TRIGGER measurement_subject AFTER INSERT ON atlas_ledger.measurement
    DEFERRABLE INITIALLY DEFERRED FOR EACH ROW EXECUTE FUNCTION atlas_ledger.check_measurement_subject();

CREATE FUNCTION atlas_ledger.check_measurement_selection() RETURNS TRIGGER LANGUAGE plpgsql AS $$
DECLARE
    candidate atlas_ledger.measurement%ROWTYPE;
    prior atlas_ledger.measurement_selection%ROWTYPE;
BEGIN
    PERFORM 1 FROM atlas_ledger.authority_head WHERE singleton FOR UPDATE;
    SELECT * INTO STRICT candidate FROM atlas_ledger.measurement WHERE id=NEW.measurement_id;
    IF candidate.outcome<>'measured' OR NOT candidate.verified
       OR (candidate.subject_population_id,candidate.subject_version_id,candidate.protocol_definition_id)
          IS DISTINCT FROM (NEW.population_id,NEW.source_version_id,NEW.protocol_definition_id)
       OR NOT EXISTS (SELECT 1 FROM atlas_ledger.aggregate_head WHERE aggregate_type='measurement'
            AND aggregate_id=candidate.id AND state='verified') THEN
        RAISE EXCEPTION 'measurement is not verified and eligible for subject/protocol' USING ERRCODE='23514';
    END IF;
    IF NEW.supersedes_id IS NOT NULL THEN
        SELECT * INTO STRICT prior FROM atlas_ledger.measurement_selection WHERE id=NEW.supersedes_id;
        IF (prior.population_id,prior.source_version_id,prior.protocol_definition_id)
            IS DISTINCT FROM (NEW.population_id,NEW.source_version_id,NEW.protocol_definition_id) THEN
            RAISE EXCEPTION 'measurement selection supersedes a different subject or protocol' USING ERRCODE='23514';
        END IF;
    END IF;
    IF EXISTS (SELECT 1 FROM atlas_ledger.definition_retirement
        WHERE definition_id IN (candidate.protocol_definition_id,NEW.policy_id)) THEN
        RAISE EXCEPTION 'measurement uses retired definition' USING ERRCODE='23514';
    END IF;
    IF candidate.kind='qc' AND EXISTS (
        SELECT 1 FROM atlas_ledger.qc_measurement q
        LEFT JOIN atlas_ledger.qc_measurement c ON c.measurement_id=q.qualification_measurement_id
        LEFT JOIN atlas_ledger.measurement m ON m.id=c.measurement_id
        LEFT JOIN atlas_ledger.aggregate_head h ON h.aggregate_type='measurement' AND h.aggregate_id=m.id
        WHERE q.measurement_id=candidate.id AND q.scope<>'canary'
            AND (c.qualification_passed IS NOT TRUE OR m.verified IS NOT TRUE
                OR m.outcome<>'measured' OR h.state IS DISTINCT FROM 'verified')
    ) THEN
        RAISE EXCEPTION 'reviewer has no valid qualification' USING ERRCODE='23514';
    END IF;
    RETURN NEW;
END;
$$;
CREATE TRIGGER measurement_selection_chain BEFORE INSERT ON atlas_ledger.measurement_selection
    FOR EACH ROW EXECUTE FUNCTION atlas_ledger.check_measurement_selection();
CREATE VIEW atlas_ledger.current_measurement AS
    SELECT s.* FROM atlas_ledger.measurement_selection s
    JOIN atlas_ledger.measurement m ON m.id=s.measurement_id AND m.verified AND m.outcome='measured'
    JOIN atlas_ledger.aggregate_head h ON h.aggregate_type='measurement' AND h.aggregate_id=m.id AND h.state='verified'
    WHERE NOT EXISTS (SELECT 1 FROM atlas_ledger.measurement_selection n WHERE n.supersedes_id=s.id);

CREATE FUNCTION atlas_ledger.check_qc_observations() RETURNS TRIGGER LANGUAGE plpgsql AS $$
DECLARE
    q atlas_ledger.qc_measurement%ROWTYPE;
    observed BIGINT;
    returned BIGINT;
    conclusive BIGINT;
BEGIN
    IF NEW.kind<>'qc' OR NOT NEW.verified THEN RETURN NULL; END IF;
    SELECT * INTO STRICT q FROM atlas_ledger.qc_measurement WHERE measurement_id=NEW.id;
    SELECT count(*),count(*) FILTER (WHERE o.response_status='returned'),
        count(*) FILTER (WHERE o.conclusive) INTO observed,returned,conclusive
        FROM atlas_ledger.qc_observation o WHERE measurement_id=NEW.id;
    IF observed IS DISTINCT FROM q.attempted_count OR returned IS DISTINCT FROM q.returned_count OR conclusive IS DISTINCT FROM q.conclusive_count
       OR EXISTS (SELECT 1 FROM atlas_ledger.qc_observation o
            WHERE o.measurement_id=NEW.id AND o.population_id<>q.population_id) THEN
        RAISE EXCEPTION 'corrupt or missing QC observations' USING ERRCODE='23514';
    END IF;
    RETURN NULL;
END;
$$;
CREATE CONSTRAINT TRIGGER qc_observations AFTER INSERT ON atlas_ledger.measurement
    DEFERRABLE INITIALLY DEFERRED FOR EACH ROW EXECUTE FUNCTION atlas_ledger.check_qc_observations();

CREATE FUNCTION atlas_ledger.check_source_promotion() RETURNS TRIGGER LANGUAGE plpgsql AS $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM atlas_ledger.transition_decision d
        JOIN atlas_ledger.decision p ON p.id=d.decision_id
        WHERE d.decision_id=NEW.decision_id AND d.source_version_id=NEW.source_version_id
            AND p.source_id=NEW.source_id AND d.to_state='Admitted') THEN
        RAISE EXCEPTION 'selection requires matching Admitted transition' USING ERRCODE='23514';
    END IF;
    RETURN NEW;
END;
$$;
CREATE TRIGGER source_promotion BEFORE INSERT ON atlas_ledger.source_selection
    FOR EACH ROW EXECUTE FUNCTION atlas_ledger.check_source_promotion();

CREATE FUNCTION atlas_ledger.check_release_backup() RETURNS TRIGGER LANGUAGE plpgsql AS $$
DECLARE
    prepared atlas_ledger.release_prepare%ROWTYPE;
    authority BIGINT;
BEGIN
    SELECT revision INTO STRICT authority FROM atlas_ledger.authority_head WHERE singleton FOR UPDATE;
    SELECT * INTO STRICT prepared FROM atlas_ledger.release_prepare WHERE id=NEW.prepare_id;
    IF prepared.release_id<>NEW.release_id OR prepared.authority_revision<>authority
       OR NEW.authority_revision<>authority OR prepared.operation<>
            (CASE WHEN TG_TABLE_NAME='release_seal' THEN 'seal' ELSE 'publish' END)
       OR NOT EXISTS (SELECT 1 FROM atlas_ledger.backup_receipt r
            JOIN atlas_ledger.backup_intent i ON i.id=r.intent_id
            JOIN atlas_ledger.artifact a ON a.id=r.dump_artifact_id AND a.sha256=r.dump_sha256
            JOIN atlas_ledger.aggregate_head h ON h.aggregate_type='artifact'
                AND h.aggregate_id=a.id AND h.state='verified'
            WHERE r.id=NEW.backup_receipt_id AND i.prepare_id=prepared.id AND i.private_only
                AND i.authority_revision=authority
                AND (i.code_revision,i.code_tree_sha256,i.code_clean)
                    =(prepared.code_revision,prepared.code_tree_sha256,prepared.code_clean)
                AND EXISTS (SELECT 1 FROM atlas_ledger.backup_table_count c WHERE c.receipt_id=r.id)
                AND EXISTS (SELECT 1 FROM atlas_ledger.backup_invariant c WHERE c.receipt_id=r.id)) THEN
        RAISE EXCEPTION 'stale prepare or missing verified private backup' USING ERRCODE='40001';
    END IF;
    IF EXISTS (SELECT 1 FROM atlas_ledger.privacy_evidence e
            WHERE e.evidence_destination='incompatible'
                OR (e.evidence_destination='unresolved' AND NOT EXISTS (
                    SELECT 1 FROM atlas_ledger.decision d
                    JOIN atlas_ledger.privacy_decision p ON p.decision_id=d.id
                    JOIN atlas_ledger.decision_evidence c ON c.decision_id=d.id AND c.evidence_id=e.evidence_id
                    WHERE d.source_id=e.source_id AND d.source_version_id IS NULL
                        AND p.evidence_destination='private_hf' AND p.applies_to_history
                        AND NOT EXISTS (SELECT 1 FROM atlas_ledger.decision n WHERE n.supersedes_id=d.id)
                )))
       OR EXISTS (SELECT 1 FROM atlas_ledger.privacy_decision p
            WHERE p.evidence_destination<>'private_hf' AND NOT EXISTS (
                SELECT 1 FROM atlas_ledger.decision n WHERE n.supersedes_id=p.decision_id)) THEN
        RAISE EXCEPTION 'evidence restriction blocks self-contained private HF backup' USING ERRCODE='23514';
    END IF;
    IF EXISTS (SELECT 1 FROM atlas_ledger.prepared_release_member m
        JOIN atlas_ledger.source_version v ON v.id=m.source_version_id
        JOIN atlas_ledger.decision d ON d.source_id=v.source_id
        JOIN atlas_ledger.privacy_decision p ON p.decision_id=d.id
        WHERE m.prepare_id=prepared.id AND p.restriction='private_always'
            AND (d.source_version_id IS NULL OR d.source_version_id=v.id OR p.applies_to_history)
            AND NOT EXISTS (SELECT 1 FROM atlas_ledger.decision n WHERE n.supersedes_id=d.id)) THEN
        RAISE EXCEPTION 'private_always payload cannot enter a release' USING ERRCODE='23514';
    END IF;
    IF TG_TABLE_NAME='release_publication' THEN
        IF NOT EXISTS (SELECT 1 FROM atlas_ledger.release_seal s
            WHERE s.id=NEW.seal_id AND s.release_id=NEW.release_id
                AND s.membership_sha256=prepared.membership_sha256) THEN
            RAISE EXCEPTION 'publication membership differs from sealed release' USING ERRCODE='23514';
        END IF;
    ELSE
        IF NEW.membership_sha256<>prepared.membership_sha256 THEN
            RAISE EXCEPTION 'seal membership differs from backup prepare' USING ERRCODE='23514';
        END IF;
    END IF;
    RETURN NEW;
END;
$$;
CREATE TRIGGER seal_backup BEFORE INSERT ON atlas_ledger.release_seal
    FOR EACH ROW EXECUTE FUNCTION atlas_ledger.check_release_backup();
CREATE TRIGGER publish_backup BEFORE INSERT ON atlas_ledger.release_publication
    FOR EACH ROW EXECUTE FUNCTION atlas_ledger.check_release_backup();

-- A measurement is sealed by verification; later observations require a new attempt.
CREATE FUNCTION atlas_ledger.reject_sealed_measurement_child() RETURNS TRIGGER LANGUAGE plpgsql AS $$
BEGIN
    IF EXISTS (SELECT 1 FROM atlas_ledger.aggregate_head WHERE aggregate_type='measurement'
        AND aggregate_id=NEW.measurement_id AND revision>0) THEN
        RAISE EXCEPTION 'measurement evidence is already sealed' USING ERRCODE='55000';
    END IF;
    RETURN NEW;
END;
$$;
DO $$
DECLARE
    child TEXT;
BEGIN
    FOREACH child IN ARRAY ARRAY[
        'census_measurement','dedup_measurement','overlap_measurement','oracle_control_measurement',
        'contamination_measurement','qc_measurement','difficulty_measurement','curriculum_measurement',
        'backend_qualification_measurement','drift_check_measurement','measurement_evidence',
        'measurement_import','census_count','dedup_task','overlap_match','oracle_observation',
        'lexical_summary','lexical_match','qc_observation','qc_issue','difficulty_score',
        'curriculum_match','backend_probe','drift_observation'
    ] LOOP
        EXECUTE format('CREATE TRIGGER sealed_measurement BEFORE INSERT ON atlas_ledger.%I '
            'FOR EACH ROW EXECUTE FUNCTION atlas_ledger.reject_sealed_measurement_child()',child);
    END LOOP;
END;
$$;


CREATE FUNCTION atlas_ledger.check_transition_subject() RETURNS TRIGGER LANGUAGE plpgsql AS $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM atlas_ledger.decision d WHERE d.id=NEW.decision_id
        AND d.source_id=NEW.source_id AND d.source_version_id IS NOT DISTINCT FROM NEW.source_version_id) THEN
        RAISE EXCEPTION 'transition subject differs from decision' USING ERRCODE='23514';
    END IF;
    RETURN NULL;
END;
$$;
CREATE CONSTRAINT TRIGGER transition_subject AFTER INSERT ON atlas_ledger.transition_decision
    DEFERRABLE INITIALLY DEFERRED FOR EACH ROW EXECUTE FUNCTION atlas_ledger.check_transition_subject();

CREATE FUNCTION atlas_ledger.check_admission_subject() RETURNS TRIGGER LANGUAGE plpgsql AS $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM atlas_ledger.decision d
        JOIN atlas_ledger.population p ON p.id=NEW.population_id AND p.source_version_id=d.source_version_id
        JOIN atlas_ledger.source_version v ON v.id=p.source_version_id AND v.source_id=d.source_id
        WHERE d.id=NEW.decision_id) THEN
        RAISE EXCEPTION 'admission receipt differs from population subject' USING ERRCODE='23514';
    END IF;
    RETURN NULL;
END;
$$;
CREATE CONSTRAINT TRIGGER admission_subject AFTER INSERT ON atlas_ledger.admission_decision
    DEFERRABLE INITIALLY DEFERRED FOR EACH ROW EXECUTE FUNCTION atlas_ledger.check_admission_subject();

""",
    """
-- Commands and root startup pull these facts; no controller hook or observer process.
ALTER TABLE atlas_ledger.dispatch_intent ADD COLUMN work_item_id UUID NOT NULL REFERENCES atlas_ledger.work_item;
ALTER TABLE atlas_ledger.dispatch_intent ADD COLUMN owner TEXT NOT NULL CHECK (btrim(owner)<>'');
CREATE TRIGGER dispatch_fence BEFORE INSERT ON atlas_ledger.dispatch_intent
    FOR EACH ROW EXECUTE FUNCTION atlas_ledger.check_work_fence();
ALTER TABLE atlas_ledger.dispatch_intent ADD COLUMN fencing_token BIGINT NOT NULL CHECK (fencing_token>0);
ALTER TABLE atlas_ledger.dispatch_intent ADD FOREIGN KEY (run_id,work_item_id)
    REFERENCES atlas_ledger.run (id,work_item_id);
CREATE TABLE atlas_ledger.dispatch_terminal_result (
    observation_id UUID PRIMARY KEY REFERENCES atlas_ledger.dispatch_observation,
    outcome TEXT NOT NULL CHECK (outcome IN ('succeeded','failed','exhausted','cancelled')),
    error_class TEXT CHECK (error_class IN ('data','policy','infra','integration')),
    reason_code TEXT NOT NULL CHECK (btrim(reason_code)<>''),
    failure_attempts INTEGER NOT NULL CHECK (failure_attempts>=0),
    preemption_attempts INTEGER NOT NULL CHECK (preemption_attempts>=0),
    cost_microunits BIGINT NOT NULL CHECK (cost_microunits>=0),
    CHECK (outcome='succeeded' OR error_class IS NOT NULL)
);
ALTER TABLE atlas_ledger.transition ADD COLUMN reconciliation_observation_id UUID
    REFERENCES atlas_ledger.dispatch_terminal_result;

CREATE FUNCTION atlas_ledger.advance_head() RETURNS TRIGGER LANGUAGE plpgsql AS $$
DECLARE
    prior atlas_ledger.aggregate_head%ROWTYPE;
    reconciled BOOLEAN;
BEGIN
    SELECT * INTO STRICT prior FROM atlas_ledger.aggregate_head
        WHERE aggregate_type=NEW.aggregate_type AND aggregate_id=NEW.aggregate_id FOR UPDATE;
    IF prior.revision<>NEW.expected_revision OR prior.state<>NEW.from_state
       OR prior.event_id IS DISTINCT FROM NEW.previous_event_id THEN
        RAISE EXCEPTION 'stale aggregate revision' USING ERRCODE='40001';
    END IF;
    IF prior.state IN ('completed','failed','cancelled','budget_exhausted','published','invalidated') THEN
        RAISE EXCEPTION 'terminal aggregate cannot transition' USING ERRCODE='23514';
    END IF;
    IF NEW.event IN ('completed','failed','cancelled','budget_exhausted','published','invalidated')
       AND NEW.to_state<>NEW.event THEN
        RAISE EXCEPTION 'terminal state must match typed event' USING ERRCODE='23514';
    END IF;
    IF NEW.aggregate_type='work_item' AND NEW.to_state<>NEW.event THEN
        RAISE EXCEPTION 'work state must match typed event' USING ERRCODE='23514';
    END IF;
    reconciled := NEW.reconciliation_observation_id IS NOT NULL;
    IF reconciled THEN
        IF NEW.aggregate_type<>'work_item' OR NEW.event NOT IN ('failed','completed','cancelled','budget_exhausted')
           OR NOT EXISTS (
            SELECT 1 FROM atlas_ledger.dispatch_terminal_result t
            JOIN atlas_ledger.dispatch_observation o ON o.id=t.observation_id AND o.outcome='terminal'
            JOIN atlas_ledger.dispatch_intent i ON i.id=o.intent_id
            WHERE t.observation_id=NEW.reconciliation_observation_id
                AND i.work_item_id=NEW.aggregate_id AND i.fencing_token=prior.fencing_token
                AND o.scheduler_job=NEW.scheduler_job
                AND (t.outcome<>'succeeded' OR EXISTS (
                    SELECT 1 FROM atlas_ledger.stage_completion c WHERE c.run_id=i.run_id
                        AND c.work_item_id=i.work_item_id AND c.fencing_token=i.fencing_token))
                AND NEW.event=(CASE t.outcome WHEN 'succeeded' THEN 'completed'
                    WHEN 'exhausted' THEN 'budget_exhausted' WHEN 'cancelled' THEN 'cancelled' ELSE 'failed' END)
           ) THEN
            RAISE EXCEPTION 'reconciliation must cite matching terminal dispatch' USING ERRCODE='23514';
        END IF;
    END IF;
    IF NEW.event='claimed' THEN
        IF NEW.owner IS NULL OR NEW.actor IS DISTINCT FROM NEW.owner
           OR NEW.fencing_token<=prior.fencing_token
           OR (prior.owner IS NOT NULL AND prior.lease_expires_at>clock_timestamp()) THEN
            RAISE EXCEPTION 'claim is stale or already held' USING ERRCODE='40001';
        END IF;
    ELSIF NEW.fencing_token<>prior.fencing_token THEN
        RAISE EXCEPTION 'stale fencing token' USING ERRCODE='40001';
    ELSIF prior.owner IS NOT NULL AND NOT reconciled THEN
        IF NEW.actor<>prior.owner OR prior.lease_expires_at<clock_timestamp() THEN
            RAISE EXCEPTION 'lease owner is stale or expired' USING ERRCODE='40001';
        END IF;
        IF NEW.event NOT IN ('released','completed','failed','cancelled','budget_exhausted')
           AND (NEW.owner IS DISTINCT FROM prior.owner OR NEW.lease_expires_at IS NULL) THEN
            RAISE EXCEPTION 'event cannot transfer lease owner' USING ERRCODE='40001';
        END IF;
    ELSIF prior.owner IS NULL AND NEW.aggregate_type='work_item' AND NOT reconciled
          AND NEW.event<>'created' THEN
        RAISE EXCEPTION 'work event requires an active lease or reconciliation' USING ERRCODE='40001';
    ELSIF prior.owner IS NULL AND NEW.owner IS NOT NULL THEN
        RAISE EXCEPTION 'only claim can establish lease' USING ERRCODE='23514';
    END IF;
    IF NEW.event IN ('released','completed','failed','cancelled','budget_exhausted')
       AND (NEW.owner IS NOT NULL OR NEW.lease_expires_at IS NOT NULL) THEN
        RAISE EXCEPTION 'terminal event must release lease' USING ERRCODE='23514';
    END IF;
    UPDATE atlas_ledger.aggregate_head SET
        revision=NEW.revision,event_id=NEW.id,state=NEW.to_state,
        fencing_token=NEW.fencing_token,owner=NEW.owner,lease_expires_at=NEW.lease_expires_at
        WHERE aggregate_type=NEW.aggregate_type AND aggregate_id=NEW.aggregate_id;
    RETURN NEW;
END;
$$;

CREATE TRIGGER transition_head BEFORE INSERT ON atlas_ledger.transition
    FOR EACH ROW EXECUTE FUNCTION atlas_ledger.advance_head();

""",
    """
-- Seal a fact's typed children in its creation transaction. This marker survives
-- dump/restore; no xmin, wall-clock comparison or transaction-ID reuse is involved.
CREATE TABLE atlas_ledger.fact_seal (
    parent_table TEXT NOT NULL,
    parent_id UUID NOT NULL,
    PRIMARY KEY (parent_table,parent_id)
);

CREATE FUNCTION atlas_ledger.seal_fact() RETURNS TRIGGER LANGUAGE plpgsql AS $$
DECLARE
    parent_key UUID;
BEGIN
    parent_key := (to_jsonb(NEW)->>TG_ARGV[0])::UUID;
    INSERT INTO atlas_ledger.fact_seal VALUES (TG_TABLE_NAME,parent_key) ON CONFLICT DO NOTHING;
    RETURN NULL;
END;
$$;

CREATE FUNCTION atlas_ledger.check_fact_child() RETURNS TRIGGER LANGUAGE plpgsql AS $$
DECLARE
    parent_key UUID;
BEGIN
    parent_key := (to_jsonb(NEW)->>TG_ARGV[1])::UUID;
    -- Taking the same parent lock as the sealing transaction closes races with
    -- an uncommitted parent or a concurrently sealed release manifest.
    EXECUTE format('SELECT 1 FROM atlas_ledger.%I WHERE %I=$1 FOR UPDATE',TG_ARGV[0],TG_ARGV[2])
        USING parent_key;
    IF EXISTS (SELECT 1 FROM atlas_ledger.fact_seal s
        WHERE s.parent_table=TG_ARGV[0] AND s.parent_id=parent_key) THEN
        RAISE EXCEPTION 'fact children are already sealed: %',TG_ARGV[0] USING ERRCODE='55000';
    END IF;
    RETURN NEW;
END;
$$;

DO $$
DECLARE
    parent TEXT;
    child TEXT;
    mapping TEXT[];
BEGIN
    FOREACH parent IN ARRAY ARRAY['definition','source_version','population','run','measurement',
        'decision','evidence','stage_completion','backup_receipt','release_prepare','catalog_snapshot'] LOOP
        EXECUTE format('CREATE CONSTRAINT TRIGGER seal_children AFTER INSERT ON atlas_ledger.%I '
            'DEFERRABLE INITIALLY DEFERRED FOR EACH ROW EXECUTE FUNCTION atlas_ledger.seal_fact(''id'')',parent);
    END LOOP;
    FOREACH mapping SLICE 1 IN ARRAY ARRAY[
        ['definition','definition_id','output_contract_definition,converter_definition,environment_image_definition,grader_definition,rubric_definition,backend_profile_definition,reviewer_definition,solver_definition,judge_definition,policy_definition,taxonomy_definition,config_definition,protocol_definition,sampling_definition,policy_requirement,taxonomy_node'],
        ['source_version','source_version_id','source_file,version_definition'],
        ['population','population_id','task_index,task_occurrence,task_facet'],
        ['run','run_id','run_binding'],
        ['decision','decision_id','transition_decision,admission_decision,exclusion_claim_decision,claim_clearance_decision,license_decision,privacy_decision,waiver_decision,inclusion_obligation_decision,frozen_version_authorization_decision,repair_outcome_decision,correction_decision,decision_citation,decision_evidence'],
        ['evidence','evidence_id','receipt_evidence,license_evidence,privacy_evidence,exclusion_evidence,receipt_output'],
        ['stage_completion','completion_id','stage_output,stage_evidence'],
        ['backup_receipt','receipt_id','backup_table_count,backup_invariant'],
        ['release_prepare','prepare_id','prepared_release_member,prepared_release_artifact'],
        ['catalog_snapshot','snapshot_id','catalog_entry'],
        ['release','release_id','release_member,release_artifact']
    ] LOOP
        FOREACH child IN ARRAY string_to_array(mapping[3],',') LOOP
            EXECUTE format('CREATE TRIGGER frozen_parent BEFORE INSERT ON atlas_ledger.%I '
                'FOR EACH ROW EXECUTE FUNCTION atlas_ledger.check_fact_child(%L,%L,''id'')',
                child,mapping[1],mapping[2]);
        END LOOP;
    END LOOP;
    FOREACH child IN ARRAY ARRAY['census_measurement','dedup_measurement','overlap_measurement',
        'oracle_control_measurement','contamination_measurement','qc_measurement','difficulty_measurement',
        'curriculum_measurement','backend_qualification_measurement','drift_check_measurement',
        'measurement_evidence','measurement_import','census_count','dedup_task','overlap_match',
        'oracle_observation','lexical_summary','lexical_match','qc_observation','qc_issue',
        'difficulty_score','curriculum_match','backend_probe','drift_observation'] LOOP
        EXECUTE format('CREATE TRIGGER frozen_parent BEFORE INSERT ON atlas_ledger.%I '
            'FOR EACH ROW EXECUTE FUNCTION atlas_ledger.check_fact_child(''measurement'',''measurement_id'',''id'')',child);
    END LOOP;
END;
$$;

CREATE FUNCTION atlas_ledger.seal_release_manifest() RETURNS TRIGGER LANGUAGE plpgsql AS $$
BEGIN
    PERFORM 1 FROM atlas_ledger.release WHERE id=NEW.release_id FOR UPDATE;
    INSERT INTO atlas_ledger.fact_seal VALUES ('release',NEW.release_id) ON CONFLICT DO NOTHING;
    RETURN NEW;
END;
$$;
CREATE TRIGGER seal_manifest BEFORE INSERT ON atlas_ledger.release_seal
    FOR EACH ROW EXECUTE FUNCTION atlas_ledger.seal_release_manifest();

""",
    """
ALTER TABLE atlas_ledger.dedup_measurement ADD UNIQUE (measurement_id,input_population_id);
ALTER TABLE atlas_ledger.dedup_task ADD FOREIGN KEY (measurement_id,population_id)
    REFERENCES atlas_ledger.dedup_measurement (measurement_id,input_population_id);
ALTER TABLE atlas_ledger.overlap_measurement ADD UNIQUE (measurement_id,left_population_id,right_population_id);
ALTER TABLE atlas_ledger.overlap_match ADD FOREIGN KEY (measurement_id,left_population_id,right_population_id)
    REFERENCES atlas_ledger.overlap_measurement (measurement_id,left_population_id,right_population_id);
ALTER TABLE atlas_ledger.oracle_control_measurement ADD UNIQUE (measurement_id,population_id);
ALTER TABLE atlas_ledger.oracle_observation ADD FOREIGN KEY (measurement_id,population_id)
    REFERENCES atlas_ledger.oracle_control_measurement (measurement_id,population_id);
ALTER TABLE atlas_ledger.contamination_measurement ADD UNIQUE (measurement_id,input_population_id);
ALTER TABLE atlas_ledger.lexical_match ADD FOREIGN KEY (measurement_id,population_id)
    REFERENCES atlas_ledger.contamination_measurement (measurement_id,input_population_id);
ALTER TABLE atlas_ledger.lexical_match ADD FOREIGN KEY (measurement_id,corpus)
    REFERENCES atlas_ledger.lexical_summary;
ALTER TABLE atlas_ledger.qc_measurement ADD UNIQUE (measurement_id,population_id);
ALTER TABLE atlas_ledger.qc_observation ADD FOREIGN KEY (measurement_id,population_id)
    REFERENCES atlas_ledger.qc_measurement (measurement_id,population_id);
ALTER TABLE atlas_ledger.difficulty_measurement ADD UNIQUE (measurement_id,population_id,solver_definition_id);
ALTER TABLE atlas_ledger.difficulty_score ADD FOREIGN KEY (measurement_id,population_id,solver_definition_id)
    REFERENCES atlas_ledger.difficulty_measurement (measurement_id,population_id,solver_definition_id);
ALTER TABLE atlas_ledger.curriculum_measurement ADD UNIQUE (measurement_id,population_id,taxonomy_definition_id);
ALTER TABLE atlas_ledger.curriculum_match ADD COLUMN taxonomy_definition_id UUID NOT NULL;
ALTER TABLE atlas_ledger.curriculum_match ADD FOREIGN KEY (measurement_id,population_id,taxonomy_definition_id)
    REFERENCES atlas_ledger.curriculum_measurement (measurement_id,population_id,taxonomy_definition_id);
ALTER TABLE atlas_ledger.curriculum_match ADD FOREIGN KEY (taxonomy_definition_id,taxonomy_node)
    REFERENCES atlas_ledger.taxonomy_node;

CREATE TABLE atlas_ledger.oracle_control_count (
    measurement_id UUID NOT NULL REFERENCES atlas_ledger.oracle_control_measurement,
    control TEXT NOT NULL CHECK (control IN ('oracle','noop')),
    checked_count BIGINT NOT NULL CHECK (checked_count>=0),
    expected_count BIGINT NOT NULL CHECK (expected_count BETWEEN 0 AND checked_count),
    infra_count BIGINT NOT NULL CHECK (infra_count BETWEEN 0 AND checked_count),
    unavailable_count BIGINT NOT NULL CHECK (unavailable_count BETWEEN 0 AND checked_count),
    inapplicable_count BIGINT NOT NULL CHECK (inapplicable_count BETWEEN 0 AND checked_count),
    PRIMARY KEY (measurement_id,control),
    CHECK (expected_count+infra_count+unavailable_count+inapplicable_count<=checked_count)
);
CREATE TRIGGER frozen_parent BEFORE INSERT ON atlas_ledger.oracle_control_count
    FOR EACH ROW EXECUTE FUNCTION atlas_ledger.check_fact_child('measurement','measurement_id','id');
CREATE TRIGGER sealed_measurement BEFORE INSERT ON atlas_ledger.oracle_control_count
    FOR EACH ROW EXECUTE FUNCTION atlas_ledger.reject_sealed_measurement_child();

CREATE FUNCTION atlas_ledger.check_oracle_counts() RETURNS TRIGGER LANGUAGE plpgsql AS $$
BEGIN
    IF NEW.kind<>'oracle_control' OR NOT NEW.verified THEN RETURN NULL; END IF;
    IF EXISTS (
        SELECT 1 FROM atlas_ledger.oracle_control_count c FULL JOIN (
            SELECT measurement_id,control,count(*) AS checked_count,
                count(*) FILTER (WHERE outcome=CASE control WHEN 'oracle' THEN 'pass' ELSE 'fail' END) AS expected_count,
                count(*) FILTER (WHERE outcome='infra') AS infra_count,
                count(*) FILTER (WHERE outcome='unavailable') AS unavailable_count,
                count(*) FILTER (WHERE outcome='inapplicable') AS inapplicable_count
            FROM atlas_ledger.oracle_observation WHERE measurement_id=NEW.id GROUP BY measurement_id,control
        ) o USING (measurement_id,control)
        WHERE COALESCE(c.measurement_id,o.measurement_id)=NEW.id
            AND (c.checked_count,c.expected_count,c.infra_count,c.unavailable_count,c.inapplicable_count)
                IS DISTINCT FROM (o.checked_count,o.expected_count,o.infra_count,o.unavailable_count,o.inapplicable_count)
    ) OR NOT EXISTS (SELECT 1 FROM atlas_ledger.oracle_control_count WHERE measurement_id=NEW.id) THEN
        RAISE EXCEPTION 'oracle and noop counts differ from observations' USING ERRCODE='23514';
    END IF;
    RETURN NULL;
END;
$$;
CREATE CONSTRAINT TRIGGER oracle_counts AFTER INSERT ON atlas_ledger.measurement
    DEFERRABLE INITIALLY DEFERRED FOR EACH ROW EXECUTE FUNCTION atlas_ledger.check_oracle_counts();

""",
    """
CREATE TABLE atlas_ledger.record_decision_result (
    request_id UUID PRIMARY KEY,
    command TEXT NOT NULL DEFAULT 'record_decision' CHECK (command='record_decision'),
    decision_id UUID REFERENCES atlas_ledger.decision,
    retired_definition_id UUID REFERENCES atlas_ledger.definition_retirement,
    applied_claim_id UUID,
    applied_version_id UUID,
    FOREIGN KEY (applied_claim_id,applied_version_id) REFERENCES atlas_ledger.claim_application,
    CHECK ((applied_claim_id IS NULL)=(applied_version_id IS NULL)),
    CHECK (num_nonnulls(decision_id,retired_definition_id,applied_claim_id)=1),
    FOREIGN KEY (request_id,command) REFERENCES atlas_ledger.command_receipt (request_id,command)
);

CREATE FUNCTION atlas_ledger.has_open_claims(subject UUID, version UUID) RETURNS BOOLEAN LANGUAGE SQL AS $$
    WITH RECURSIVE ancestors(id) AS (
        SELECT id FROM atlas_ledger.source_version WHERE id=version
        UNION
        SELECT v.derived_from_version_id FROM atlas_ledger.source_version v JOIN ancestors a ON v.id=a.id
        WHERE v.derived_from_version_id IS NOT NULL
    )
    SELECT EXISTS (
        SELECT 1 FROM atlas_ledger.decision d
        JOIN atlas_ledger.exclusion_claim_decision c ON c.decision_id=d.id
        WHERE d.source_id=subject
            AND (d.source_version_id IS NULL OR d.source_version_id IN (SELECT id FROM ancestors)
                OR EXISTS (SELECT 1 FROM atlas_ledger.claim_application a
                    WHERE a.claim_id=d.id AND a.source_version_id=version))
            AND NOT EXISTS (SELECT 1 FROM atlas_ledger.claim_clearance_decision cleared
                WHERE cleared.claim_id=d.id AND cleared.source_version_id=version)
    )
$$;

CREATE FUNCTION atlas_ledger.check_transition_claims() RETURNS TRIGGER LANGUAGE plpgsql AS $$
BEGIN
    IF NEW.to_state='Admitted' AND atlas_ledger.has_open_claims(NEW.source_id,NEW.source_version_id) THEN
        RAISE EXCEPTION 'Admitted is blocked while a claim is open' USING ERRCODE='23514';
    END IF;
    RETURN NULL;
END;
$$;
CREATE CONSTRAINT TRIGGER transition_claims AFTER INSERT ON atlas_ledger.transition_decision
    DEFERRABLE INITIALLY DEFERRED FOR EACH ROW EXECUTE FUNCTION atlas_ledger.check_transition_claims();

CREATE FUNCTION atlas_ledger.check_selection_claims() RETURNS TRIGGER LANGUAGE plpgsql AS $$
BEGIN
    PERFORM 1 FROM atlas_ledger.authority_head WHERE singleton FOR UPDATE;
    IF atlas_ledger.has_open_claims(NEW.source_id,NEW.source_version_id) THEN
        RAISE EXCEPTION 'selection is blocked while a claim is open' USING ERRCODE='23514';
    END IF;
    RETURN NEW;
END;
$$;
CREATE TRIGGER selection_claims BEFORE INSERT ON atlas_ledger.source_selection
    FOR EACH ROW EXECUTE FUNCTION atlas_ledger.check_selection_claims();

CREATE FUNCTION atlas_ledger.check_claim_subject() RETURNS TRIGGER LANGUAGE plpgsql AS $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM atlas_ledger.decision d
        JOIN atlas_ledger.source_version v ON v.id=NEW.source_version_id AND v.source_id=d.source_id
        WHERE d.id=NEW.claim_id)
       OR (NEW.inherited_from_version_id IS NOT NULL AND NOT EXISTS (
            SELECT 1 FROM atlas_ledger.source_version original
            JOIN atlas_ledger.source_version replacement ON replacement.id=NEW.source_version_id
                AND replacement.source_id=original.source_id
            WHERE original.id=NEW.inherited_from_version_id)) THEN
        RAISE EXCEPTION 'claim application belongs to another source' USING ERRCODE='23514';
    END IF;
    RETURN NEW;
END;
$$;
CREATE TRIGGER claim_subject BEFORE INSERT ON atlas_ledger.claim_application
    FOR EACH ROW EXECUTE FUNCTION atlas_ledger.check_claim_subject();

CREATE FUNCTION atlas_ledger.check_decision_chain() RETURNS TRIGGER LANGUAGE plpgsql AS $$
BEGIN
    IF NEW.supersedes_id IS NOT NULL AND NOT EXISTS (SELECT 1 FROM atlas_ledger.decision d
        WHERE d.id=NEW.supersedes_id AND (d.kind,d.source_id,d.source_version_id)
            IS NOT DISTINCT FROM (NEW.kind,NEW.source_id,NEW.source_version_id)) THEN
        RAISE EXCEPTION 'decision supersedes a different subject or kind' USING ERRCODE='23514';
    END IF;
    RETURN NEW;
END;
$$;
CREATE TRIGGER decision_chain BEFORE INSERT ON atlas_ledger.decision
    FOR EACH ROW EXECUTE FUNCTION atlas_ledger.check_decision_chain();

-- A command's audit/result links are part of that same committed request fact.
CREATE CONSTRAINT TRIGGER seal_children AFTER INSERT ON atlas_ledger.command_receipt
    DEFERRABLE INITIALLY DEFERRED FOR EACH ROW EXECUTE FUNCTION atlas_ledger.seal_fact('request_id');
DO $$
DECLARE
    child TEXT;
BEGIN
    FOREACH child IN ARRAY ARRAY['command_event','start_work_result','register_output_result',
        'finish_stage_result','record_measurement_result','transition_source_result',
        'record_decision_result','seal_release_result','publish_release_result'] LOOP
        EXECUTE format('CREATE TRIGGER frozen_parent BEFORE INSERT ON atlas_ledger.%I '
            'FOR EACH ROW EXECUTE FUNCTION atlas_ledger.check_fact_child(''command_receipt'',''request_id'',''request_id'')',child);
    END LOOP;
END;
$$;

""",
    """
DO $$
DECLARE
    item RECORD;
BEGIN
    FOR item IN SELECT tablename FROM pg_tables WHERE schemaname='atlas_ledger'
        AND tablename NOT IN ('aggregate_head','authority_head')
    LOOP
        EXECUTE format('CREATE TRIGGER immutable_fact BEFORE UPDATE OR DELETE ON atlas_ledger.%I '
            'FOR EACH ROW EXECUTE FUNCTION atlas_ledger.reject_mutation()',item.tablename);
    END LOOP;
END;
$$;

""",
)


def upgrade(connection: Connection) -> None:
    for statement in STATEMENTS:
        connection.exec_driver_sql(statement)
