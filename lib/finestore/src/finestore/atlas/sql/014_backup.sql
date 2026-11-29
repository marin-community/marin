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
