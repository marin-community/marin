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
