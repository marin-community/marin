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
