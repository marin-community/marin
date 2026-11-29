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
