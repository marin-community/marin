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
