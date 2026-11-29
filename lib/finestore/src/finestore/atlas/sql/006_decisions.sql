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
