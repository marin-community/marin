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
