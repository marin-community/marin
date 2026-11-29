CREATE TABLE atlas_ledger.output_role_requirement (
    definition_id UUID NOT NULL REFERENCES atlas_ledger.output_contract_definition,
    role TEXT NOT NULL CHECK (btrim(role)<>''),
    kind TEXT NOT NULL CHECK (kind IN ('artifact','evidence','measurement')),
    minimum_count INTEGER NOT NULL CHECK (minimum_count>=0),
    maximum_count INTEGER NOT NULL CHECK (maximum_count>=minimum_count),
    PRIMARY KEY (definition_id,role),
    CHECK (kind='artifact' OR maximum_count<=1)
);
CREATE TRIGGER frozen_parent BEFORE INSERT ON atlas_ledger.output_role_requirement
    FOR EACH ROW EXECUTE FUNCTION atlas_ledger.check_fact_child('definition','definition_id','id');
CREATE TRIGGER immutable_fact BEFORE UPDATE OR DELETE ON atlas_ledger.output_role_requirement
    FOR EACH ROW EXECUTE FUNCTION atlas_ledger.reject_mutation();

CREATE FUNCTION atlas_ledger.require_output_roles() RETURNS TRIGGER LANGUAGE plpgsql AS $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM atlas_ledger.output_role_requirement WHERE definition_id=NEW.definition_id) THEN
        RAISE EXCEPTION 'output contract must declare at least one role requirement' USING ERRCODE='23514';
    END IF;
    RETURN NULL;
END;
$$;
CREATE CONSTRAINT TRIGGER required_roles AFTER INSERT ON atlas_ledger.output_contract_definition
    DEFERRABLE INITIALLY DEFERRED FOR EACH ROW EXECUTE FUNCTION atlas_ledger.require_output_roles();

CREATE FUNCTION atlas_ledger.check_completion_roles() RETURNS TRIGGER LANGUAGE plpgsql AS $$
DECLARE contract UUID;
BEGIN
    SELECT output_contract_id INTO STRICT contract FROM atlas_ledger.run WHERE id=NEW.run_id;
    IF NOT EXISTS (SELECT 1 FROM atlas_ledger.output_role_requirement WHERE definition_id=contract) THEN
        RAISE EXCEPTION 'output contract must declare at least one role requirement' USING ERRCODE='23514';
    END IF;
    IF EXISTS (
        WITH requirements AS (
            SELECT * FROM atlas_ledger.output_role_requirement WHERE definition_id=contract
        ), outputs AS (
            SELECT role,'artifact' AS kind,count(*) AS amount FROM atlas_ledger.stage_output
                WHERE completion_id=NEW.id GROUP BY role
            UNION ALL
            SELECT role,CASE WHEN evidence_id IS NOT NULL THEN 'evidence' ELSE 'measurement' END,1
                FROM atlas_ledger.stage_evidence WHERE completion_id=NEW.id
        )
        SELECT 1 FROM requirements r FULL JOIN outputs o ON o.role=r.role AND o.kind=r.kind
            WHERE r.role IS NULL OR COALESCE(o.amount,0)<r.minimum_count OR o.amount>r.maximum_count
    ) THEN
        RAISE EXCEPTION 'stage output roles do not match the output contract' USING ERRCODE='23514';
    END IF;
    PERFORM h.aggregate_id FROM atlas_ledger.aggregate_head h
        JOIN atlas_ledger.output_registration o ON o.artifact_id=h.aggregate_id AND h.aggregate_type='artifact'
        JOIN atlas_ledger.stage_output s ON s.registration_id=o.id
        WHERE s.completion_id=NEW.id ORDER BY h.aggregate_id FOR UPDATE OF h;
    IF EXISTS (
        SELECT 1 FROM atlas_ledger.stage_output s
        JOIN atlas_ledger.output_registration o ON o.id=s.registration_id
        JOIN atlas_ledger.artifact a ON a.id=o.artifact_id
        LEFT JOIN atlas_ledger.aggregate_head h ON h.aggregate_type='artifact' AND h.aggregate_id=a.id
        WHERE s.completion_id=NEW.id AND (s.role<>o.role OR a.output_contract_id<>contract
            OR COALESCE(a.produced_by_run_id,a.imported_by_run_id)<>NEW.run_id
            OR h.state IS DISTINCT FROM 'verified' OR h.event_id IS DISTINCT FROM o.verification_event_id)
    ) THEN
        RAISE EXCEPTION 'stage output is mismatched or no longer verified' USING ERRCODE='23514';
    END IF;
    PERFORM atlas_ledger.check_stage_evidence(NEW.id,NEW.run_id);
    RETURN NULL;
END;
$$;
CREATE CONSTRAINT TRIGGER completion_output_contract AFTER INSERT ON atlas_ledger.stage_completion
    DEFERRABLE INITIALLY DEFERRED FOR EACH ROW EXECUTE FUNCTION atlas_ledger.check_completion_roles();
