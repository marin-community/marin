ALTER TABLE atlas_ledger.aggregate_head DROP CONSTRAINT aggregate_head_aggregate_type_check;
ALTER TABLE atlas_ledger.aggregate_head ADD CHECK (aggregate_type IN (
    'source_registration','source_lifecycle','source_version','execution','run','artifact',
    'work_item','release','measurement','evidence'
));
ALTER TABLE atlas_ledger.run_binding ADD COLUMN measurement_id UUID REFERENCES atlas_ledger.measurement;
ALTER TABLE atlas_ledger.run_binding ADD COLUMN evidence_id UUID REFERENCES atlas_ledger.evidence;
ALTER TABLE atlas_ledger.run_binding DROP CONSTRAINT run_binding_check;
ALTER TABLE atlas_ledger.run_binding ADD CHECK (
    num_nonnulls(source_version_id,population_id,artifact_id,definition_id,measurement_id,evidence_id)=1
);

CREATE FUNCTION atlas_ledger.check_stage_evidence(completion UUID, producer UUID)
RETURNS VOID LANGUAGE plpgsql AS $$
BEGIN
    PERFORM h.aggregate_id FROM atlas_ledger.aggregate_head h
        WHERE (h.aggregate_type='measurement' AND h.aggregate_id IN (
            SELECT measurement_id FROM atlas_ledger.stage_evidence WHERE completion_id=completion
        )) OR (h.aggregate_type='evidence' AND h.aggregate_id IN (
            SELECT evidence_id FROM atlas_ledger.stage_evidence WHERE completion_id=completion
        )) ORDER BY h.aggregate_type,h.aggregate_id FOR UPDATE;
    IF EXISTS (
        SELECT 1 FROM atlas_ledger.stage_evidence s
        JOIN atlas_ledger.measurement m ON m.id=s.measurement_id
        LEFT JOIN atlas_ledger.aggregate_head h ON h.aggregate_type='measurement' AND h.aggregate_id=m.id
        WHERE s.completion_id=completion AND (
            NOT m.verified OR m.outcome<>'measured' OR h.state IS DISTINCT FROM 'verified'
            OR h.event_id IS DISTINCT FROM m.verification_event_id
            OR (m.run_id<>producer AND NOT EXISTS (
                SELECT 1 FROM atlas_ledger.run_binding b WHERE b.run_id=producer AND b.measurement_id=m.id))
            OR (EXISTS (SELECT 1 FROM atlas_ledger.measurement n
                JOIN atlas_ledger.aggregate_head nh ON nh.aggregate_type='measurement' AND nh.aggregate_id=n.id
                WHERE n.supersedes_id=m.id AND n.verified AND n.outcome='measured' AND nh.state='verified') AND NOT EXISTS (
                SELECT 1 FROM atlas_ledger.run_binding b WHERE b.run_id=producer AND b.measurement_id=m.id))
        )
    ) OR EXISTS (
        SELECT 1 FROM atlas_ledger.stage_evidence s
        JOIN atlas_ledger.evidence e ON e.id=s.evidence_id
        LEFT JOIN atlas_ledger.aggregate_head h ON h.aggregate_type='evidence' AND h.aggregate_id=e.id
        LEFT JOIN atlas_ledger.receipt_evidence r ON r.evidence_id=e.id
        WHERE s.completion_id=completion AND (
            h.state IS DISTINCT FROM 'verified' OR (e.kind='receipt' AND NOT r.verified)
            OR (e.run_id<>producer AND NOT EXISTS (
                SELECT 1 FROM atlas_ledger.run_binding b WHERE b.run_id=producer AND b.evidence_id=e.id))
        )
    ) THEN
        RAISE EXCEPTION 'stage evidence must be verified and produced by this run or bound as input' USING ERRCODE='23514';
    END IF;
END;
$$;

-- Commands lock authority before resource heads; invalidation follows that order.
CREATE FUNCTION atlas_ledger.lock_invalidation_authority() RETURNS TRIGGER LANGUAGE plpgsql AS $$
BEGIN
    PERFORM 1 FROM atlas_ledger.authority_head WHERE singleton FOR UPDATE;
    RETURN NEW;
END;
$$;
CREATE TRIGGER a_invalidation_lock BEFORE INSERT ON atlas_ledger.transition
    FOR EACH ROW WHEN (NEW.event='invalidated') EXECUTE FUNCTION atlas_ledger.lock_invalidation_authority();

CREATE FUNCTION atlas_ledger.require_terminal_result() RETURNS TRIGGER LANGUAGE plpgsql AS $$
BEGIN
    IF NEW.outcome IN ('terminal','rejected') AND NOT EXISTS (
        SELECT 1 FROM atlas_ledger.dispatch_terminal_result WHERE observation_id=NEW.id
    ) THEN
        RAISE EXCEPTION 'terminal observation requires a typed terminal result' USING ERRCODE='23514';
    END IF;
    RETURN NULL;
END;
$$;
CREATE CONSTRAINT TRIGGER terminal_result AFTER INSERT ON atlas_ledger.dispatch_observation
    DEFERRABLE INITIALLY DEFERRED FOR EACH ROW EXECUTE FUNCTION atlas_ledger.require_terminal_result();

CREATE FUNCTION atlas_ledger.check_terminal_parent() RETURNS TRIGGER LANGUAGE plpgsql AS $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM atlas_ledger.dispatch_observation
        WHERE id=NEW.observation_id AND outcome IN ('terminal','rejected')) THEN
        RAISE EXCEPTION 'terminal result requires a terminal observation' USING ERRCODE='23514';
    END IF;
    RETURN NULL;
END;
$$;
CREATE CONSTRAINT TRIGGER terminal_parent AFTER INSERT ON atlas_ledger.dispatch_terminal_result
    DEFERRABLE INITIALLY DEFERRED FOR EACH ROW EXECUTE FUNCTION atlas_ledger.check_terminal_parent();
