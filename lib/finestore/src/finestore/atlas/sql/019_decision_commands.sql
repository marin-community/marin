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
