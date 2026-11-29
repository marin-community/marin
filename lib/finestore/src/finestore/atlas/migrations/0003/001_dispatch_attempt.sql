-- A committed marker precedes the one permitted external submission attempt.
-- Absence after this marker is ambiguous; it cannot authorize another submit.
CREATE TABLE atlas_ledger.dispatch_attempt (
    intent_id UUID PRIMARY KEY REFERENCES atlas_ledger.dispatch_intent,
    work_item_id UUID NOT NULL REFERENCES atlas_ledger.work_item,
    fencing_token BIGINT NOT NULL CHECK (fencing_token>0),
    owner TEXT NOT NULL CHECK (btrim(owner)<>''),
    at TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp()
);
CREATE TRIGGER attempt_fence BEFORE INSERT ON atlas_ledger.dispatch_attempt
    FOR EACH ROW EXECUTE FUNCTION atlas_ledger.check_work_fence();
CREATE FUNCTION atlas_ledger.check_attempt_subject() RETURNS TRIGGER LANGUAGE plpgsql AS $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM atlas_ledger.dispatch_intent i WHERE i.id=NEW.intent_id
        AND (i.work_item_id,i.fencing_token,i.owner)=(NEW.work_item_id,NEW.fencing_token,NEW.owner)) THEN
        RAISE EXCEPTION 'dispatch attempt subject differs from intent' USING ERRCODE='23514';
    END IF;
    IF EXISTS (SELECT 1 FROM atlas_ledger.dispatch_observation WHERE intent_id=NEW.intent_id
        AND outcome IN ('accepted','reconciled','terminal','rejected')) THEN
        RAISE EXCEPTION 'already observed dispatch cannot be submitted' USING ERRCODE='23514';
    END IF;
    RETURN NEW;
END;
$$;
CREATE TRIGGER attempt_subject BEFORE INSERT ON atlas_ledger.dispatch_attempt
    FOR EACH ROW EXECUTE FUNCTION atlas_ledger.check_attempt_subject();
CREATE TRIGGER immutable_fact BEFORE UPDATE OR DELETE ON atlas_ledger.dispatch_attempt
    FOR EACH ROW EXECUTE FUNCTION atlas_ledger.reject_mutation();
