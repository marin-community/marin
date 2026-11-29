-- A current work token cannot relabel outputs of an older remote attempt.
-- Local/imported runs need no scheduler intent; dispatched runs retain its fence.
CREATE FUNCTION atlas_ledger.check_run_dispatch_fence() RETURNS TRIGGER LANGUAGE plpgsql AS $$
BEGIN
    IF EXISTS (SELECT 1 FROM atlas_ledger.dispatch_intent i WHERE i.run_id=NEW.run_id
        AND (i.work_item_id,i.fencing_token,i.owner) IS DISTINCT FROM
            (NEW.work_item_id,NEW.fencing_token,NEW.owner)) THEN
        RAISE EXCEPTION 'run belongs to another dispatch fence' USING ERRCODE='40001';
    END IF;
    RETURN NEW;
END;
$$;
CREATE TRIGGER run_dispatch_fence BEFORE INSERT ON atlas_ledger.output_registration
    FOR EACH ROW EXECUTE FUNCTION atlas_ledger.check_run_dispatch_fence();
CREATE TRIGGER run_dispatch_fence BEFORE INSERT ON atlas_ledger.stage_completion
    FOR EACH ROW EXECUTE FUNCTION atlas_ledger.check_run_dispatch_fence();
