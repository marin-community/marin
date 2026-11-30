CREATE FUNCTION atlas_ledger.complete_dispatch_claim(request UUID, epoch BIGINT, incarnation UUID, principal TEXT)
RETURNS BOOLEAN LANGUAGE plpgsql AS $$
BEGIN
    PERFORM atlas_ledger.lock_dispatch_request(request);
    UPDATE atlas_ledger.dispatch_claim SET state='SUCCEEDED',reason_code='committed_completion'
        WHERE request_id=request AND state='RUNNING' AND claim_epoch=epoch
            AND incarnation_id=incarnation AND actor=principal
            AND atlas_ledger.dispatch_has_completion(request_id,claim_epoch,incarnation_id);
    IF FOUND THEN RETURN TRUE; END IF;
    RETURN EXISTS (SELECT 1 FROM atlas_ledger.dispatch_claim WHERE request_id=request AND state='SUCCEEDED'
        AND claim_epoch=epoch AND incarnation_id=incarnation AND actor=principal);
END;
$$;
CREATE FUNCTION atlas_ledger.fail_dispatch_claim(
    request UUID, epoch BIGINT, incarnation UUID, principal TEXT, child_exit_code INTEGER
) RETURNS BOOLEAN LANGUAGE plpgsql AS $$
BEGIN
    PERFORM atlas_ledger.require_dispatch_fence(request,epoch,incarnation,principal);
    IF child_exit_code=0 OR child_exit_code IS NULL THEN
        RAISE EXCEPTION 'failure requires an observed nonzero child exit' USING ERRCODE='23514';
    END IF;
    IF atlas_ledger.dispatch_has_completion(request,epoch,incarnation) THEN
        RAISE EXCEPTION 'committed completion must be reconciled as success' USING ERRCODE='23514';
    END IF;
    UPDATE atlas_ledger.dispatch_claim SET state='FAILED',reason_code='child_exit_nonzero',exit_code=child_exit_code
        WHERE request_id=request AND state='RUNNING' AND claim_epoch=epoch AND incarnation_id=incarnation AND actor=principal;
    RETURN FOUND;
END;
$$;
