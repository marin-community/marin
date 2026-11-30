CREATE FUNCTION atlas_ledger.lock_dispatch_request(request UUID) RETURNS VOID LANGUAGE plpgsql AS $$
BEGIN
    PERFORM 1 FROM atlas_ledger.authority_head WHERE singleton FOR UPDATE;
    PERFORM h.aggregate_id FROM atlas_ledger.aggregate_head h
        JOIN atlas_ledger.dispatch_intent i ON i.work_item_id=h.aggregate_id
        WHERE i.id=request AND h.aggregate_type='work_item' FOR UPDATE OF h;
END;
$$;
CREATE FUNCTION atlas_ledger.expire_dispatch_claim(request UUID) RETURNS BOOLEAN LANGUAGE plpgsql AS $$
BEGIN
    PERFORM atlas_ledger.lock_dispatch_request(request);
    UPDATE atlas_ledger.dispatch_claim SET state='SUCCEEDED',reason_code='committed_completion'
        WHERE request_id=request AND state='RUNNING' AND
            atlas_ledger.dispatch_has_completion(request_id,claim_epoch,incarnation_id);
    IF FOUND THEN RETURN FALSE; END IF;
    UPDATE atlas_ledger.dispatch_claim SET state='FAILED',
        reason_code=CASE state WHEN 'SUBMITTED' THEN 'start_deadline_exceeded' ELSE 'lease_expired' END
        WHERE request_id=request AND (
            (state='SUBMITTED' AND start_deadline_at<=atlas_ledger.dispatch_clock())
            OR (state='RUNNING' AND lease_expires_at<=atlas_ledger.dispatch_clock()));
    RETURN FOUND;
END;
$$;
CREATE FUNCTION atlas_ledger.claim_dispatch(
    request UUID, expected_generation BIGINT, expected_job TEXT, incarnation UUID, principal TEXT
) RETURNS SETOF atlas_ledger.dispatch_claim LANGUAGE plpgsql AS $$
BEGIN
    PERFORM atlas_ledger.expire_dispatch_claim(request);
    RETURN QUERY UPDATE atlas_ledger.dispatch_claim SET state='RUNNING',claim_epoch=claim_epoch+1,
        incarnation_id=incarnation,
        lease_expires_at=atlas_ledger.dispatch_clock()+make_interval(secs=>atlas_ledger.dispatch_lease_seconds()),
        reason_code='claimed'
        WHERE request_id=request AND generation=expected_generation AND job_name=expected_job AND actor=principal
            AND state='SUBMITTED' AND incarnation_id IS NULL AND start_deadline_at>atlas_ledger.dispatch_clock()
        RETURNING *;
    IF FOUND THEN RETURN; END IF;
    -- A lost reply may replay the same process claim, never a different process.
    RETURN QUERY SELECT * FROM atlas_ledger.dispatch_claim
        WHERE request_id=request AND generation=expected_generation AND job_name=expected_job AND actor=principal
            AND state='RUNNING' AND incarnation_id=incarnation AND lease_expires_at>atlas_ledger.dispatch_clock();
END;
$$;
CREATE FUNCTION atlas_ledger.renew_dispatch_claim(
    request UUID, epoch BIGINT, incarnation UUID, principal TEXT
) RETURNS SETOF atlas_ledger.dispatch_claim LANGUAGE plpgsql AS $$
BEGIN
    PERFORM atlas_ledger.lock_dispatch_request(request);
    RETURN QUERY UPDATE atlas_ledger.dispatch_claim SET
        lease_expires_at=atlas_ledger.dispatch_clock()+make_interval(secs=>atlas_ledger.dispatch_lease_seconds()),
        reason_code='heartbeat'
        WHERE request_id=request AND claim_epoch=epoch AND incarnation_id=incarnation AND actor=principal
            AND state='RUNNING' AND lease_expires_at>atlas_ledger.dispatch_clock()
        RETURNING *;
END;
$$;
CREATE FUNCTION atlas_ledger.retry_dispatch_claim(request UUID, principal TEXT)
RETURNS SETOF atlas_ledger.dispatch_claim LANGUAGE plpgsql AS $$
BEGIN
    PERFORM atlas_ledger.expire_dispatch_claim(request);
    RETURN QUERY UPDATE atlas_ledger.dispatch_claim SET state='SUBMITTED',generation=generation+1,
        job_name=atlas_ledger.dispatch_generation_name(base_job_name,generation+1),incarnation_id=NULL,
        lease_expires_at=NULL,
        exit_code=NULL,
        start_deadline_at=atlas_ledger.dispatch_clock()+make_interval(secs=>atlas_ledger.dispatch_lease_seconds()),
        reason_code='retry_submitted'
        WHERE request_id=request AND state='FAILED' AND actor=principal RETURNING *;
END;
$$;
