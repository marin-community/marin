-- Each possibly sent RPC has a durable reservation. Lease expiry is not metering.
CREATE TABLE atlas_ledger.dispatch_launch (
    id UUID PRIMARY KEY,
    request_id UUID NOT NULL REFERENCES atlas_ledger.dispatch_claim,
    generation BIGINT NOT NULL CHECK (generation>0),
    job_name TEXT NOT NULL,
    request_sha256 TEXT NOT NULL CHECK (request_sha256 ~ '^[0-9a-f]{64}$'),
    actor TEXT NOT NULL,
    additional_cost_microunits BIGINT NOT NULL CHECK (additional_cost_microunits>=0),
    additional_retries INTEGER NOT NULL CHECK (additional_retries>=0),
    at TIMESTAMPTZ NOT NULL DEFAULT atlas_ledger.dispatch_clock()
);
CREATE TRIGGER immutable_launch BEFORE UPDATE OR DELETE ON atlas_ledger.dispatch_launch
    FOR EACH ROW EXECUTE FUNCTION atlas_ledger.reject_mutation();
CREATE FUNCTION atlas_ledger.dispatch_cost_exposure(execution UUID) RETURNS NUMERIC LANGUAGE SQL STABLE AS $$
    SELECT COALESCE(sum(greatest(COALESCE(u.spent,0),
        CASE WHEN s.intent_id IS NULL THEN COALESCE(b.maximum_cost_microunits,0) ELSE 0 END)
        +COALESCE(l.reserved,0)),0) FROM atlas_ledger.run r
        LEFT JOIN atlas_ledger.budget_reservation b ON b.run_id=r.id
        LEFT JOIN atlas_ledger.budget_settlement s ON s.intent_id=b.intent_id
        LEFT JOIN (SELECT run_id,sum(cost_microunits) AS spent FROM atlas_ledger.run_usage GROUP BY run_id) u
            ON u.run_id=r.id
        LEFT JOIN (SELECT d.run_id,sum(x.additional_cost_microunits) AS reserved
            FROM atlas_ledger.dispatch_launch x JOIN atlas_ledger.dispatch_claim d ON d.request_id=x.request_id
            GROUP BY d.run_id) l ON l.run_id=r.id
        WHERE r.execution_id=execution
$$;
CREATE FUNCTION atlas_ledger.dispatch_retry_exposure(execution UUID) RETURNS BIGINT LANGUAGE SQL STABLE AS $$
    SELECT (SELECT count(*) FROM atlas_ledger.run WHERE execution_id=execution AND attempt>1)
        + COALESCE((SELECT sum(COALESCE(t.failure_attempts+t.preemption_attempts,
            d.failure_retries+d.preemption_retries)) FROM atlas_ledger.dispatch_intent i
            JOIN atlas_ledger.dispatch_descriptor d ON d.intent_id=i.id
            LEFT JOIN LATERAL (SELECT x.failure_attempts,x.preemption_attempts
                FROM atlas_ledger.dispatch_observation o
                JOIN atlas_ledger.dispatch_terminal_result x ON x.observation_id=o.id
                WHERE o.intent_id=i.id ORDER BY o.observed_at DESC,o.id DESC LIMIT 1) t ON TRUE
            WHERE i.execution_id=execution),0)
        + COALESCE((SELECT sum(l.additional_retries) FROM atlas_ledger.dispatch_launch l
            JOIN atlas_ledger.dispatch_claim c ON c.request_id=l.request_id WHERE c.execution_id=execution),0)
$$;
CREATE FUNCTION atlas_ledger.reserve_dispatch_launch() RETURNS TRIGGER LANGUAGE plpgsql AS $$
DECLARE
    held atlas_ledger.dispatch_claim%ROWTYPE;
    budget atlas_ledger.execution%ROWTYPE;
    descriptor atlas_ledger.dispatch_descriptor%ROWTYPE;
    previous BIGINT;
    maximum_cost BIGINT;
BEGIN
    PERFORM atlas_ledger.lock_dispatch_request(NEW.request_id);
    SELECT * INTO STRICT held FROM atlas_ledger.dispatch_claim WHERE request_id=NEW.request_id FOR UPDATE;
    SELECT * INTO STRICT budget FROM atlas_ledger.execution WHERE id=held.execution_id FOR NO KEY UPDATE;
    SELECT * INTO STRICT descriptor FROM atlas_ledger.dispatch_descriptor WHERE intent_id=NEW.request_id;
    IF held.state<>'SUBMITTED' OR held.start_deadline_at<=atlas_ledger.dispatch_clock()
       OR (NEW.generation,NEW.job_name,NEW.actor) IS DISTINCT FROM (held.generation,held.job_name,held.actor)
       OR NEW.request_sha256 IS DISTINCT FROM
            (SELECT request_sha256 FROM atlas_ledger.dispatch_intent WHERE id=NEW.request_id) THEN
        RAISE EXCEPTION 'launch no longer owns its submitted generation' USING ERRCODE='40001';
    END IF;
    SELECT maximum_cost_microunits INTO STRICT maximum_cost FROM atlas_ledger.budget_reservation WHERE intent_id=NEW.request_id;
    SELECT count(*) INTO previous FROM atlas_ledger.dispatch_launch WHERE request_id=NEW.request_id;
    NEW.additional_cost_microunits := CASE WHEN previous=0 THEN 0 ELSE maximum_cost END;
    NEW.additional_retries := CASE WHEN previous=0 THEN 0 ELSE 1+descriptor.failure_retries+descriptor.preemption_retries END;
    IF atlas_ledger.dispatch_cost_exposure(held.execution_id)+NEW.additional_cost_microunits>budget.cost_budget_microunits
       OR atlas_ledger.dispatch_retry_exposure(held.execution_id)+NEW.additional_retries>budget.retry_budget THEN
        RAISE EXCEPTION 'execution dispatch budget exhausted; unknown reservations retained' USING ERRCODE='23514';
    END IF;
    RETURN NEW;
END;
$$;
CREATE TRIGGER dispatch_launch_reservation BEFORE INSERT ON atlas_ledger.dispatch_launch
    FOR EACH ROW EXECUTE FUNCTION atlas_ledger.reserve_dispatch_launch();

CREATE OR REPLACE FUNCTION atlas_ledger.reserve_budget() RETURNS TRIGGER LANGUAGE plpgsql AS $$
DECLARE budget BIGINT;
BEGIN
    SELECT cost_budget_microunits INTO STRICT budget FROM atlas_ledger.execution
        WHERE id=NEW.execution_id FOR NO KEY UPDATE;
    IF EXISTS (SELECT 1 FROM atlas_ledger.run_usage WHERE run_id=NEW.run_id) THEN
        RAISE EXCEPTION 'reservation must precede usage' USING ERRCODE='23514';
    END IF;
    IF atlas_ledger.dispatch_cost_exposure(NEW.execution_id)+NEW.maximum_cost_microunits>budget THEN
        RAISE EXCEPTION 'execution cost budget exhausted' USING ERRCODE='23514';
    END IF;
    RETURN NEW;
END;
$$;
SELECT atlas_ledger.install_dispatch_write_guards();
