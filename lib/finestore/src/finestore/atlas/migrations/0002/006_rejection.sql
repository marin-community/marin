CREATE TABLE atlas_ledger.dispatch_rejection (
    observation_id UUID PRIMARY KEY REFERENCES atlas_ledger.dispatch_terminal_result,
    provider TEXT NOT NULL CHECK (btrim(provider)<>''),
    external_receipt_id TEXT NOT NULL CHECK (btrim(external_receipt_id)<>''),
    provider_observed_at TIMESTAMPTZ NOT NULL,
    reason_code TEXT NOT NULL CHECK (reason_code ~ '^[A-Za-z0-9_]+$'),
    recorded_by TEXT NOT NULL CHECK (btrim(recorded_by)<>''),
    UNIQUE (provider,external_receipt_id)
);
CREATE TABLE atlas_ledger.known_zero_usage (
    usage_id UUID PRIMARY KEY REFERENCES atlas_ledger.run_usage,
    rejection_observation_id UUID NOT NULL UNIQUE REFERENCES atlas_ledger.dispatch_rejection
);

-- Serialize direct observation writes as well as the reconciler's write path.
CREATE FUNCTION atlas_ledger.lock_dispatch_observation() RETURNS TRIGGER LANGUAGE plpgsql AS $$
BEGIN
    -- Match the reconciler's work-head then intent lock order.
    PERFORM h.aggregate_id FROM atlas_ledger.aggregate_head h
        JOIN atlas_ledger.dispatch_intent i ON i.work_item_id=h.aggregate_id
        WHERE i.id=NEW.intent_id AND h.aggregate_type='work_item' FOR UPDATE OF h;
    PERFORM 1 FROM atlas_ledger.dispatch_intent WHERE id=NEW.intent_id FOR NO KEY UPDATE;
    IF NEW.outcome='rejected' AND (
        EXISTS (SELECT 1 FROM atlas_ledger.dispatch_observation prior
            WHERE prior.intent_id=NEW.intent_id AND prior.outcome IN ('accepted','reconciled','terminal','rejected'))
        OR EXISTS (SELECT 1 FROM atlas_ledger.run_usage u JOIN atlas_ledger.dispatch_intent i ON i.run_id=u.run_id
            WHERE i.id=NEW.intent_id)
    ) THEN
        RAISE EXCEPTION 'pre-start rejection cannot follow acceptance, terminal history, rejection or usage' USING ERRCODE='23514';
    END IF;
    RETURN NEW;
END;
$$;
CREATE TRIGGER a_dispatch_observation_lock BEFORE INSERT ON atlas_ledger.dispatch_observation
    FOR EACH ROW EXECUTE FUNCTION atlas_ledger.lock_dispatch_observation();

CREATE FUNCTION atlas_ledger.check_prestart_rejection() RETURNS TRIGGER LANGUAGE plpgsql AS $$
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM atlas_ledger.dispatch_observation o JOIN atlas_ledger.dispatch_terminal_result t
            ON t.observation_id=o.id JOIN atlas_ledger.dispatch_intent i ON i.id=o.intent_id
        JOIN atlas_ledger.dispatch_rejection r ON r.observation_id=o.id
        JOIN atlas_ledger.known_zero_usage z ON z.rejection_observation_id=o.id
        JOIN atlas_ledger.run_usage u ON u.id=z.usage_id AND u.run_id=i.run_id
        JOIN atlas_ledger.metering_completion c ON c.terminal_observation_id=o.id AND c.run_id=i.run_id
        JOIN atlas_ledger.budget_settlement s ON s.metering_completion_id=c.id AND s.intent_id=i.id
        WHERE o.id=NEW.id AND t.outcome='failed' AND t.cost_microunits=0
            AND t.failure_attempts=0 AND t.preemption_attempts=0
            AND (u.chip_milliseconds,u.input_tokens,u.output_tokens,u.cost_microunits)=(0,0,0,0)
            AND c.actual_cost_microunits=0 AND c.usage_event_count=1
            AND (c.provider,c.external_receipt_id,c.provider_completed_at)
                =(r.provider,r.external_receipt_id,r.provider_observed_at)
    ) OR EXISTS (
        SELECT 1 FROM atlas_ledger.dispatch_observation prior
        WHERE prior.intent_id=NEW.intent_id AND prior.id<>NEW.id
            AND prior.outcome IN ('accepted','reconciled','terminal','rejected')
    ) OR EXISTS (
        SELECT 1 FROM atlas_ledger.run_usage u JOIN atlas_ledger.dispatch_intent i ON i.run_id=u.run_id
        WHERE i.id=NEW.intent_id AND NOT EXISTS (SELECT 1 FROM atlas_ledger.known_zero_usage z
            WHERE z.rejection_observation_id=NEW.id AND z.usage_id=u.id)
    ) THEN
        RAISE EXCEPTION 'pre-start rejection requires typed known-zero usage and cannot follow acceptance, terminal history, rejection or other usage' USING ERRCODE='23514';
    END IF;
    RETURN NULL;
END;
$$;
CREATE CONSTRAINT TRIGGER prestart_rejection AFTER INSERT ON atlas_ledger.dispatch_observation
    DEFERRABLE INITIALLY DEFERRED FOR EACH ROW WHEN (NEW.outcome='rejected')
    EXECUTE FUNCTION atlas_ledger.check_prestart_rejection();

CREATE FUNCTION atlas_ledger.check_known_zero_usage() RETURNS TRIGGER LANGUAGE plpgsql AS $$
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM atlas_ledger.run_usage u JOIN atlas_ledger.dispatch_observation o
            ON o.id=NEW.rejection_observation_id AND o.outcome='rejected'
        JOIN atlas_ledger.dispatch_intent i ON i.id=o.intent_id AND i.run_id=u.run_id
        WHERE u.id=NEW.usage_id AND (u.chip_milliseconds,u.input_tokens,u.output_tokens,u.cost_microunits)=(0,0,0,0)
    ) THEN
        RAISE EXCEPTION 'known-zero usage must cite pre-start rejection for the same run' USING ERRCODE='23514';
    END IF;
    RETURN NULL;
END;
$$;
CREATE CONSTRAINT TRIGGER known_zero_subject AFTER INSERT ON atlas_ledger.known_zero_usage
    DEFERRABLE INITIALLY DEFERRED FOR EACH ROW EXECUTE FUNCTION atlas_ledger.check_known_zero_usage();
CREATE TRIGGER immutable_fact BEFORE UPDATE OR DELETE ON atlas_ledger.dispatch_rejection
    FOR EACH ROW EXECUTE FUNCTION atlas_ledger.reject_mutation();
CREATE TRIGGER immutable_fact BEFORE UPDATE OR DELETE ON atlas_ledger.known_zero_usage
    FOR EACH ROW EXECUTE FUNCTION atlas_ledger.reject_mutation();

-- A definitive rejected dispatch is terminal without a started scheduler job.
CREATE OR REPLACE FUNCTION atlas_ledger.advance_head() RETURNS TRIGGER LANGUAGE plpgsql AS $$
DECLARE
    prior atlas_ledger.aggregate_head%ROWTYPE;
    reconciled BOOLEAN;
BEGIN
    SELECT * INTO STRICT prior FROM atlas_ledger.aggregate_head
        WHERE aggregate_type=NEW.aggregate_type AND aggregate_id=NEW.aggregate_id FOR UPDATE;
    IF prior.revision<>NEW.expected_revision OR prior.state<>NEW.from_state
       OR prior.event_id IS DISTINCT FROM NEW.previous_event_id THEN
        RAISE EXCEPTION 'stale aggregate revision' USING ERRCODE='40001';
    END IF;
    IF prior.state IN ('completed','failed','cancelled','budget_exhausted','published','invalidated') THEN
        RAISE EXCEPTION 'terminal aggregate cannot transition' USING ERRCODE='23514';
    END IF;
    IF NEW.event IN ('completed','failed','cancelled','budget_exhausted','published','invalidated')
       AND NEW.to_state<>NEW.event THEN
        RAISE EXCEPTION 'terminal state must match typed event' USING ERRCODE='23514';
    END IF;
    IF NEW.aggregate_type='work_item' AND NEW.to_state<>NEW.event THEN
        RAISE EXCEPTION 'work state must match typed event' USING ERRCODE='23514';
    END IF;
    reconciled := NEW.reconciliation_observation_id IS NOT NULL;
    IF reconciled THEN
        IF NEW.aggregate_type<>'work_item' OR NEW.event NOT IN ('failed','completed','cancelled','budget_exhausted')
           OR NOT EXISTS (
            SELECT 1 FROM atlas_ledger.dispatch_terminal_result t
            JOIN atlas_ledger.dispatch_observation o ON o.id=t.observation_id AND o.outcome IN ('terminal','rejected')
            JOIN atlas_ledger.dispatch_intent i ON i.id=o.intent_id
            WHERE t.observation_id=NEW.reconciliation_observation_id
                AND i.work_item_id=NEW.aggregate_id AND i.fencing_token=prior.fencing_token
                AND o.scheduler_job=NEW.scheduler_job
                AND (t.outcome<>'succeeded' OR EXISTS (
                    SELECT 1 FROM atlas_ledger.stage_completion c WHERE c.run_id=i.run_id
                        AND c.work_item_id=i.work_item_id AND c.fencing_token=i.fencing_token))
                AND NEW.event=(CASE t.outcome WHEN 'succeeded' THEN 'completed'
                    WHEN 'exhausted' THEN 'budget_exhausted' WHEN 'cancelled' THEN 'cancelled' ELSE 'failed' END)
           ) THEN
            RAISE EXCEPTION 'reconciliation must cite matching terminal dispatch' USING ERRCODE='23514';
        END IF;
    END IF;
    IF NEW.event='claimed' THEN
        IF NEW.owner IS NULL OR NEW.actor IS DISTINCT FROM NEW.owner
           OR NEW.fencing_token<=prior.fencing_token
           OR (prior.owner IS NOT NULL AND prior.lease_expires_at>clock_timestamp()) THEN
            RAISE EXCEPTION 'claim is stale or already held' USING ERRCODE='40001';
        END IF;
    ELSIF NEW.fencing_token<>prior.fencing_token THEN
        RAISE EXCEPTION 'stale fencing token' USING ERRCODE='40001';
    ELSIF prior.owner IS NOT NULL AND NOT reconciled THEN
        IF NEW.actor<>prior.owner OR prior.lease_expires_at<clock_timestamp() THEN
            RAISE EXCEPTION 'lease owner is stale or expired' USING ERRCODE='40001';
        END IF;
        IF NEW.event NOT IN ('released','completed','failed','cancelled','budget_exhausted')
           AND (NEW.owner IS DISTINCT FROM prior.owner OR NEW.lease_expires_at IS NULL) THEN
            RAISE EXCEPTION 'event cannot transfer lease owner' USING ERRCODE='40001';
        END IF;
    ELSIF prior.owner IS NULL AND NEW.aggregate_type='work_item' AND NOT reconciled
          AND NEW.event<>'created' THEN
        RAISE EXCEPTION 'work event requires an active lease or reconciliation' USING ERRCODE='40001';
    ELSIF prior.owner IS NULL AND NEW.owner IS NOT NULL THEN
        RAISE EXCEPTION 'only claim can establish lease' USING ERRCODE='23514';
    END IF;
    IF NEW.event IN ('released','completed','failed','cancelled','budget_exhausted')
       AND (NEW.owner IS NOT NULL OR NEW.lease_expires_at IS NOT NULL) THEN
        RAISE EXCEPTION 'terminal event must release lease' USING ERRCODE='23514';
    END IF;
    UPDATE atlas_ledger.aggregate_head SET
        revision=NEW.revision,event_id=NEW.id,state=NEW.to_state,
        fencing_token=NEW.fencing_token,owner=NEW.owner,lease_expires_at=NEW.lease_expires_at
        WHERE aggregate_type=NEW.aggregate_type AND aggregate_id=NEW.aggregate_id;
    RETURN NEW;
END;
$$;
