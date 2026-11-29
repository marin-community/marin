-- Commands and root startup pull these facts; no controller hook or observer process.
ALTER TABLE atlas_ledger.dispatch_intent ADD COLUMN work_item_id UUID NOT NULL REFERENCES atlas_ledger.work_item;
ALTER TABLE atlas_ledger.dispatch_intent ADD COLUMN owner TEXT NOT NULL CHECK (btrim(owner)<>'');
CREATE TRIGGER dispatch_fence BEFORE INSERT ON atlas_ledger.dispatch_intent
    FOR EACH ROW EXECUTE FUNCTION atlas_ledger.check_work_fence();
ALTER TABLE atlas_ledger.dispatch_intent ADD COLUMN fencing_token BIGINT NOT NULL CHECK (fencing_token>0);
ALTER TABLE atlas_ledger.dispatch_intent ADD FOREIGN KEY (run_id,work_item_id)
    REFERENCES atlas_ledger.run (id,work_item_id);
CREATE TABLE atlas_ledger.dispatch_terminal_result (
    observation_id UUID PRIMARY KEY REFERENCES atlas_ledger.dispatch_observation,
    outcome TEXT NOT NULL CHECK (outcome IN ('succeeded','failed','exhausted','cancelled')),
    error_class TEXT CHECK (error_class IN ('data','policy','infra','integration')),
    reason_code TEXT NOT NULL CHECK (btrim(reason_code)<>''),
    failure_attempts INTEGER NOT NULL CHECK (failure_attempts>=0),
    preemption_attempts INTEGER NOT NULL CHECK (preemption_attempts>=0),
    cost_microunits BIGINT NOT NULL CHECK (cost_microunits>=0),
    CHECK (outcome='succeeded' OR error_class IS NOT NULL)
);
ALTER TABLE atlas_ledger.transition ADD COLUMN reconciliation_observation_id UUID
    REFERENCES atlas_ledger.dispatch_terminal_result;

CREATE FUNCTION atlas_ledger.advance_head() RETURNS TRIGGER LANGUAGE plpgsql AS $$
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
            JOIN atlas_ledger.dispatch_observation o ON o.id=t.observation_id AND o.outcome='terminal'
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

CREATE TRIGGER transition_head BEFORE INSERT ON atlas_ledger.transition
    FOR EACH ROW EXECUTE FUNCTION atlas_ledger.advance_head();
