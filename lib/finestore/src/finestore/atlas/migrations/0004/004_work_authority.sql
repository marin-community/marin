ALTER TABLE atlas_ledger.transition ADD COLUMN dispatch_claim_event_id UUID
    REFERENCES atlas_ledger.dispatch_claim_event;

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
    reconciled := NEW.reconciliation_observation_id IS NOT NULL OR NEW.dispatch_claim_event_id IS NOT NULL;
    IF NEW.dispatch_claim_event_id IS NOT NULL THEN
        IF NEW.reconciliation_observation_id IS NOT NULL OR NEW.aggregate_type<>'work_item' OR NOT EXISTS (
            SELECT 1 FROM atlas_ledger.dispatch_claim_event e
            JOIN atlas_ledger.dispatch_claim d ON d.request_id=e.request_id
            JOIN atlas_ledger.dispatch_intent i ON i.id=d.request_id
            WHERE e.id=NEW.dispatch_claim_event_id AND d.event_id=e.id
                AND d.work_item_id=NEW.aggregate_id AND i.fencing_token=prior.fencing_token
                AND i.owner=prior.owner AND NEW.scheduler_job=e.job_name
                AND ((e.state='SUCCEEDED' AND NEW.event='completed')
                    OR (e.state='CANCELLED' AND NEW.event='cancelled'))
        ) THEN
            RAISE EXCEPTION 'work reconciliation requires current dispatch result' USING ERRCODE='23514';
        END IF;
    END IF;
    IF NEW.reconciliation_observation_id IS NOT NULL THEN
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
    IF NEW.event='claimed' AND EXISTS (
        SELECT 1 FROM atlas_ledger.dispatch_claim d WHERE d.work_item_id=NEW.aggregate_id
        AND ((d.state='RUNNING' AND d.lease_expires_at>atlas_ledger.dispatch_clock())
            OR (d.state='SUBMITTED' AND d.start_deadline_at>atlas_ledger.dispatch_clock()))
    ) THEN
        RAISE EXCEPTION 'dispatch claim still owns this work' USING ERRCODE='40001';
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

CREATE FUNCTION atlas_ledger.finish_dispatch_work() RETURNS TRIGGER LANGUAGE plpgsql AS $$
DECLARE held atlas_ledger.aggregate_head%ROWTYPE;
BEGIN
    IF NEW.state NOT IN ('SUCCEEDED','CANCELLED') THEN RETURN NULL; END IF;
    SELECT * INTO STRICT held FROM atlas_ledger.aggregate_head
        WHERE aggregate_type='work_item' AND aggregate_id=NEW.work_item_id FOR UPDATE;
    INSERT INTO atlas_ledger.transition
        (id,aggregate_type,aggregate_id,revision,expected_revision,previous_event_id,event,from_state,
         to_state,fencing_token,actor,reason,scheduler_job,dispatch_claim_event_id)
        VALUES (gen_random_uuid(),'work_item',NEW.work_item_id,held.revision+1,held.revision,held.event_id,
            CASE NEW.state WHEN 'SUCCEEDED' THEN 'completed' ELSE 'cancelled' END,held.state,
            CASE NEW.state WHEN 'SUCCEEDED' THEN 'completed' ELSE 'cancelled' END,held.fencing_token,
            NEW.actor,NEW.reason_code,NEW.job_name,NEW.event_id);
    RETURN NULL;
END;
$$;
CREATE TRIGGER z_dispatch_work_result AFTER UPDATE ON atlas_ledger.dispatch_claim
    FOR EACH ROW EXECUTE FUNCTION atlas_ledger.finish_dispatch_work();

CREATE OR REPLACE FUNCTION atlas_ledger.check_work_fence() RETURNS TRIGGER LANGUAGE plpgsql AS $$
DECLARE held atlas_ledger.aggregate_head%ROWTYPE; dispatch atlas_ledger.dispatch_claim%ROWTYPE;
BEGIN
    SELECT * INTO STRICT held FROM atlas_ledger.aggregate_head
        WHERE aggregate_type='work_item' AND aggregate_id=NEW.work_item_id FOR UPDATE;
    SELECT * INTO dispatch FROM atlas_ledger.dispatch_claim WHERE run_id=NEW.run_id;
    IF dispatch.request_id IS NOT NULL THEN
        PERFORM atlas_ledger.require_dispatch_fence(dispatch.request_id,
            nullif(current_setting('atlas.claim_epoch',TRUE),'')::bigint,
            nullif(current_setting('atlas.claim_incarnation',TRUE),'')::uuid,NEW.owner);
    END IF;
    IF held.owner IS DISTINCT FROM NEW.owner OR held.fencing_token<>NEW.fencing_token
       OR (dispatch.request_id IS NULL AND
           (held.lease_expires_at IS NULL OR held.lease_expires_at<clock_timestamp())) THEN
        RAISE EXCEPTION 'stale output or completion fence' USING ERRCODE='40001';
    END IF;
    RETURN NEW;
END;
$$;
