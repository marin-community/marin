ALTER TABLE atlas_ledger.run ADD UNIQUE (id,execution_id);
ALTER TABLE atlas_ledger.work_item ADD UNIQUE (id,execution_id);
ALTER TABLE atlas_ledger.run ADD FOREIGN KEY (work_item_id,execution_id)
    REFERENCES atlas_ledger.work_item (id,execution_id);
ALTER TABLE atlas_ledger.dispatch_intent ADD FOREIGN KEY (run_id,execution_id)
    REFERENCES atlas_ledger.run (id,execution_id);
ALTER TABLE atlas_ledger.dispatch_terminal_result ALTER COLUMN cost_microunits DROP NOT NULL;
CREATE TABLE atlas_ledger.budget_reservation (
    intent_id UUID PRIMARY KEY REFERENCES atlas_ledger.dispatch_intent DEFERRABLE INITIALLY DEFERRED,
    execution_id UUID NOT NULL REFERENCES atlas_ledger.execution,
    run_id UUID NOT NULL UNIQUE,
    work_item_id UUID NOT NULL,
    fencing_token BIGINT NOT NULL CHECK (fencing_token>0),
    owner TEXT NOT NULL CHECK (btrim(owner)<>''),
    maximum_cost_microunits BIGINT NOT NULL CHECK (maximum_cost_microunits>=0),
    reserved_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (run_id,execution_id) REFERENCES atlas_ledger.run (id,execution_id),
    FOREIGN KEY (run_id,work_item_id) REFERENCES atlas_ledger.run (id,work_item_id)
);
ALTER TABLE atlas_ledger.budget_reservation ADD UNIQUE (intent_id,run_id);
ALTER TABLE atlas_ledger.run_usage ADD UNIQUE (id,run_id);
CREATE TABLE atlas_ledger.metering_completion (
    id UUID PRIMARY KEY,
    contract_version INTEGER NOT NULL CHECK (contract_version=1),
    intent_id UUID NOT NULL UNIQUE,
    run_id UUID NOT NULL,
    terminal_observation_id UUID NOT NULL UNIQUE REFERENCES atlas_ledger.dispatch_terminal_result,
    provider TEXT NOT NULL CHECK (btrim(provider)<>''),
    external_receipt_id TEXT NOT NULL CHECK (btrim(external_receipt_id)<>''),
    actual_cost_microunits BIGINT NOT NULL CHECK (actual_cost_microunits>=0),
    usage_event_count BIGINT NOT NULL CHECK (usage_event_count>0),
    provider_completed_at TIMESTAMPTZ NOT NULL,
    recorded_by TEXT NOT NULL CHECK (btrim(recorded_by)<>''),
    recorded_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE (id,run_id),
    UNIQUE (provider,external_receipt_id),
    FOREIGN KEY (intent_id,run_id) REFERENCES atlas_ledger.budget_reservation (intent_id,run_id)
);
CREATE TABLE atlas_ledger.metering_completion_usage (
    completion_id UUID NOT NULL,
    usage_id UUID NOT NULL UNIQUE,
    run_id UUID NOT NULL,
    PRIMARY KEY (completion_id,usage_id),
    FOREIGN KEY (completion_id,run_id) REFERENCES atlas_ledger.metering_completion (id,run_id),
    FOREIGN KEY (usage_id,run_id) REFERENCES atlas_ledger.run_usage (id,run_id)
);
CREATE TABLE atlas_ledger.budget_settlement (
    intent_id UUID PRIMARY KEY REFERENCES atlas_ledger.budget_reservation,
    metering_completion_id UUID NOT NULL UNIQUE REFERENCES atlas_ledger.metering_completion,
    terminal_observation_id UUID NOT NULL UNIQUE REFERENCES atlas_ledger.dispatch_terminal_result,
    actual_cost_microunits BIGINT NOT NULL CHECK (actual_cost_microunits>=0),
    actor TEXT NOT NULL CHECK (btrim(actor)<>''),
    settled_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE atlas_ledger.budget_adjustment (
    usage_id UUID PRIMARY KEY REFERENCES atlas_ledger.run_usage,
    intent_id UUID NOT NULL REFERENCES atlas_ledger.budget_settlement,
    recorded_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE TRIGGER a_reservation_fence BEFORE INSERT ON atlas_ledger.budget_reservation
    FOR EACH ROW EXECUTE FUNCTION atlas_ledger.check_work_fence();

CREATE FUNCTION atlas_ledger.reserve_budget() RETURNS TRIGGER LANGUAGE plpgsql AS $$
DECLARE
    budget BIGINT;
    committed NUMERIC;
BEGIN
    SELECT cost_budget_microunits INTO STRICT budget FROM atlas_ledger.execution
        WHERE id=NEW.execution_id FOR NO KEY UPDATE;
    IF EXISTS (SELECT 1 FROM atlas_ledger.run_usage WHERE run_id=NEW.run_id) THEN
        RAISE EXCEPTION 'reservation must precede usage' USING ERRCODE='23514';
    END IF;
    SELECT COALESCE(sum(greatest(COALESCE(u.spent,0),
        CASE WHEN s.intent_id IS NULL THEN COALESCE(b.maximum_cost_microunits,0) ELSE 0 END)),0)
        INTO committed FROM atlas_ledger.run r
        LEFT JOIN atlas_ledger.budget_reservation b ON b.run_id=r.id
        LEFT JOIN atlas_ledger.budget_settlement s ON s.intent_id=b.intent_id
        LEFT JOIN (SELECT run_id,sum(cost_microunits) AS spent FROM atlas_ledger.run_usage GROUP BY run_id) u
            ON u.run_id=r.id
        WHERE r.execution_id=NEW.execution_id;
    IF committed+NEW.maximum_cost_microunits>budget THEN
        RAISE EXCEPTION 'execution cost budget exhausted' USING ERRCODE='23514';
    END IF;
    RETURN NEW;
END;
$$;
CREATE TRIGGER budget_capacity BEFORE INSERT ON atlas_ledger.budget_reservation
    FOR EACH ROW EXECUTE FUNCTION atlas_ledger.reserve_budget();

CREATE FUNCTION atlas_ledger.lock_usage_budget() RETURNS TRIGGER LANGUAGE plpgsql AS $$
DECLARE usage_execution_id UUID;
BEGIN
    SELECT execution_id INTO STRICT usage_execution_id FROM atlas_ledger.run WHERE id=NEW.run_id;
    PERFORM 1 FROM atlas_ledger.execution e WHERE e.id=usage_execution_id FOR NO KEY UPDATE;
    RETURN NEW;
END;
$$;
CREATE TRIGGER usage_budget_lock BEFORE INSERT ON atlas_ledger.run_usage
    FOR EACH ROW EXECUTE FUNCTION atlas_ledger.lock_usage_budget();

CREATE FUNCTION atlas_ledger.note_budget_adjustment() RETURNS TRIGGER LANGUAGE plpgsql AS $$
BEGIN
    INSERT INTO atlas_ledger.budget_adjustment (usage_id,intent_id)
        SELECT NEW.id,s.intent_id FROM atlas_ledger.budget_settlement s
        JOIN atlas_ledger.budget_reservation r ON r.intent_id=s.intent_id WHERE r.run_id=NEW.run_id;
    RETURN NEW;
END;
$$;
CREATE TRIGGER late_metering AFTER INSERT ON atlas_ledger.run_usage
    FOR EACH ROW EXECUTE FUNCTION atlas_ledger.note_budget_adjustment();

CREATE FUNCTION atlas_ledger.settle_budget() RETURNS TRIGGER LANGUAGE plpgsql AS $$
DECLARE
    reservation atlas_ledger.budget_reservation%ROWTYPE;
BEGIN
    SELECT * INTO STRICT reservation FROM atlas_ledger.budget_reservation WHERE intent_id=NEW.intent_id;
    PERFORM 1 FROM atlas_ledger.execution WHERE id=reservation.execution_id FOR NO KEY UPDATE;
    IF NOT EXISTS (
        SELECT 1 FROM atlas_ledger.metering_completion c
        WHERE c.id=NEW.metering_completion_id AND c.intent_id=NEW.intent_id AND c.run_id=reservation.run_id
            AND c.terminal_observation_id=NEW.terminal_observation_id
            AND c.actual_cost_microunits=NEW.actual_cost_microunits
    ) THEN
        RAISE EXCEPTION 'settlement requires matching metering completion receipt' USING ERRCODE='23514';
    END IF;
    RETURN NEW;
END;
$$;
CREATE TRIGGER final_usage BEFORE INSERT ON atlas_ledger.budget_settlement
    FOR EACH ROW EXECUTE FUNCTION atlas_ledger.settle_budget();

CREATE FUNCTION atlas_ledger.check_dispatch_contract() RETURNS TRIGGER LANGUAGE plpgsql AS $$
DECLARE
    descriptor atlas_ledger.dispatch_descriptor%ROWTYPE;
    arguments BIGINT;
    last_ordinal BIGINT;
    secret_count BIGINT;
    last_secret_ordinal BIGINT;
BEGIN
    SELECT * INTO STRICT descriptor FROM atlas_ledger.dispatch_descriptor WHERE intent_id=NEW.id;
    PERFORM h.aggregate_id FROM atlas_ledger.aggregate_head h
        WHERE h.aggregate_type='artifact' AND h.aggregate_id=descriptor.workspace_artifact_id FOR UPDATE;
    IF NOT EXISTS (
        SELECT 1 FROM atlas_ledger.artifact a JOIN atlas_ledger.aggregate_head h
            ON h.aggregate_type='artifact' AND h.aggregate_id=a.id
        WHERE a.id=descriptor.workspace_artifact_id AND a.kind='workspace' AND h.state='verified'
    ) THEN
        RAISE EXCEPTION 'dispatch requires a verified workspace artifact' USING ERRCODE='23514';
    END IF;
    SELECT count(*),max(ordinal) INTO arguments,last_ordinal
        FROM atlas_ledger.dispatch_argument WHERE intent_id=NEW.id;
    SELECT count(*),max(ordinal) INTO secret_count,last_secret_ordinal
        FROM atlas_ledger.dispatch_secret_reference WHERE intent_id=NEW.id;
    IF secret_count>0 AND last_secret_ordinal<>secret_count-1 THEN
        RAISE EXCEPTION 'dispatch secret ordinals must be contiguous from zero' USING ERRCODE='23514';
    END IF;
    IF arguments=0 OR last_ordinal<>arguments-1 OR NOT EXISTS (
        SELECT 1 FROM atlas_ledger.dispatch_argument WHERE intent_id=NEW.id AND ordinal=0 AND btrim(argument)<>''
    ) OR NOT EXISTS (
        SELECT 1 FROM atlas_ledger.budget_reservation b WHERE b.intent_id=NEW.id
            AND (b.execution_id,b.run_id,b.work_item_id,b.fencing_token,b.owner)
            =(NEW.execution_id,NEW.run_id,NEW.work_item_id,NEW.fencing_token,NEW.owner)
    ) THEN
        RAISE EXCEPTION 'dispatch requires exact argv and a matching budget reservation' USING ERRCODE='23514';
    END IF;
    RETURN NULL;
END;
$$;
CREATE CONSTRAINT TRIGGER dispatch_contract AFTER INSERT ON atlas_ledger.dispatch_intent
    DEFERRABLE INITIALLY DEFERRED FOR EACH ROW EXECUTE FUNCTION atlas_ledger.check_dispatch_contract();
DO $$
DECLARE child TEXT;
BEGIN
    FOREACH child IN ARRAY ARRAY['budget_reservation','budget_settlement','budget_adjustment',
        'metering_completion','metering_completion_usage'] LOOP
        EXECUTE format('CREATE TRIGGER immutable_fact BEFORE UPDATE OR DELETE ON atlas_ledger.%I '
            'FOR EACH ROW EXECUTE FUNCTION atlas_ledger.reject_mutation()',child);
    END LOOP;
END;
$$;
