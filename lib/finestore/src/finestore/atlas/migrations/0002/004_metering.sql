CREATE FUNCTION atlas_ledger.lock_metering_budget() RETURNS TRIGGER LANGUAGE plpgsql AS $$
BEGIN
    PERFORM 1 FROM atlas_ledger.execution e JOIN atlas_ledger.run r ON r.execution_id=e.id
        WHERE r.id=NEW.run_id FOR NO KEY UPDATE OF e;
    RETURN NEW;
END;
$$;
CREATE TRIGGER metering_budget_lock BEFORE INSERT ON atlas_ledger.metering_completion
    FOR EACH ROW EXECUTE FUNCTION atlas_ledger.lock_metering_budget();

CREATE FUNCTION atlas_ledger.check_metering_completion() RETURNS TRIGGER LANGUAGE plpgsql AS $$
DECLARE
    linked_events BIGINT;
    all_events BIGINT;
    linked_cost NUMERIC;
BEGIN
    SELECT count(*),COALESCE(sum(u.cost_microunits),0) INTO linked_events,linked_cost
        FROM atlas_ledger.metering_completion_usage l JOIN atlas_ledger.run_usage u ON u.id=l.usage_id
        WHERE l.completion_id=NEW.id;
    SELECT count(*) INTO all_events FROM atlas_ledger.run_usage WHERE run_id=NEW.run_id;
    IF linked_events<>NEW.usage_event_count OR linked_events<>all_events OR linked_cost<>NEW.actual_cost_microunits
       OR NOT EXISTS (
        SELECT 1 FROM atlas_ledger.dispatch_observation o JOIN atlas_ledger.dispatch_terminal_result t
            ON t.observation_id=o.id WHERE o.id=NEW.terminal_observation_id
            AND o.intent_id=NEW.intent_id AND o.outcome IN ('terminal','rejected')
    ) THEN
        RAISE EXCEPTION 'metering completion requires exact final usage and matching terminal readback' USING ERRCODE='23514';
    END IF;
    RETURN NULL;
END;
$$;
CREATE CONSTRAINT TRIGGER final_metering_evidence AFTER INSERT ON atlas_ledger.metering_completion
    DEFERRABLE INITIALLY DEFERRED FOR EACH ROW EXECUTE FUNCTION atlas_ledger.check_metering_completion();
CREATE CONSTRAINT TRIGGER seal_children AFTER INSERT ON atlas_ledger.metering_completion
    DEFERRABLE INITIALLY DEFERRED FOR EACH ROW EXECUTE FUNCTION atlas_ledger.seal_fact('id');
CREATE TRIGGER frozen_parent BEFORE INSERT ON atlas_ledger.metering_completion_usage
    FOR EACH ROW EXECUTE FUNCTION atlas_ledger.check_fact_child('metering_completion','completion_id','id');

-- Usage can arrive after the provider's completion receipt but before settlement.
CREATE FUNCTION atlas_ledger.note_prior_budget_adjustments() RETURNS TRIGGER LANGUAGE plpgsql AS $$
BEGIN
    INSERT INTO atlas_ledger.budget_adjustment (usage_id,intent_id)
        SELECT u.id,NEW.intent_id FROM atlas_ledger.run_usage u
        JOIN atlas_ledger.budget_reservation r ON r.run_id=u.run_id AND r.intent_id=NEW.intent_id
        WHERE NOT EXISTS (SELECT 1 FROM atlas_ledger.metering_completion_usage l
            WHERE l.completion_id=NEW.metering_completion_id AND l.usage_id=u.id);
    RETURN NEW;
END;
$$;
CREATE TRIGGER prior_metering_adjustments AFTER INSERT ON atlas_ledger.budget_settlement
    FOR EACH ROW EXECUTE FUNCTION atlas_ledger.note_prior_budget_adjustments();

CREATE FUNCTION atlas_ledger.check_budget_adjustment() RETURNS TRIGGER LANGUAGE plpgsql AS $$
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM atlas_ledger.run_usage u JOIN atlas_ledger.budget_reservation r ON r.run_id=u.run_id
        JOIN atlas_ledger.budget_settlement s ON s.intent_id=r.intent_id
        WHERE u.id=NEW.usage_id AND s.intent_id=NEW.intent_id
            AND NOT EXISTS (SELECT 1 FROM atlas_ledger.metering_completion_usage l
                WHERE l.completion_id=s.metering_completion_id AND l.usage_id=u.id)
    ) THEN
        RAISE EXCEPTION 'budget adjustment must cite late usage for the same reservation' USING ERRCODE='23514';
    END IF;
    RETURN NULL;
END;
$$;
CREATE CONSTRAINT TRIGGER adjustment_subject AFTER INSERT ON atlas_ledger.budget_adjustment
    DEFERRABLE INITIALLY DEFERRED FOR EACH ROW EXECUTE FUNCTION atlas_ledger.check_budget_adjustment();
