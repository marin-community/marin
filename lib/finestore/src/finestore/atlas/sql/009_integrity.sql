ALTER TABLE atlas_ledger.catalog_snapshot ADD FOREIGN KEY (imported_by_run_id)
    REFERENCES atlas_ledger.run DEFERRABLE INITIALLY DEFERRED;
ALTER TABLE atlas_ledger.run_binding ADD FOREIGN KEY (population_id) REFERENCES atlas_ledger.population;
ALTER TABLE atlas_ledger.run_binding ADD FOREIGN KEY (artifact_id) REFERENCES atlas_ledger.artifact;
ALTER TABLE atlas_ledger.output_registration ADD FOREIGN KEY (verification_event_id) REFERENCES atlas_ledger.transition;

CREATE FUNCTION atlas_ledger.reject_mutation() RETURNS TRIGGER LANGUAGE plpgsql AS $$
BEGIN
    RAISE EXCEPTION 'immutable Atlas fact: %.%', TG_TABLE_SCHEMA,TG_TABLE_NAME USING ERRCODE='55000';
END;
$$;

-- The CHECK on the parent kind and the child's composite FK constrain this dispatch.
CREATE FUNCTION atlas_ledger.require_kind_child() RETURNS TRIGGER LANGUAGE plpgsql AS $$
DECLARE
    present BOOLEAN;
BEGIN
    EXECUTE format('SELECT EXISTS (SELECT 1 FROM atlas_ledger.%I WHERE %I=$1)',
        NEW.kind || '_' || TG_ARGV[0], TG_ARGV[1]) INTO present USING NEW.id;
    IF NOT present THEN
        RAISE EXCEPTION 'missing typed child for % %', TG_ARGV[0],NEW.kind USING ERRCODE='23514';
    END IF;
    RETURN NULL;
END;
$$;

CREATE CONSTRAINT TRIGGER definition_child AFTER INSERT ON atlas_ledger.definition
    DEFERRABLE INITIALLY DEFERRED FOR EACH ROW
    EXECUTE FUNCTION atlas_ledger.require_kind_child('definition','definition_id');
CREATE CONSTRAINT TRIGGER measurement_child AFTER INSERT ON atlas_ledger.measurement
    DEFERRABLE INITIALLY DEFERRED FOR EACH ROW
    EXECUTE FUNCTION atlas_ledger.require_kind_child('measurement','measurement_id');
CREATE CONSTRAINT TRIGGER decision_child AFTER INSERT ON atlas_ledger.decision
    DEFERRABLE INITIALLY DEFERRED FOR EACH ROW
    EXECUTE FUNCTION atlas_ledger.require_kind_child('decision','decision_id');

CREATE FUNCTION atlas_ledger.check_selection_chain() RETURNS TRIGGER LANGUAGE plpgsql AS $$
DECLARE
    prior atlas_ledger.source_selection%ROWTYPE;
BEGIN
    IF NEW.supersedes_id IS NULL THEN RETURN NEW; END IF;
    SELECT * INTO STRICT prior FROM atlas_ledger.source_selection WHERE id=NEW.supersedes_id;
    IF (prior.source_id,prior.intended_use) IS DISTINCT FROM (NEW.source_id,NEW.intended_use) THEN
        RAISE EXCEPTION 'selection supersedes a different subject' USING ERRCODE='23514';
    END IF;
    RETURN NEW;
END;
$$;

CREATE TRIGGER source_selection_chain BEFORE INSERT ON atlas_ledger.source_selection
    FOR EACH ROW EXECUTE FUNCTION atlas_ledger.check_selection_chain();

CREATE FUNCTION atlas_ledger.check_alias() RETURNS TRIGGER LANGUAGE plpgsql AS $$
BEGIN
    IF EXISTS (SELECT 1 FROM atlas_ledger.source WHERE canonical_id=NEW.alias AND id<>NEW.source_id) THEN
        RAISE EXCEPTION 'alias names a different canonical source' USING ERRCODE='23505';
    END IF;
    RETURN NEW;
END;
$$;

CREATE TRIGGER source_alias_identity BEFORE INSERT ON atlas_ledger.source_alias
    FOR EACH ROW EXECUTE FUNCTION atlas_ledger.check_alias();

CREATE FUNCTION atlas_ledger.reserve_canonical_name() RETURNS TRIGGER LANGUAGE plpgsql AS $$
BEGIN
    INSERT INTO atlas_ledger.source_alias (alias,source_id) VALUES (NEW.canonical_id,NEW.id);
    RETURN NEW;
END;
$$;

CREATE TRIGGER canonical_name_reservation AFTER INSERT ON atlas_ledger.source
    FOR EACH ROW EXECUTE FUNCTION atlas_ledger.reserve_canonical_name();
