-- Derived heads can be written only by their event triggers.
CREATE FUNCTION atlas_ledger.guard_head() RETURNS TRIGGER LANGUAGE plpgsql AS $$
BEGIN
    IF TG_OP='DELETE' OR (TG_OP='UPDATE' AND pg_trigger_depth()<2) THEN
        RAISE EXCEPTION 'head changes require an event' USING ERRCODE='55000';
    END IF;
    IF TG_OP='INSERT' THEN
        IF NEW.revision<>0 OR NEW.event_id IS NOT NULL OR NEW.state<>'uninitialized'
           OR NEW.fencing_token<>0 OR NEW.owner IS NOT NULL OR NEW.lease_expires_at IS NOT NULL THEN
            RAISE EXCEPTION 'head must begin at revision zero' USING ERRCODE='23514';
        END IF;
    END IF;
    RETURN NEW;
END;
$$;
CREATE TRIGGER derived_head BEFORE INSERT OR UPDATE OR DELETE ON atlas_ledger.aggregate_head
    FOR EACH ROW EXECUTE FUNCTION atlas_ledger.guard_head();
CREATE TRIGGER derived_authority BEFORE UPDATE OR DELETE ON atlas_ledger.authority_head
    FOR EACH ROW EXECUTE FUNCTION atlas_ledger.guard_head();

CREATE FUNCTION atlas_ledger.check_work_fence() RETURNS TRIGGER LANGUAGE plpgsql AS $$
DECLARE
    held atlas_ledger.aggregate_head%ROWTYPE;
BEGIN
    SELECT * INTO STRICT held FROM atlas_ledger.aggregate_head
        WHERE aggregate_type='work_item' AND aggregate_id=NEW.work_item_id FOR UPDATE;
    IF held.owner IS DISTINCT FROM NEW.owner OR held.fencing_token<>NEW.fencing_token
       OR held.lease_expires_at IS NULL OR held.lease_expires_at<clock_timestamp() THEN
        RAISE EXCEPTION 'stale output or completion fence' USING ERRCODE='40001';
    END IF;
    RETURN NEW;
END;
$$;
CREATE TRIGGER output_fence BEFORE INSERT ON atlas_ledger.output_registration
    FOR EACH ROW EXECUTE FUNCTION atlas_ledger.check_work_fence();
CREATE TRIGGER completion_fence BEFORE INSERT ON atlas_ledger.stage_completion
    FOR EACH ROW EXECUTE FUNCTION atlas_ledger.check_work_fence();

ALTER TABLE atlas_ledger.transition ADD UNIQUE (id,aggregate_type,aggregate_id,event);
ALTER TABLE atlas_ledger.output_registration ADD COLUMN verification_type TEXT NOT NULL DEFAULT 'artifact'
    CHECK (verification_type='artifact');
ALTER TABLE atlas_ledger.output_registration ADD COLUMN verification_event TEXT NOT NULL DEFAULT 'verified'
    CHECK (verification_event='verified');
ALTER TABLE atlas_ledger.output_registration ADD FOREIGN KEY
    (verification_event_id,verification_type,artifact_id,verification_event)
    REFERENCES atlas_ledger.transition (id,aggregate_type,aggregate_id,event);
ALTER TABLE atlas_ledger.measurement ADD COLUMN verification_type TEXT NOT NULL DEFAULT 'measurement'
    CHECK (verification_type='measurement');
ALTER TABLE atlas_ledger.measurement ADD COLUMN verification_event TEXT NOT NULL DEFAULT 'verified'
    CHECK (verification_event='verified');
ALTER TABLE atlas_ledger.measurement ADD FOREIGN KEY
    (verification_event_id,verification_type,id,verification_event)
    REFERENCES atlas_ledger.transition (id,aggregate_type,aggregate_id,event) DEFERRABLE INITIALLY DEFERRED;

CREATE TABLE atlas_ledger.definition_retirement (
    definition_id UUID PRIMARY KEY REFERENCES atlas_ledger.definition,
    reason_code TEXT NOT NULL CHECK (btrim(reason_code)<>''),
    reason_text TEXT NOT NULL CHECK (btrim(reason_text)<>''),
    actor TEXT NOT NULL CHECK (btrim(actor)<>''),
    retired_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE atlas_ledger.authority_event (
    id UUID PRIMARY KEY,
    revision BIGINT NOT NULL UNIQUE CHECK (revision>0),
    previous_event_id UUID UNIQUE REFERENCES atlas_ledger.authority_event,
    decision_id UUID REFERENCES atlas_ledger.decision,
    transition_id UUID REFERENCES atlas_ledger.transition,
    retired_definition_id UUID REFERENCES atlas_ledger.definition_retirement,
    source_selection_id UUID REFERENCES atlas_ledger.source_selection,
    measurement_selection_id UUID REFERENCES atlas_ledger.measurement_selection,
    privacy_evidence_id UUID,
    applied_claim_id UUID,
    applied_version_id UUID,
    FOREIGN KEY (applied_claim_id,applied_version_id) REFERENCES atlas_ledger.claim_application,
    CHECK ((applied_claim_id IS NULL)=(applied_version_id IS NULL)),
    at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    CHECK (num_nonnulls(decision_id,transition_id,retired_definition_id,source_selection_id,
        measurement_selection_id,privacy_evidence_id,applied_claim_id)=1),
    CHECK ((revision=1)=(previous_event_id IS NULL))
);
ALTER TABLE atlas_ledger.authority_head ADD FOREIGN KEY (event_id) REFERENCES atlas_ledger.authority_event
    DEFERRABLE INITIALLY DEFERRED;

CREATE FUNCTION atlas_ledger.advance_authority() RETURNS TRIGGER LANGUAGE plpgsql AS $$
DECLARE
    prior atlas_ledger.authority_head%ROWTYPE;
BEGIN
    SELECT * INTO STRICT prior FROM atlas_ledger.authority_head WHERE singleton FOR UPDATE;
    IF (NEW.revision,NEW.previous_event_id) IS DISTINCT FROM (prior.revision+1,prior.event_id) THEN
        RAISE EXCEPTION 'stale authority revision' USING ERRCODE='40001';
    END IF;
    UPDATE atlas_ledger.authority_head SET revision=NEW.revision,event_id=NEW.id WHERE singleton;
    RETURN NEW;
END;
$$;
CREATE TRIGGER authority_projection BEFORE INSERT ON atlas_ledger.authority_event
    FOR EACH ROW EXECUTE FUNCTION atlas_ledger.advance_authority();

CREATE FUNCTION atlas_ledger.record_authority_change() RETURNS TRIGGER LANGUAGE plpgsql AS $$
DECLARE
    prior atlas_ledger.authority_head%ROWTYPE;
    decision UUID;
    transition UUID;
    retirement UUID;
    source_selection UUID;
    measurement_selection UUID;
    privacy_evidence UUID;
    applied_claim UUID;
    applied_version UUID;
BEGIN
    IF TG_TABLE_NAME='decision' THEN decision := NEW.id;
    ELSIF TG_TABLE_NAME='transition' THEN transition := NEW.id;
    ELSIF TG_TABLE_NAME='source_selection' THEN source_selection := NEW.id;
    ELSIF TG_TABLE_NAME='measurement_selection' THEN measurement_selection := NEW.id;
    ELSIF TG_TABLE_NAME='privacy_evidence' THEN privacy_evidence := NEW.evidence_id;
    ELSIF TG_TABLE_NAME='claim_application' THEN applied_claim := NEW.claim_id; applied_version := NEW.source_version_id;
    ELSE retirement := NEW.definition_id;
    END IF;
    SELECT * INTO STRICT prior FROM atlas_ledger.authority_head WHERE singleton FOR UPDATE;
    INSERT INTO atlas_ledger.authority_event
        (id,revision,previous_event_id,decision_id,transition_id,retired_definition_id,
         source_selection_id,measurement_selection_id,privacy_evidence_id,applied_claim_id,applied_version_id)
    VALUES (gen_random_uuid(),prior.revision+1,prior.event_id,
        decision,transition,retirement,source_selection,measurement_selection,privacy_evidence,applied_claim,applied_version);
    RETURN NEW;
END;
$$;
CREATE TRIGGER decision_authority AFTER INSERT ON atlas_ledger.decision
    FOR EACH ROW EXECUTE FUNCTION atlas_ledger.record_authority_change();
CREATE TRIGGER invalidation_authority AFTER INSERT ON atlas_ledger.transition
    FOR EACH ROW WHEN (NEW.event='invalidated') EXECUTE FUNCTION atlas_ledger.record_authority_change();
CREATE TRIGGER retirement_authority AFTER INSERT ON atlas_ledger.definition_retirement
    FOR EACH ROW EXECUTE FUNCTION atlas_ledger.record_authority_change();

CREATE TRIGGER source_selection_authority AFTER INSERT ON atlas_ledger.source_selection
    FOR EACH ROW EXECUTE FUNCTION atlas_ledger.record_authority_change();
CREATE TRIGGER measurement_selection_authority AFTER INSERT ON atlas_ledger.measurement_selection
    FOR EACH ROW EXECUTE FUNCTION atlas_ledger.record_authority_change();

CREATE TRIGGER claim_application_authority AFTER INSERT ON atlas_ledger.claim_application
    FOR EACH ROW EXECUTE FUNCTION atlas_ledger.record_authority_change();
