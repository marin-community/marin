CREATE TABLE atlas_ledger.dispatch_write_guard (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    request_id UUID NOT NULL REFERENCES atlas_ledger.dispatch_claim,
    command_request_id UUID REFERENCES atlas_ledger.command_receipt,
    claim_epoch BIGINT NOT NULL CHECK (claim_epoch>0),
    incarnation_id UUID NOT NULL,
    actor TEXT NOT NULL
);
CREATE TRIGGER immutable_dispatch_write BEFORE UPDATE OR DELETE ON atlas_ledger.dispatch_write_guard
    FOR EACH ROW EXECUTE FUNCTION atlas_ledger.reject_mutation();

CREATE FUNCTION atlas_ledger.dispatch_has_completion(request UUID, epoch BIGINT, incarnation UUID)
RETURNS BOOLEAN LANGUAGE SQL STABLE AS $$
    SELECT EXISTS (SELECT 1 FROM atlas_ledger.stage_completion c
        JOIN atlas_ledger.dispatch_claim d ON d.run_id=c.run_id
        JOIN atlas_ledger.dispatch_write_guard g ON g.command_request_id=c.command_request_id
        WHERE d.request_id=request AND g.request_id=request AND g.claim_epoch=epoch
            AND g.incarnation_id=incarnation)
$$;

CREATE FUNCTION atlas_ledger.require_dispatch_fence(
    request UUID, epoch BIGINT, incarnation UUID, principal TEXT
) RETURNS VOID LANGUAGE plpgsql AS $$
DECLARE held atlas_ledger.dispatch_claim%ROWTYPE;
BEGIN
    PERFORM 1 FROM atlas_ledger.authority_head WHERE singleton FOR UPDATE;
    PERFORM h.aggregate_id FROM atlas_ledger.aggregate_head h
        JOIN atlas_ledger.dispatch_claim d ON d.work_item_id=h.aggregate_id
        WHERE d.request_id=request AND h.aggregate_type='work_item' FOR UPDATE OF h;
    SELECT * INTO held FROM atlas_ledger.dispatch_claim WHERE request_id=request FOR SHARE;
    IF held.request_id IS NULL OR held.state<>'RUNNING' OR held.claim_epoch IS DISTINCT FROM epoch
       OR held.incarnation_id IS DISTINCT FROM incarnation OR held.actor IS DISTINCT FROM principal
       OR held.lease_expires_at<=atlas_ledger.dispatch_clock() OR NOT EXISTS (
            SELECT 1 FROM atlas_ledger.aggregate_head h JOIN atlas_ledger.dispatch_intent i
                ON i.work_item_id=h.aggregate_id AND h.aggregate_type='work_item'
            WHERE i.id=request AND h.owner=i.owner AND h.fencing_token=i.fencing_token
                AND h.state NOT IN ('completed','failed','cancelled','budget_exhausted','released')
       ) THEN
        RAISE EXCEPTION 'stale or expired dispatch claim epoch' USING ERRCODE='40001';
    END IF;
END;
$$;
CREATE FUNCTION atlas_ledger.enter_dispatch_write(
    request UUID, epoch BIGINT, incarnation UUID, principal TEXT, command_request UUID DEFAULT NULL
) RETURNS VOID LANGUAGE plpgsql AS $$
BEGIN
    PERFORM atlas_ledger.require_dispatch_fence(request,epoch,incarnation,principal);
    PERFORM set_config('atlas.dispatch_request',request::text,TRUE);
    PERFORM set_config('atlas.claim_epoch',epoch::text,TRUE);
    PERFORM set_config('atlas.claim_incarnation',incarnation::text,TRUE);
    PERFORM set_config('atlas.claim_actor',principal,TRUE);
    INSERT INTO atlas_ledger.dispatch_write_guard (request_id,command_request_id,claim_epoch,incarnation_id,actor)
        VALUES (request,command_request,epoch,incarnation,principal);
END;
$$;
CREATE FUNCTION atlas_ledger.check_dispatch_write_commit() RETURNS TRIGGER LANGUAGE plpgsql AS $$
BEGIN
    PERFORM atlas_ledger.require_dispatch_fence(NEW.request_id,NEW.claim_epoch,NEW.incarnation_id,NEW.actor);
    RETURN NULL;
END;
$$;
CREATE CONSTRAINT TRIGGER dispatch_write_commit AFTER INSERT ON atlas_ledger.dispatch_write_guard
    DEFERRABLE INITIALLY DEFERRED FOR EACH ROW EXECUTE FUNCTION atlas_ledger.check_dispatch_write_commit();

CREATE FUNCTION atlas_ledger.check_dispatch_write_statement() RETURNS TRIGGER LANGUAGE plpgsql AS $$
DECLARE request TEXT;
BEGIN
    request := nullif(current_setting('atlas.dispatch_request',TRUE),'');
    IF request IS NOT NULL THEN
        PERFORM atlas_ledger.require_dispatch_fence(request::uuid,
            nullif(current_setting('atlas.claim_epoch',TRUE),'')::bigint,
            nullif(current_setting('atlas.claim_incarnation',TRUE),'')::uuid,
            nullif(current_setting('atlas.claim_actor',TRUE),''));
    END IF;
    RETURN NULL;
END;
$$;
CREATE FUNCTION atlas_ledger.check_managed_run_write() RETURNS TRIGGER LANGUAGE plpgsql AS $$
DECLARE
    producer UUID;
    request UUID;
    field TEXT;
BEGIN
    FOREACH field IN ARRAY TG_ARGV LOOP
        producer := (to_jsonb(NEW)->>field)::uuid;
        IF producer IS NULL THEN CONTINUE; END IF;
        SELECT request_id INTO request FROM atlas_ledger.dispatch_claim WHERE run_id=producer;
        IF (request IS NOT NULL OR nullif(current_setting('atlas.dispatch_request',TRUE),'') IS NOT NULL)
            AND request::text IS DISTINCT FROM nullif(current_setting('atlas.dispatch_request',TRUE),'') THEN
            RAISE EXCEPTION 'dispatch-owned writes require their claim epoch' USING ERRCODE='40001';
        END IF;
    END LOOP;
    RETURN NEW;
END;
$$;
DO $$
DECLARE
    mapping TEXT[];
BEGIN
    FOREACH mapping SLICE 1 IN ARRAY ARRAY[
        ['artifact','produced_by_run_id','imported_by_run_id'],
        ['population','produced_by_run_id','produced_by_run_id'],
        ['measurement','run_id','run_id'],['evidence','run_id','run_id'],
        ['output_registration','run_id','run_id'],['stage_completion','run_id','run_id']
    ] LOOP
        EXECUTE format('CREATE TRIGGER a_dispatch_claim_write BEFORE INSERT ON atlas_ledger.%I '
            'FOR EACH ROW EXECUTE FUNCTION atlas_ledger.check_managed_run_write(%L,%L)',
            mapping[1],mapping[2],mapping[3]);
    END LOOP;
END;
$$;

CREATE FUNCTION atlas_ledger.install_dispatch_write_guards() RETURNS VOID LANGUAGE plpgsql AS $$
DECLARE relation RECORD;
BEGIN
    FOR relation IN SELECT c.oid,c.relname FROM pg_class c JOIN pg_namespace n ON n.oid=c.relnamespace
        WHERE n.nspname='atlas_ledger' AND c.relkind='r' AND c.relname<>'migration' ORDER BY c.relname LOOP
        IF NOT EXISTS (SELECT 1 FROM pg_trigger WHERE tgrelid=relation.oid AND tgname='a_dispatch_write_statement') THEN
            EXECUTE format('CREATE TRIGGER a_dispatch_write_statement BEFORE INSERT OR UPDATE OR DELETE '
                'ON atlas_ledger.%I FOR EACH STATEMENT EXECUTE FUNCTION atlas_ledger.check_dispatch_write_statement()',
                relation.relname);
        END IF;
    END LOOP;
END;
$$;
SELECT atlas_ledger.install_dispatch_write_guards();
