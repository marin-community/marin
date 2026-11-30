-- The authority row is operational state; every revision has an immutable event.
CREATE FUNCTION atlas_ledger.dispatch_clock() RETURNS TIMESTAMPTZ LANGUAGE SQL VOLATILE AS $$
    SELECT clock_timestamp()
$$;
CREATE FUNCTION atlas_ledger.dispatch_heartbeat_seconds() RETURNS INTEGER LANGUAGE SQL IMMUTABLE AS $$
    SELECT 300
$$;
CREATE FUNCTION atlas_ledger.dispatch_lease_seconds() RETURNS INTEGER LANGUAGE SQL IMMUTABLE AS $$
    SELECT 1800
$$;
CREATE FUNCTION atlas_ledger.dispatch_generation_name(base TEXT, generation BIGINT) RETURNS TEXT
LANGUAGE SQL IMMUTABLE STRICT AS $$
    SELECT base || CASE WHEN generation=1 THEN '' ELSE '-retry-' || generation::text END
$$;
CREATE TABLE atlas_ledger.dispatch_claim (
    request_id UUID PRIMARY KEY REFERENCES atlas_ledger.dispatch_intent,
    run_id UUID NOT NULL UNIQUE REFERENCES atlas_ledger.run,
    work_item_id UUID NOT NULL REFERENCES atlas_ledger.work_item,
    execution_id UUID NOT NULL REFERENCES atlas_ledger.execution,
    base_job_name TEXT NOT NULL CHECK (btrim(base_job_name)<>''),
    job_name TEXT NOT NULL UNIQUE,
    generation BIGINT NOT NULL DEFAULT 1 CHECK (generation>0),
    state TEXT NOT NULL DEFAULT 'SUBMITTED' CHECK (state IN ('SUBMITTED','RUNNING','FAILED','SUCCEEDED','CANCELLED')),
    claim_epoch BIGINT NOT NULL DEFAULT 0 CHECK (claim_epoch>=0),
    incarnation_id UUID,
    lease_expires_at TIMESTAMPTZ,
    start_deadline_at TIMESTAMPTZ NOT NULL DEFAULT
        (atlas_ledger.dispatch_clock()+make_interval(secs=>atlas_ledger.dispatch_lease_seconds())),
    revision BIGINT NOT NULL DEFAULT 1 CHECK (revision>0),
    event_id UUID NOT NULL DEFAULT gen_random_uuid(),
    actor TEXT NOT NULL CHECK (btrim(actor)<>''),
    reason_code TEXT NOT NULL DEFAULT 'submitted' CHECK (btrim(reason_code)<>''),
    exit_code INTEGER CHECK (exit_code IS NULL OR exit_code<>0),
    CHECK (job_name=atlas_ledger.dispatch_generation_name(base_job_name,generation)),
    CHECK ((incarnation_id IS NULL)=(lease_expires_at IS NULL)),
    CHECK (state<>'SUBMITTED' OR incarnation_id IS NULL),
    CHECK (state<>'RUNNING' OR incarnation_id IS NOT NULL),
    FOREIGN KEY (run_id,work_item_id) REFERENCES atlas_ledger.run (id,work_item_id),
    FOREIGN KEY (run_id,execution_id) REFERENCES atlas_ledger.run (id,execution_id)
);
CREATE UNIQUE INDEX dispatch_one_running_work ON atlas_ledger.dispatch_claim (work_item_id) WHERE state='RUNNING';
CREATE TABLE atlas_ledger.dispatch_claim_event (
    id UUID PRIMARY KEY,
    request_id UUID NOT NULL REFERENCES atlas_ledger.dispatch_claim,
    revision BIGINT NOT NULL,
    generation BIGINT NOT NULL,
    job_name TEXT NOT NULL,
    state TEXT NOT NULL CHECK (state IN ('SUBMITTED','RUNNING','FAILED','SUCCEEDED','CANCELLED')),
    claim_epoch BIGINT NOT NULL,
    incarnation_id UUID,
    lease_expires_at TIMESTAMPTZ,
    start_deadline_at TIMESTAMPTZ NOT NULL,
    actor TEXT NOT NULL,
    reason_code TEXT NOT NULL,
    exit_code INTEGER,
    at TIMESTAMPTZ NOT NULL DEFAULT atlas_ledger.dispatch_clock(),
    UNIQUE (request_id,revision)
);
ALTER TABLE atlas_ledger.dispatch_claim ADD FOREIGN KEY (event_id)
    REFERENCES atlas_ledger.dispatch_claim_event DEFERRABLE INITIALLY DEFERRED;
CREATE TRIGGER immutable_claim_event BEFORE UPDATE OR DELETE ON atlas_ledger.dispatch_claim_event
    FOR EACH ROW EXECUTE FUNCTION atlas_ledger.reject_mutation();
CREATE FUNCTION atlas_ledger.guard_claim_event_insert() RETURNS TRIGGER LANGUAGE plpgsql AS $$
BEGIN
    IF pg_trigger_depth()<2 THEN
        RAISE EXCEPTION 'claim events must come from their state transition' USING ERRCODE='55000';
    END IF;
    RETURN NEW;
END;
$$;
CREATE TRIGGER derived_claim_event BEFORE INSERT ON atlas_ledger.dispatch_claim_event
    FOR EACH ROW EXECUTE FUNCTION atlas_ledger.guard_claim_event_insert();

CREATE FUNCTION atlas_ledger.guard_dispatch_claim() RETURNS TRIGGER LANGUAGE plpgsql AS $$
BEGIN
    IF TG_OP='DELETE' THEN RAISE EXCEPTION 'dispatch claims retain their history' USING ERRCODE='55000'; END IF;
    IF TG_OP='INSERT' THEN
        IF NEW.state<>'SUBMITTED' OR NEW.generation<>1 OR NEW.claim_epoch<>0 OR NEW.revision<>1
           OR NEW.exit_code IS NOT NULL OR NEW.start_deadline_at<=atlas_ledger.dispatch_clock()
           OR NEW.start_deadline_at>atlas_ledger.dispatch_clock()+make_interval(secs=>atlas_ledger.dispatch_lease_seconds())
           OR NOT EXISTS (SELECT 1 FROM atlas_ledger.dispatch_intent i
               JOIN atlas_ledger.dispatch_descriptor d ON d.intent_id=i.id
               WHERE i.id=NEW.request_id AND (i.run_id,i.work_item_id,i.execution_id,i.owner,d.scheduler_job_name)
                    =(NEW.run_id,NEW.work_item_id,NEW.execution_id,NEW.actor,NEW.base_job_name)) THEN
            RAISE EXCEPTION 'dispatch request differs from its sealed intent' USING ERRCODE='23514';
        END IF;
        RETURN NEW;
    END IF;
    IF (NEW.request_id,NEW.run_id,NEW.work_item_id,NEW.execution_id,NEW.base_job_name,NEW.actor)
        IS DISTINCT FROM (OLD.request_id,OLD.run_id,OLD.work_item_id,OLD.execution_id,OLD.base_job_name,OLD.actor)
       OR OLD.state IN ('SUCCEEDED','CANCELLED') THEN
        RAISE EXCEPTION 'dispatch identity and terminal claims cannot change' USING ERRCODE='23514';
    END IF;
    IF OLD.state='SUBMITTED' AND NEW.state='RUNNING' THEN
        IF NEW.generation<>OLD.generation OR NEW.claim_epoch<>OLD.claim_epoch+1
           OR NEW.incarnation_id IS NULL OR OLD.start_deadline_at<=atlas_ledger.dispatch_clock() THEN
            RAISE EXCEPTION 'claim requires an eligible unclaimed submission' USING ERRCODE='40001';
        END IF;
    ELSIF OLD.state='RUNNING' AND NEW.state='RUNNING' THEN
        IF (NEW.claim_epoch,NEW.incarnation_id,NEW.generation)
                IS DISTINCT FROM (OLD.claim_epoch,OLD.incarnation_id,OLD.generation)
           OR OLD.lease_expires_at<=atlas_ledger.dispatch_clock() THEN
            RAISE EXCEPTION 'heartbeat cannot revive or replace an expired claim' USING ERRCODE='40001';
        END IF;
    ELSIF OLD.state='FAILED' AND NEW.state='SUBMITTED' THEN
        IF NEW.generation<>OLD.generation+1 OR NEW.claim_epoch<>OLD.claim_epoch OR NEW.incarnation_id IS NOT NULL THEN
            RAISE EXCEPTION 'retry requires a fresh launch generation' USING ERRCODE='23514';
        END IF;
    ELSIF OLD.state NOT IN ('SUBMITTED','RUNNING') OR NEW.state NOT IN ('FAILED','SUCCEEDED','CANCELLED')
          OR NEW.claim_epoch<>OLD.claim_epoch
          OR NEW.generation<>OLD.generation OR NEW.incarnation_id IS DISTINCT FROM OLD.incarnation_id THEN
        RAISE EXCEPTION 'invalid dispatch state transition' USING ERRCODE='23514';
    END IF;
    IF NEW.state='SUCCEEDED' AND (OLD.state<>'RUNNING' OR NOT
        atlas_ledger.dispatch_has_completion(OLD.request_id,OLD.claim_epoch,OLD.incarnation_id)) THEN
        RAISE EXCEPTION 'dispatch success requires its committed fenced stage completion' USING ERRCODE='23514';
    END IF;
    IF NEW.start_deadline_at IS DISTINCT FROM OLD.start_deadline_at AND
        NOT (OLD.state='FAILED' AND NEW.state='SUBMITTED') THEN
        RAISE EXCEPTION 'only a new retry may change the startup deadline' USING ERRCODE='23514';
    END IF;
    IF NEW.state IN ('FAILED','SUCCEEDED','CANCELLED') AND NEW.lease_expires_at IS DISTINCT FROM OLD.lease_expires_at THEN
        RAISE EXCEPTION 'terminal transition cannot rewrite its claim lease' USING ERRCODE='23514';
    END IF;
    IF NEW.state='SUBMITTED' AND NEW.start_deadline_at>
        atlas_ledger.dispatch_clock()+make_interval(secs=>atlas_ledger.dispatch_lease_seconds()) THEN
        RAISE EXCEPTION 'startup deadline exceeds its configured duration' USING ERRCODE='23514';
    END IF;
    IF NEW.state='RUNNING' AND (NEW.lease_expires_at<=atlas_ledger.dispatch_clock()
        OR NEW.lease_expires_at>atlas_ledger.dispatch_clock()+make_interval(secs=>atlas_ledger.dispatch_lease_seconds())) THEN
        RAISE EXCEPTION 'dispatch lease exceeds its configured duration' USING ERRCODE='23514';
    END IF;
    NEW.revision := OLD.revision+1;
    NEW.event_id := gen_random_uuid();
    RETURN NEW;
END;
$$;
CREATE TRIGGER dispatch_state_guard BEFORE INSERT OR UPDATE OR DELETE ON atlas_ledger.dispatch_claim
    FOR EACH ROW EXECUTE FUNCTION atlas_ledger.guard_dispatch_claim();
CREATE FUNCTION atlas_ledger.record_dispatch_claim_event() RETURNS TRIGGER LANGUAGE plpgsql AS $$
BEGIN
    INSERT INTO atlas_ledger.dispatch_claim_event
        (id,request_id,revision,generation,job_name,state,claim_epoch,incarnation_id,lease_expires_at,
         start_deadline_at,actor,reason_code,exit_code)
        VALUES (NEW.event_id,NEW.request_id,NEW.revision,NEW.generation,NEW.job_name,NEW.state,NEW.claim_epoch,
            NEW.incarnation_id,NEW.lease_expires_at,NEW.start_deadline_at,NEW.actor,NEW.reason_code,NEW.exit_code);
    RETURN NULL;
END;
$$;
CREATE TRIGGER dispatch_state_event AFTER INSERT OR UPDATE ON atlas_ledger.dispatch_claim
    FOR EACH ROW EXECUTE FUNCTION atlas_ledger.record_dispatch_claim_event();
