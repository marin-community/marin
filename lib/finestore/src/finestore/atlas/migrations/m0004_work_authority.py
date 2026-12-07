# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Work authority: unified fencing_token, native attempt binding, dispatch claims.

`atlas_ledger.aggregate_head.fencing_token` is the only epoch/lease head.
`dispatch_claim.claim_epoch` mirrors it after every claim, takeover and retry.
A strictly higher native attempt of the same job supersedes a live lease; a
same-attempt duplicate loses without touching the head. Simulated provider
fields (`IRIS_TASK_ID`, `IRIS_ATTEMPT_UID`) bind until the authority transport
verifies native identity.

Frozen snapshot: immutable once applied; later changes are new numbered
migrations recorded in `atlas_ledger.schema_migrations`.
"""

from sqlalchemy import Connection

STATEMENTS = (
    """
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
    native_replica INTEGER CHECK (native_replica IS NULL OR native_replica>=0),
    native_attempt INTEGER CHECK (native_attempt IS NULL OR native_attempt>=0),
    native_attempt_uid TEXT CHECK (native_attempt_uid IS NULL OR btrim(native_attempt_uid)<>''),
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
    CHECK (state<>'SUBMITTED' OR (incarnation_id IS NULL AND native_replica IS NULL AND native_attempt IS NULL)),
    CHECK (state<>'RUNNING' OR (incarnation_id IS NOT NULL AND native_replica IS NOT NULL
        AND native_attempt IS NOT NULL AND native_attempt_uid IS NOT NULL)),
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
    native_replica INTEGER,
    native_attempt INTEGER,
    native_attempt_uid TEXT,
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
           OR NEW.exit_code IS NOT NULL OR NEW.native_replica IS NOT NULL OR NEW.native_attempt IS NOT NULL
           OR NEW.native_attempt_uid IS NOT NULL
           OR NEW.start_deadline_at<=atlas_ledger.dispatch_clock()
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
        IF NEW.generation<>OLD.generation OR NEW.incarnation_id IS NULL
           OR NEW.native_attempt IS NULL OR NEW.native_attempt_uid IS NULL
           OR NEW.claim_epoch<>(SELECT h.fencing_token+1 FROM atlas_ledger.aggregate_head h
               WHERE h.aggregate_type='work_item' AND h.aggregate_id=NEW.work_item_id)
           OR OLD.start_deadline_at<=atlas_ledger.dispatch_clock() THEN
            RAISE EXCEPTION 'claim requires an eligible unclaimed submission' USING ERRCODE='40001';
        END IF;
    ELSIF OLD.state='RUNNING' AND NEW.state='RUNNING' THEN
        IF NEW.generation<>OLD.generation THEN
            RAISE EXCEPTION 'a running claim cannot change generation' USING ERRCODE='23514';
        END IF;
        IF (NEW.native_replica,NEW.native_attempt,NEW.native_attempt_uid,NEW.incarnation_id)
                IS NOT DISTINCT FROM (OLD.native_replica,OLD.native_attempt,OLD.native_attempt_uid,OLD.incarnation_id) THEN
            IF NEW.claim_epoch<>OLD.claim_epoch OR OLD.lease_expires_at<=atlas_ledger.dispatch_clock() THEN
                RAISE EXCEPTION 'heartbeat cannot revive or replace an expired claim' USING ERRCODE='40001';
            END IF;
        ELSIF NEW.native_replica=OLD.native_replica AND NEW.native_attempt>OLD.native_attempt THEN
            -- A strictly higher native attempt of the same task supersedes a live lease.
            IF OLD.lease_expires_at<=atlas_ledger.dispatch_clock()
               OR NEW.claim_epoch<>(SELECT h.fencing_token+1 FROM atlas_ledger.aggregate_head h
                   WHERE h.aggregate_type='work_item' AND h.aggregate_id=NEW.work_item_id) THEN
                RAISE EXCEPTION 'native takeover requires a live lease and a higher fencing token' USING ERRCODE='40001';
            END IF;
        ELSE
            RAISE EXCEPTION 'heartbeat cannot revive or replace an expired claim' USING ERRCODE='40001';
        END IF;
    ELSIF OLD.state='FAILED' AND NEW.state='SUBMITTED' THEN
        IF NEW.generation<>OLD.generation+1 OR NEW.claim_epoch<>OLD.claim_epoch
           OR NEW.incarnation_id IS NOT NULL OR NEW.native_replica IS NOT NULL
           OR NEW.native_attempt IS NOT NULL OR NEW.native_attempt_uid IS NOT NULL THEN
            RAISE EXCEPTION 'retry requires a fresh launch generation' USING ERRCODE='23514';
        END IF;
    ELSIF OLD.state NOT IN ('SUBMITTED','RUNNING') OR NEW.state NOT IN ('FAILED','SUCCEEDED','CANCELLED')
          OR NEW.claim_epoch<>OLD.claim_epoch
          OR NEW.generation<>OLD.generation OR NEW.incarnation_id IS DISTINCT FROM OLD.incarnation_id
          OR NEW.native_replica IS DISTINCT FROM OLD.native_replica
          OR NEW.native_attempt IS DISTINCT FROM OLD.native_attempt
          OR NEW.native_attempt_uid IS DISTINCT FROM OLD.native_attempt_uid THEN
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
        (id,request_id,revision,generation,job_name,state,claim_epoch,native_replica,native_attempt,
         native_attempt_uid,incarnation_id,lease_expires_at,start_deadline_at,actor,reason_code,exit_code)
        VALUES (NEW.event_id,NEW.request_id,NEW.revision,NEW.generation,NEW.job_name,NEW.state,NEW.claim_epoch,
            NEW.native_replica,NEW.native_attempt,NEW.native_attempt_uid,NEW.incarnation_id,
            NEW.lease_expires_at,NEW.start_deadline_at,NEW.actor,NEW.reason_code,NEW.exit_code);
    RETURN NULL;
END;
$$;
CREATE TRIGGER dispatch_state_event AFTER INSERT OR UPDATE ON atlas_ledger.dispatch_claim
    FOR EACH ROW EXECUTE FUNCTION atlas_ledger.record_dispatch_claim_event();
""",
    """
CREATE FUNCTION atlas_ledger.lock_dispatch_request(request UUID) RETURNS VOID LANGUAGE plpgsql AS $$
BEGIN
    PERFORM 1 FROM atlas_ledger.authority_head WHERE singleton FOR UPDATE;
    PERFORM h.aggregate_id FROM atlas_ledger.aggregate_head h
        JOIN atlas_ledger.dispatch_intent i ON i.work_item_id=h.aggregate_id
        WHERE i.id=request AND h.aggregate_type='work_item' FOR UPDATE OF h;
END;
$$;
CREATE FUNCTION atlas_ledger.expire_dispatch_claim(request UUID) RETURNS BOOLEAN LANGUAGE plpgsql AS $$
BEGIN
    PERFORM atlas_ledger.lock_dispatch_request(request);
    UPDATE atlas_ledger.dispatch_claim SET state='SUCCEEDED',reason_code='committed_completion'
        WHERE request_id=request AND state='RUNNING' AND
            atlas_ledger.dispatch_has_completion(request_id,claim_epoch,incarnation_id);
    IF FOUND THEN RETURN FALSE; END IF;
    UPDATE atlas_ledger.dispatch_claim SET state='FAILED',
        reason_code=CASE state WHEN 'SUBMITTED' THEN 'start_deadline_exceeded' ELSE 'lease_expired' END
        WHERE request_id=request AND (
            (state='SUBMITTED' AND start_deadline_at<=atlas_ledger.dispatch_clock())
            OR (state='RUNNING' AND lease_expires_at<=atlas_ledger.dispatch_clock()));
    RETURN FOUND;
END;
$$;
CREATE FUNCTION atlas_ledger.claim_dispatch(
    request UUID, expected_generation BIGINT, expected_job TEXT,
    expected_replica INTEGER, expected_attempt INTEGER, expected_uid TEXT,
    incarnation UUID, principal TEXT
) RETURNS SETOF atlas_ledger.dispatch_claim LANGUAGE plpgsql AS $$
DECLARE
    current_row atlas_ledger.dispatch_claim%ROWTYPE;
    head atlas_ledger.aggregate_head%ROWTYPE;
BEGIN
    PERFORM atlas_ledger.expire_dispatch_claim(request);
    SELECT * INTO current_row FROM atlas_ledger.dispatch_claim WHERE request_id=request FOR UPDATE;
    IF current_row.request_id IS NULL
       OR (current_row.generation,current_row.job_name,current_row.actor)
          IS DISTINCT FROM (expected_generation,expected_job,principal) THEN
        RETURN;
    END IF;
    -- A lost reply replays the same process claim; never a different process.
    IF current_row.state='RUNNING'
       AND (current_row.native_replica,current_row.native_attempt,current_row.native_attempt_uid,current_row.incarnation_id)
           IS NOT DISTINCT FROM (expected_replica,expected_attempt,expected_uid,incarnation)
       AND current_row.lease_expires_at>atlas_ledger.dispatch_clock() THEN
        RETURN NEXT current_row;
        RETURN;
    END IF;
    -- A same-attempt duplicate loser, an expired lease, a terminal row, or a
    -- different task slot loses without touching the work head.
    IF NOT (
        (current_row.state='SUBMITTED' AND current_row.incarnation_id IS NULL
            AND current_row.native_attempt IS NULL
            AND current_row.start_deadline_at>atlas_ledger.dispatch_clock())
        OR (current_row.state='RUNNING' AND current_row.native_replica=expected_replica
            AND current_row.native_attempt<expected_attempt
            AND current_row.lease_expires_at>atlas_ledger.dispatch_clock())
    ) THEN
        RETURN;
    END IF;
    -- The work head is the only epoch/lease authority; lock it before the claim row.
    SELECT * INTO STRICT head FROM atlas_ledger.aggregate_head
        WHERE aggregate_type='work_item' AND aggregate_id=current_row.work_item_id FOR UPDATE;
    UPDATE atlas_ledger.dispatch_claim SET
        state='RUNNING',
        claim_epoch=head.fencing_token+1,
        incarnation_id=incarnation,
        native_replica=expected_replica,
        native_attempt=expected_attempt,
        native_attempt_uid=expected_uid,
        lease_expires_at=atlas_ledger.dispatch_clock()+make_interval(secs=>atlas_ledger.dispatch_lease_seconds()),
        reason_code=CASE WHEN current_row.state='RUNNING' THEN 'native_takeover' ELSE 'claimed' END
    WHERE request_id=request;
    SELECT * INTO current_row FROM atlas_ledger.dispatch_claim WHERE request_id=request;
    INSERT INTO atlas_ledger.transition
        (id,aggregate_type,aggregate_id,revision,expected_revision,previous_event_id,event,from_state,to_state,
         fencing_token,actor,reason,owner,lease_expires_at,scheduler_job,dispatch_claim_event_id)
        VALUES (gen_random_uuid(),'work_item',head.aggregate_id,head.revision+1,head.revision,head.event_id,
            'claimed',head.state,'claimed',current_row.claim_epoch,principal,current_row.reason_code,
            principal,current_row.lease_expires_at,expected_job,current_row.event_id);
    RETURN NEXT current_row;
END;
$$;
CREATE FUNCTION atlas_ledger.renew_dispatch_claim(
    request UUID, epoch BIGINT, incarnation UUID, principal TEXT
) RETURNS SETOF atlas_ledger.dispatch_claim LANGUAGE plpgsql AS $$
BEGIN
    PERFORM atlas_ledger.lock_dispatch_request(request);
    RETURN QUERY UPDATE atlas_ledger.dispatch_claim SET
        lease_expires_at=atlas_ledger.dispatch_clock()+make_interval(secs=>atlas_ledger.dispatch_lease_seconds()),
        reason_code='heartbeat'
        WHERE request_id=request AND claim_epoch=epoch AND incarnation_id=incarnation AND actor=principal
            AND state='RUNNING' AND lease_expires_at>atlas_ledger.dispatch_clock()
        RETURNING *;
END;
$$;
CREATE FUNCTION atlas_ledger.retry_dispatch_claim(request UUID, principal TEXT)
RETURNS SETOF atlas_ledger.dispatch_claim LANGUAGE plpgsql AS $$
BEGIN
    PERFORM atlas_ledger.expire_dispatch_claim(request);
    RETURN QUERY UPDATE atlas_ledger.dispatch_claim SET state='SUBMITTED',generation=generation+1,
        job_name=atlas_ledger.dispatch_generation_name(base_job_name,generation+1),incarnation_id=NULL,
        native_replica=NULL,native_attempt=NULL,native_attempt_uid=NULL,
        lease_expires_at=NULL,
        exit_code=NULL,
        start_deadline_at=atlas_ledger.dispatch_clock()+make_interval(secs=>atlas_ledger.dispatch_lease_seconds()),
        reason_code='retry_submitted'
        WHERE request_id=request AND state='FAILED' AND actor=principal RETURNING *;
END;
$$;
""",
    """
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
            WHERE i.id=request AND h.owner=i.owner
                AND h.fencing_token>=i.fencing_token AND h.fencing_token=held.claim_epoch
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
        WHERE n.nspname='atlas_ledger' AND c.relkind='r' AND c.relname NOT IN ('migration','schema_migrations')
        ORDER BY c.relname LOOP
        IF NOT EXISTS (SELECT 1 FROM pg_trigger WHERE tgrelid=relation.oid AND tgname='a_dispatch_write_statement') THEN
            EXECUTE format('CREATE TRIGGER a_dispatch_write_statement BEFORE INSERT OR UPDATE OR DELETE '
                'ON atlas_ledger.%I FOR EACH STATEMENT EXECUTE FUNCTION atlas_ledger.check_dispatch_write_statement()',
                relation.relname);
        END IF;
    END LOOP;
END;
$$;
SELECT atlas_ledger.install_dispatch_write_guards();
""",
    """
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
        IF NEW.event IN ('completed','cancelled') THEN
            -- A work completion cites the immutable claim event of the epoch that owns the head.
            IF NEW.reconciliation_observation_id IS NOT NULL OR NEW.aggregate_type<>'work_item' OR NOT EXISTS (
                SELECT 1 FROM atlas_ledger.dispatch_claim_event e
                JOIN atlas_ledger.dispatch_claim d ON d.request_id=e.request_id
                JOIN atlas_ledger.dispatch_intent i ON i.id=d.request_id
                WHERE e.id=NEW.dispatch_claim_event_id AND d.event_id=e.id
                    AND d.work_item_id=NEW.aggregate_id AND e.claim_epoch=prior.fencing_token
                    AND d.claim_epoch=prior.fencing_token
                    AND i.fencing_token<=prior.fencing_token AND i.owner=prior.owner
                    AND NEW.scheduler_job=e.job_name
                    AND ((e.state='SUCCEEDED' AND NEW.event='completed')
                        OR (e.state='CANCELLED' AND NEW.event='cancelled'))
            ) THEN
                RAISE EXCEPTION 'work reconciliation requires current dispatch result' USING ERRCODE='23514';
            END IF;
        ELSIF NEW.event<>'claimed' THEN
            RAISE EXCEPTION 'dispatch claim citations require typed work events' USING ERRCODE='23514';
        END IF;
    END IF;
    IF NEW.reconciliation_observation_id IS NOT NULL THEN
        -- A reconciled terminal or pre-start rejected dispatch retires the work at its head token.
        IF NEW.aggregate_type<>'work_item' OR NEW.event NOT IN ('failed','completed','cancelled','budget_exhausted')
           OR NOT EXISTS (
            SELECT 1 FROM atlas_ledger.dispatch_terminal_result t
            JOIN atlas_ledger.dispatch_observation o ON o.id=t.observation_id AND o.outcome IN ('terminal','rejected')
            JOIN atlas_ledger.dispatch_intent i ON i.id=o.intent_id
            WHERE t.observation_id=NEW.reconciliation_observation_id
                AND i.work_item_id=NEW.aggregate_id AND i.fencing_token<=prior.fencing_token
                AND o.scheduler_job=NEW.scheduler_job
                AND (t.outcome<>'succeeded' OR EXISTS (
                    SELECT 1 FROM atlas_ledger.stage_completion c WHERE c.run_id=i.run_id
                        AND c.work_item_id=i.work_item_id AND c.fencing_token=prior.fencing_token))
                AND NEW.event=(CASE t.outcome WHEN 'succeeded' THEN 'completed'
                    WHEN 'exhausted' THEN 'budget_exhausted' WHEN 'cancelled' THEN 'cancelled' ELSE 'failed' END)
           ) THEN
            RAISE EXCEPTION 'reconciliation must cite matching terminal dispatch' USING ERRCODE='23514';
        END IF;
    END IF;
    IF NEW.event='claimed' AND NEW.dispatch_claim_event_id IS NULL AND EXISTS (
        SELECT 1 FROM atlas_ledger.dispatch_claim d WHERE d.work_item_id=NEW.aggregate_id
        AND ((d.state='RUNNING' AND d.lease_expires_at>atlas_ledger.dispatch_clock())
            OR (d.state='SUBMITTED' AND d.start_deadline_at>atlas_ledger.dispatch_clock()))
    ) THEN
        RAISE EXCEPTION 'dispatch claim still owns this work' USING ERRCODE='40001';
    END IF;
    IF NEW.event='claimed' THEN
        IF NEW.dispatch_claim_event_id IS NULL THEN
            IF NEW.owner IS NULL OR NEW.actor IS DISTINCT FROM NEW.owner
               OR NEW.fencing_token<=prior.fencing_token
               OR (prior.owner IS NOT NULL AND prior.lease_expires_at>atlas_ledger.dispatch_clock()) THEN
                RAISE EXCEPTION 'claim is stale or already held' USING ERRCODE='40001';
            END IF;
        ELSE
            -- A dispatch claim cites its current live claim event and mirrors the head token.
            IF NOT EXISTS (
                SELECT 1 FROM atlas_ledger.dispatch_claim_event e
                JOIN atlas_ledger.dispatch_claim d ON d.request_id=e.request_id AND d.event_id=e.id
                JOIN atlas_ledger.dispatch_intent i ON i.id=d.request_id
                WHERE e.id=NEW.dispatch_claim_event_id AND d.state='RUNNING'
                    AND d.lease_expires_at>atlas_ledger.dispatch_clock()
                    AND d.claim_epoch=e.claim_epoch AND d.claim_epoch=NEW.fencing_token
                    AND d.work_item_id=NEW.aggregate_id AND i.fencing_token<=prior.fencing_token
                    AND NEW.owner=d.actor AND NEW.actor=d.actor
            ) THEN
                RAISE EXCEPTION 'claim is stale or already held' USING ERRCODE='40001';
            END IF;
            IF prior.owner IS NOT NULL AND prior.lease_expires_at>atlas_ledger.dispatch_clock() THEN
                IF prior.owner IS DISTINCT FROM NEW.actor THEN
                    RAISE EXCEPTION 'claim is stale or already held' USING ERRCODE='40001';
                END IF;
                IF EXISTS (SELECT 1 FROM atlas_ledger.transition prior_t
                    WHERE prior_t.id=prior.event_id AND prior_t.dispatch_claim_event_id IS NOT NULL) THEN
                    -- Superseding a live dispatch lease requires the strictly higher native attempt.
                    IF NOT EXISTS (
                        SELECT 1 FROM atlas_ledger.dispatch_claim_event prior_e
                        JOIN atlas_ledger.transition prior_t ON prior_t.dispatch_claim_event_id=prior_e.id
                        JOIN atlas_ledger.dispatch_claim_event e ON e.id=NEW.dispatch_claim_event_id
                        WHERE prior_t.id=prior.event_id
                            AND prior_e.native_replica=e.native_replica
                            AND prior_e.native_attempt<e.native_attempt
                    ) THEN
                        RAISE EXCEPTION 'dispatch claim must advance its native attempt' USING ERRCODE='40001';
                    END IF;
                END IF;
            END IF;
        END IF;
    ELSIF NEW.fencing_token<>prior.fencing_token THEN
        RAISE EXCEPTION 'stale fencing token' USING ERRCODE='40001';
    ELSIF prior.owner IS NOT NULL AND NOT reconciled THEN
        IF NEW.actor<>prior.owner OR prior.lease_expires_at<atlas_ledger.dispatch_clock() THEN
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

-- Dispatched runs write under the current unified head token, which only
-- advances above the sealed intent token through a live claim or takeover.
CREATE OR REPLACE FUNCTION atlas_ledger.check_run_dispatch_fence() RETURNS TRIGGER LANGUAGE plpgsql AS $$
BEGIN
    IF EXISTS (
        SELECT 1 FROM atlas_ledger.dispatch_intent i
        JOIN atlas_ledger.aggregate_head h ON h.aggregate_type='work_item' AND h.aggregate_id=i.work_item_id
        WHERE i.run_id=NEW.run_id
            AND (i.work_item_id,i.owner) IS DISTINCT FROM (NEW.work_item_id,NEW.owner)
    ) OR EXISTS (SELECT 1 FROM atlas_ledger.dispatch_intent i WHERE i.run_id=NEW.run_id
        AND NEW.fencing_token<i.fencing_token) THEN
        RAISE EXCEPTION 'run belongs to another dispatch fence' USING ERRCODE='40001';
    END IF;
    RETURN NEW;
END;
$$;

CREATE OR REPLACE FUNCTION atlas_ledger.check_work_fence() RETURNS TRIGGER LANGUAGE plpgsql AS $$
DECLARE held atlas_ledger.aggregate_head%ROWTYPE; dispatch atlas_ledger.dispatch_claim%ROWTYPE;BEGIN
    SELECT * INTO STRICT held FROM atlas_ledger.aggregate_head
        WHERE aggregate_type='work_item' AND aggregate_id=NEW.work_item_id FOR UPDATE;
    IF TG_TABLE_NAME='dispatch_attempt' THEN
        SELECT * INTO dispatch FROM atlas_ledger.dispatch_claim WHERE request_id=NEW.intent_id;
    ELSE
        SELECT * INTO dispatch FROM atlas_ledger.dispatch_claim WHERE run_id=NEW.run_id;
    END IF;
    IF dispatch.request_id IS NOT NULL THEN
        PERFORM atlas_ledger.require_dispatch_fence(dispatch.request_id,
            nullif(current_setting('atlas.claim_epoch',TRUE),'')::bigint,
            nullif(current_setting('atlas.claim_incarnation',TRUE),'')::uuid,NEW.owner);
    END IF;
    IF held.owner IS DISTINCT FROM NEW.owner OR held.fencing_token<>NEW.fencing_token
       OR (dispatch.request_id IS NULL AND
           (held.lease_expires_at IS NULL OR held.lease_expires_at<atlas_ledger.dispatch_clock())) THEN
        RAISE EXCEPTION 'stale output or completion fence' USING ERRCODE='40001';
    END IF;
    RETURN NEW;
END;
$$;
""",
    """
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
""",
    """
CREATE FUNCTION atlas_ledger.complete_dispatch_claim(request UUID, epoch BIGINT, incarnation UUID, principal TEXT)
RETURNS BOOLEAN LANGUAGE plpgsql AS $$
BEGIN
    PERFORM atlas_ledger.lock_dispatch_request(request);
    UPDATE atlas_ledger.dispatch_claim SET state='SUCCEEDED',reason_code='committed_completion'
        WHERE request_id=request AND state='RUNNING' AND claim_epoch=epoch
            AND incarnation_id=incarnation AND actor=principal
            AND atlas_ledger.dispatch_has_completion(request_id,claim_epoch,incarnation_id);
    IF FOUND THEN RETURN TRUE; END IF;
    RETURN EXISTS (SELECT 1 FROM atlas_ledger.dispatch_claim WHERE request_id=request AND state='SUCCEEDED'
        AND claim_epoch=epoch AND incarnation_id=incarnation AND actor=principal);
END;
$$;
CREATE FUNCTION atlas_ledger.fail_dispatch_claim(
    request UUID, epoch BIGINT, incarnation UUID, principal TEXT, child_exit_code INTEGER
) RETURNS BOOLEAN LANGUAGE plpgsql AS $$
BEGIN
    PERFORM atlas_ledger.require_dispatch_fence(request,epoch,incarnation,principal);
    IF child_exit_code=0 OR child_exit_code IS NULL THEN
        RAISE EXCEPTION 'failure requires an observed nonzero child exit' USING ERRCODE='23514';
    END IF;
    IF atlas_ledger.dispatch_has_completion(request,epoch,incarnation) THEN
        RAISE EXCEPTION 'committed completion must be reconciled as success' USING ERRCODE='23514';
    END IF;
    UPDATE atlas_ledger.dispatch_claim SET state='FAILED',reason_code='child_exit_nonzero',exit_code=child_exit_code
        WHERE request_id=request AND state='RUNNING' AND claim_epoch=epoch AND incarnation_id=incarnation AND actor=principal;
    RETURN FOUND;
END;
$$;
""",
)


def upgrade(connection: Connection) -> None:
    for statement in STATEMENTS:
        connection.exec_driver_sql(statement)
