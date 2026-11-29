-- Scratch experiment controls; never installed in the serving database.
CREATE SCHEMA atlas_recovery;
CREATE TABLE atlas_recovery.run (
    id UUID PRIMARY KEY,
    manifest_sha256 atlas_ledger.sha256 NOT NULL,
    code_revision TEXT NOT NULL,
    code_tree_sha256 atlas_ledger.sha256 NOT NULL,
    runtime_image TEXT NOT NULL,
    workspace_uri TEXT NOT NULL,
    workspace_version TEXT NOT NULL,
    workspace_sha256 atlas_ledger.sha256 NOT NULL,
    runtime_build_uri TEXT NOT NULL,
    runtime_build_version TEXT NOT NULL,
    runtime_build_sha256 atlas_ledger.sha256 NOT NULL,
    workspace_bytes BIGINT NOT NULL CHECK (workspace_bytes BETWEEN 1 AND 26214400),
    payload_root TEXT NOT NULL,
    started_at TIMESTAMPTZ NOT NULL,
    deadline TIMESTAMPTZ NOT NULL,
    cpu_budget_milliseconds BIGINT NOT NULL CHECK (cpu_budget_milliseconds BETWEEN 1 AND 22644000),
    prior_build_job_name TEXT NOT NULL,
    prior_build_attempt_uid TEXT NOT NULL CHECK (btrim(prior_build_attempt_uid)<>''),
    prior_build_submitted_at TIMESTAMPTZ NOT NULL,
    prior_build_terminal_at TIMESTAMPTZ NOT NULL,
    prior_build_observed_at TIMESTAMPTZ NOT NULL,
    prior_build_cpu_millicores BIGINT NOT NULL CHECK (prior_build_cpu_millicores=1000),
    prior_build_terminal_reason TEXT NOT NULL CHECK (btrim(prior_build_terminal_reason)<>''),
    prior_build_metering_state TEXT NOT NULL CHECK (prior_build_metering_state='unavailable'),
    prior_build_cpu_milliseconds_bound BIGINT GENERATED ALWAYS AS
        (ceil(extract(epoch FROM (prior_build_terminal_at-prior_build_submitted_at))
              *prior_build_cpu_millicores)::bigint) STORED,
    completed_build_cpu_milliseconds BIGINT NOT NULL CHECK (completed_build_cpu_milliseconds>=0),
    runtime_cpu_milliseconds BIGINT NOT NULL CHECK (runtime_cpu_milliseconds>=0),
    failed_recovery_cpu_milliseconds BIGINT NOT NULL CHECK (failed_recovery_cpu_milliseconds>=0),
    metered_failure_cpu_milliseconds BIGINT NOT NULL CHECK (metered_failure_cpu_milliseconds>=0),
    fresh_image_cpu_milliseconds BIGINT NOT NULL CHECK (fresh_image_cpu_milliseconds>=0),
    image_root_job_name TEXT NOT NULL,
    image_build_job_name TEXT NOT NULL,
    image_push_job_name TEXT NOT NULL,
    CHECK (image_root_job_name='/benfeuer/atlas-db-recovery-dba5aaeb0d-r1-runtime-build-r4'),
    CHECK (image_build_job_name LIKE image_root_job_name || '/taskforge-image-build-%'
        AND substring(image_build_job_name from length(image_root_job_name)+2) NOT LIKE '%/%'),
    CHECK (image_push_job_name LIKE image_root_job_name || '/taskforge-image-push-%'
        AND substring(image_push_job_name from length(image_root_job_name)+2) NOT LIKE '%/%'),
    CHECK (image_build_job_name<>image_push_job_name),
    UNIQUE (id,image_root_job_name,image_build_job_name,image_push_job_name),
    preparation_cpu_milliseconds BIGINT NOT NULL
        CHECK (preparation_cpu_milliseconds=prior_build_cpu_milliseconds_bound+completed_build_cpu_milliseconds
            +runtime_cpu_milliseconds+failed_recovery_cpu_milliseconds+metered_failure_cpu_milliseconds
            +fresh_image_cpu_milliseconds),
    max_cpu_millicores BIGINT NOT NULL CHECK (max_cpu_millicores BETWEEN 1 AND 6000),
    max_memory_bytes BIGINT NOT NULL CHECK (max_memory_bytes BETWEEN 1 AND 10737418240),
    max_workloads INTEGER NOT NULL CHECK (max_workloads BETWEEN 1 AND 5),
    max_concurrent_workloads INTEGER NOT NULL CHECK (max_concurrent_workloads BETWEEN 1 AND 2),
    UNIQUE (id,code_revision,code_tree_sha256,runtime_image),
    CHECK (prior_build_submitted_at<=prior_build_terminal_at AND prior_build_terminal_at<=prior_build_observed_at),
    CHECK (deadline>started_at AND deadline<=started_at+interval '45 minutes')
);
CREATE TABLE atlas_recovery.prior_build_attempt (
    run_id UUID NOT NULL REFERENCES atlas_recovery.run,
    kind TEXT NOT NULL CHECK (kind IN ('root','build')),
    job_name TEXT NOT NULL,
    task_name TEXT NOT NULL,
    attempt_uid TEXT NOT NULL CHECK (btrim(attempt_uid)<>''),
    cpu_millicores BIGINT NOT NULL,
    started_at TIMESTAMPTZ NOT NULL,
    finished_at TIMESTAMPTZ NOT NULL,
    observed_at TIMESTAMPTZ NOT NULL,
    allocated_cpu_milliseconds BIGINT GENERATED ALWAYS AS
        (ceil(extract(epoch FROM (finished_at-started_at))*cpu_millicores)::bigint) STORED,
    PRIMARY KEY (run_id,kind),
    CHECK (cpu_millicores=CASE kind WHEN 'root' THEN 1000 ELSE 2000 END),
    CHECK (task_name=job_name || '/0'),
    CHECK (started_at<=finished_at AND finished_at<=observed_at)
);
CREATE FUNCTION atlas_recovery.check_prior_build_attempts() RETURNS TRIGGER LANGUAGE plpgsql AS $$
DECLARE subject UUID; expected BIGINT; observed BIGINT; attempts BIGINT;
BEGIN
    IF TG_TABLE_NAME='run' THEN
        subject=NEW.id;
    ELSE
        subject=NEW.run_id;
    END IF;
    SELECT completed_build_cpu_milliseconds INTO STRICT expected FROM atlas_recovery.run WHERE id=subject;
    SELECT count(*),sum(allocated_cpu_milliseconds) INTO attempts,observed
        FROM atlas_recovery.prior_build_attempt WHERE run_id=subject;
    IF attempts<>2 OR observed<>expected THEN
        RAISE EXCEPTION 'prior R2 native attempts must match the reserved allocation' USING ERRCODE='23514';
    END IF;
    RETURN NULL;
END $$;
CREATE CONSTRAINT TRIGGER prior_build_complete AFTER INSERT ON atlas_recovery.run
    DEFERRABLE INITIALLY DEFERRED FOR EACH ROW EXECUTE FUNCTION atlas_recovery.check_prior_build_attempts();
CREATE CONSTRAINT TRIGGER prior_build_complete AFTER INSERT ON atlas_recovery.prior_build_attempt
    DEFERRABLE INITIALLY DEFERRED FOR EACH ROW EXECUTE FUNCTION atlas_recovery.check_prior_build_attempts();
CREATE TABLE atlas_recovery.job (
    name TEXT PRIMARY KEY,
    run_id UUID NOT NULL REFERENCES atlas_recovery.run,
    kind TEXT NOT NULL CHECK (kind IN ('postgres','control','workload','refused')),
    case_name TEXT UNIQUE,
    cpu_millicores BIGINT NOT NULL CHECK (cpu_millicores>0),
    memory_bytes BIGINT NOT NULL CHECK (memory_bytes>0),
    disk_bytes BIGINT NOT NULL CHECK (disk_bytes>=0),
    timeout_seconds BIGINT NOT NULL CHECK (timeout_seconds>0),
    failure_retries INTEGER NOT NULL CHECK (failure_retries>=0),
    maximum_runtime_seconds BIGINT NOT NULL CHECK (maximum_runtime_seconds>=0),
    UNIQUE (name,cpu_millicores),
    CHECK ((kind='refused')=(maximum_runtime_seconds=0))
);
CREATE TABLE atlas_recovery.permit (
    job_name TEXT PRIMARY KEY REFERENCES atlas_recovery.job,
    granted_at TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp()
);
CREATE TABLE atlas_recovery.terminal (
    job_name TEXT PRIMARY KEY REFERENCES atlas_recovery.permit,
    state TEXT NOT NULL CHECK (state IN ('SUCCEEDED','FAILED','WORKER_FAILED','UNSCHEDULABLE','KILLED')),
    observed_at TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp()
);
CREATE TABLE atlas_recovery.workload_release (
    job_name TEXT PRIMARY KEY REFERENCES atlas_recovery.permit,
    released_at TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp()
);
CREATE TABLE atlas_recovery.cpu_observation (
    job_name TEXT NOT NULL REFERENCES atlas_recovery.job,
    task_name TEXT NOT NULL,
    attempt_uid TEXT NOT NULL CHECK (btrim(attempt_uid)<>''),
    cpu_millicores BIGINT NOT NULL CHECK (cpu_millicores>0),
    started_at TIMESTAMPTZ NOT NULL,
    finished_at TIMESTAMPTZ,
    observed_at TIMESTAMPTZ NOT NULL,
    PRIMARY KEY (job_name,task_name,attempt_uid,observed_at),
    FOREIGN KEY (job_name,cpu_millicores) REFERENCES atlas_recovery.job(name,cpu_millicores),
    CHECK (task_name LIKE job_name || '/%'),
    CHECK (observed_at>=started_at),
    CHECK (finished_at IS NULL OR finished_at BETWEEN started_at AND observed_at)
);
CREATE TABLE atlas_recovery.assertion (
    run_id UUID NOT NULL REFERENCES atlas_recovery.run,
    assertion_key TEXT NOT NULL,
    recorded_at TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp(),
    outcome TEXT NOT NULL CHECK (outcome IN ('passed','failed','unpassed')),
    reason_code TEXT NOT NULL CHECK (btrim(reason_code)<>''),
    observed_count BIGINT,
    expected_count BIGINT,
    intent_id UUID REFERENCES atlas_ledger.dispatch_intent,
    PRIMARY KEY (run_id,assertion_key)
);

CREATE FUNCTION atlas_recovery.check_reservation() RETURNS TRIGGER LANGUAGE plpgsql AS $$
DECLARE config atlas_recovery.run; reserved BIGINT;
BEGIN
    SELECT * INTO STRICT config FROM atlas_recovery.run WHERE id=NEW.run_id FOR UPDATE;
    SELECT COALESCE(sum(cpu_millicores*maximum_runtime_seconds),0) INTO reserved
        FROM atlas_recovery.job WHERE run_id=NEW.run_id;
    IF reserved+NEW.cpu_millicores*NEW.maximum_runtime_seconds+config.preparation_cpu_milliseconds
        >config.cpu_budget_milliseconds THEN
        RAISE EXCEPTION 'approved cumulative CPU-hour cap exceeded' USING ERRCODE='23514';
    END IF;
    RETURN NEW;
END $$;
CREATE TRIGGER reserve_cpu BEFORE INSERT ON atlas_recovery.job
    FOR EACH ROW EXECUTE FUNCTION atlas_recovery.check_reservation();

CREATE FUNCTION atlas_recovery.check_permit() RETURNS TRIGGER LANGUAGE plpgsql AS $$
DECLARE requested atlas_recovery.job; config atlas_recovery.run;
    active_cpu BIGINT; active_memory BIGINT; active_workloads BIGINT; total_workloads BIGINT;
BEGIN
    SELECT * INTO STRICT requested FROM atlas_recovery.job WHERE name=NEW.job_name;
    SELECT * INTO STRICT config FROM atlas_recovery.run WHERE id=requested.run_id FOR UPDATE;
    IF clock_timestamp()>=config.deadline OR requested.kind='refused' THEN
        RAISE EXCEPTION 'deadline or refusal forbids submission' USING ERRCODE='23514';
    END IF;
    SELECT COALESCE(sum(j.cpu_millicores),0),COALESCE(sum(j.memory_bytes),0),
        count(*) FILTER (WHERE j.kind='workload')
        INTO active_cpu,active_memory,active_workloads FROM atlas_recovery.job j
        JOIN atlas_recovery.permit p ON p.job_name=j.name
        LEFT JOIN atlas_recovery.terminal t ON t.job_name=j.name
        WHERE j.run_id=requested.run_id AND t.job_name IS NULL;
    SELECT count(*) INTO total_workloads FROM atlas_recovery.job j
        JOIN atlas_recovery.permit p ON p.job_name=j.name
        WHERE j.run_id=requested.run_id AND j.kind='workload';
    IF active_cpu+requested.cpu_millicores>config.max_cpu_millicores
        OR active_memory+requested.memory_bytes>config.max_memory_bytes
        OR (requested.kind='workload' AND (active_workloads>=config.max_concurrent_workloads
            OR total_workloads>=config.max_workloads)) THEN
        RAISE EXCEPTION 'gate concurrency or workload limit exceeded' USING ERRCODE='23514';
    END IF;
    RETURN NEW;
END $$;
CREATE TRIGGER bounded_permit BEFORE INSERT ON atlas_recovery.permit
    FOR EACH ROW EXECUTE FUNCTION atlas_recovery.check_permit();

-- Install only in this disposable gate DB. Existing pre-marker validation runs
-- first; marker and quota are committed together or both are rolled back.
CREATE FUNCTION atlas_recovery.reserve_dispatch_permit() RETURNS TRIGGER LANGUAGE plpgsql AS $$
DECLARE requested atlas_recovery.job; config atlas_recovery.run;
BEGIN
    SELECT j.* INTO STRICT requested FROM atlas_recovery.job j
        JOIN atlas_ledger.dispatch_descriptor d ON d.scheduler_job_name=j.name
        WHERE d.intent_id=NEW.intent_id;
    SELECT * INTO STRICT config FROM atlas_recovery.run WHERE id=requested.run_id FOR UPDATE;
    IF clock_timestamp()>=config.deadline OR requested.kind<>'workload'
        OR EXISTS (SELECT 1 FROM atlas_recovery.terminal WHERE job_name=requested.name) THEN
        RAISE EXCEPTION 'recovery dispatch is expired, refused or terminal' USING ERRCODE='23514';
    END IF;
    IF NOT EXISTS (SELECT 1 FROM atlas_recovery.permit WHERE job_name=requested.name) THEN
        INSERT INTO atlas_recovery.permit(job_name) VALUES(requested.name);
    END IF;
    RETURN NEW;
END $$;
CREATE TRIGGER zz_recovery_dispatch_permit BEFORE INSERT ON atlas_ledger.dispatch_attempt
    FOR EACH ROW EXECUTE FUNCTION atlas_recovery.reserve_dispatch_permit();

CREATE TABLE atlas_recovery.runtime_build (
    run_id UUID PRIMARY KEY REFERENCES atlas_recovery.run,
    code_revision TEXT NOT NULL,
    code_tree_sha256 atlas_ledger.sha256 NOT NULL,
    image TEXT NOT NULL,
    consumer_code_revision TEXT NOT NULL,
    consumer_code_tree_sha256 atlas_ledger.sha256 NOT NULL,
    consumer_context_archive_sha256 atlas_ledger.sha256 NOT NULL,
    producer_normalized_sha256 atlas_ledger.sha256 NOT NULL,
    consumer_normalized_sha256 atlas_ledger.sha256 NOT NULL,
    CHECK (producer_normalized_sha256=consumer_normalized_sha256),
    context_archive_sha256 atlas_ledger.sha256 NOT NULL,
    context_archive_bytes BIGINT NOT NULL CHECK (context_archive_bytes>0),
    context_file_count BIGINT NOT NULL CHECK (context_file_count>0),
    context_build_digest TEXT NOT NULL,
    uv_lock_sha256 atlas_ledger.sha256 NOT NULL,
    build_job_name TEXT NOT NULL,
    push_job_name TEXT NOT NULL,
    root_job_name TEXT NOT NULL,
    seconds_to_built DOUBLE PRECISION NOT NULL CHECK (seconds_to_built>=0),
    seconds_total DOUBLE PRECISION NOT NULL CHECK (seconds_total>=seconds_to_built),
    FOREIGN KEY (run_id,consumer_code_revision,consumer_code_tree_sha256,image)
        REFERENCES atlas_recovery.run(id,code_revision,code_tree_sha256,runtime_image),
    FOREIGN KEY (run_id,root_job_name,build_job_name,push_job_name)
        REFERENCES atlas_recovery.run(id,image_root_job_name,image_build_job_name,image_push_job_name)
);
CREATE TABLE atlas_recovery.runtime_metering (
    run_id UUID NOT NULL REFERENCES atlas_recovery.runtime_build,
    kind TEXT NOT NULL CHECK (kind IN ('build','push','root')),
    job_name TEXT NOT NULL,
    state TEXT NOT NULL CHECK (state IN ('complete','partial','unavailable')),
    cpu_millicores BIGINT NOT NULL CHECK (cpu_millicores>0),
    allocated_cpu_milliseconds BIGINT CHECK (allocated_cpu_milliseconds>=0),
    PRIMARY KEY (run_id,kind),
    UNIQUE (run_id,job_name,cpu_millicores),
    CHECK ((state='complete')=(allocated_cpu_milliseconds IS NOT NULL))
);
CREATE TABLE atlas_recovery.runtime_attempt (
    run_id UUID NOT NULL,
    job_name TEXT NOT NULL,
    task_name TEXT NOT NULL,
    attempt_uid TEXT NOT NULL,
    cpu_millicores BIGINT NOT NULL,
    started_at TIMESTAMPTZ NOT NULL,
    finished_at TIMESTAMPTZ,
    observed_at TIMESTAMPTZ NOT NULL,
    PRIMARY KEY (run_id,job_name,attempt_uid,observed_at),
    FOREIGN KEY (run_id,job_name,cpu_millicores)
        REFERENCES atlas_recovery.runtime_metering(run_id,job_name,cpu_millicores),
    CHECK (task_name LIKE job_name || '/%'),
    CHECK (observed_at>=started_at),
    CHECK (finished_at IS NULL OR finished_at BETWEEN started_at AND observed_at)
);

-- Reuse the installed ledger's append-only mutation guard for scratch facts.
DO $$
DECLARE item RECORD;
BEGIN
    FOR item IN SELECT tablename FROM pg_tables WHERE schemaname='atlas_recovery' LOOP
        EXECUTE format('CREATE TRIGGER immutable_fact BEFORE UPDATE OR DELETE ON atlas_recovery.%I '
            'FOR EACH ROW EXECUTE FUNCTION atlas_ledger.reject_mutation()',item.tablename);
    END LOOP;
END $$;
