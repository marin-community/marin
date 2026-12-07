-- Scratch-only typed native history; installed before the common immutability guard.
CREATE TABLE atlas_recovery.history_attempt (
    run_id UUID NOT NULL REFERENCES atlas_recovery.run,
    category TEXT NOT NULL CHECK (category IN ('runtime','failed_recovery','metered_failure','current_runtime')),
    job_name TEXT NOT NULL,
    task_name TEXT NOT NULL,
    attempt_uid TEXT NOT NULL CHECK (btrim(attempt_uid)<>''),
    cpu_millicores BIGINT NOT NULL CHECK (cpu_millicores IN (1000,2000)),
    started_at TIMESTAMPTZ NOT NULL,
    finished_at TIMESTAMPTZ NOT NULL,
    observed_at TIMESTAMPTZ NOT NULL,
    allocated_cpu_milliseconds BIGINT GENERATED ALWAYS AS
        (ceil(extract(epoch FROM (finished_at-started_at))*cpu_millicores)::bigint) STORED,
    PRIMARY KEY (run_id,job_name,attempt_uid),
    CHECK (category='current_runtime' OR (category,job_name,attempt_uid,cpu_millicores) IN (
        ('runtime','/benfeuer/atlas-db-recovery-dba5aaeb0d-r1-runtime-build-r3','0385582e05f0f937',1000),
        ('runtime','/benfeuer/atlas-db-recovery-dba5aaeb0d-r1-runtime-build-r3/taskforge-image-build-be05f3edd3f2','6ed8030bcd037619',2000),
        ('runtime','/benfeuer/atlas-db-recovery-dba5aaeb0d-r1-runtime-build-r3/taskforge-image-push-be05f3edd3f2','ba6aaa6654d680d2',2000),
        ('failed_recovery','/benfeuer/atlas-db-recovery-dba5aaeb0d-r1-pg','a342f3f46647cf5c',2000),
        ('failed_recovery','/benfeuer/atlas-db-recovery-dba5aaeb0d-r1-control','8251905a60661fac',2000),
        ('failed_recovery','/benfeuer/atlas-db-recovery-dba5aaeb0d-r1-control','361a1cf9b699d8da',2000),
        ('metered_failure','/benfeuer/atlas-db-recovery-dba5aaeb0d-r1-pg-r2','51cb6936f946da57',2000),
        ('metered_failure','/benfeuer/atlas-db-recovery-dba5aaeb0d-r1-control-r2','d22873bd87d589e4',2000),
        ('metered_failure','/benfeuer/atlas-db-recovery-dba5aaeb0d-r1-control-r2','d8e8a9a79692a125',2000))),
    CHECK (task_name=job_name || '/0'),
    CHECK (started_at<=finished_at AND finished_at<=observed_at)
);
CREATE UNIQUE INDEX one_current_runtime_attempt ON atlas_recovery.history_attempt(run_id,job_name)
    WHERE category='current_runtime';
CREATE FUNCTION atlas_recovery.check_current_runtime_subject() RETURNS TRIGGER LANGUAGE plpgsql AS $$
DECLARE config atlas_recovery.run; expected_cpu BIGINT; maximum BIGINT;
BEGIN
    IF NEW.category<>'current_runtime' THEN RETURN NEW; END IF;
    SELECT * INTO STRICT config FROM atlas_recovery.run WHERE id=NEW.run_id;
    IF NEW.job_name=config.image_root_job_name THEN
        expected_cpu=1000; maximum=2700000;
    ELSIF NEW.job_name IN (config.image_build_job_name,config.image_push_job_name) THEN
        expected_cpu=2000; maximum=2160000;
    ELSE
        RAISE EXCEPTION 'fresh image observation has a foreign subject' USING ERRCODE='23514';
    END IF;
    IF NEW.cpu_millicores<>expected_cpu
        OR ceil(extract(epoch FROM (NEW.finished_at-NEW.started_at))*expected_cpu)>maximum THEN
        RAISE EXCEPTION 'fresh image observation exceeds its allocation contract' USING ERRCODE='23514';
    END IF;
    RETURN NEW;
END $$;
CREATE TRIGGER current_runtime_subject BEFORE INSERT ON atlas_recovery.history_attempt
    FOR EACH ROW EXECUTE FUNCTION atlas_recovery.check_current_runtime_subject();
CREATE TABLE atlas_recovery.failed_root_window (
    run_id UUID NOT NULL REFERENCES atlas_recovery.run,
    job_name TEXT NOT NULL,
    submitted_at TIMESTAMPTZ NOT NULL,
    terminal_at TIMESTAMPTZ NOT NULL,
    observed_at TIMESTAMPTZ NOT NULL,
    cpu_milliseconds_bound BIGINT GENERATED ALWAYS AS
        (ceil(extract(epoch FROM (terminal_at-submitted_at))*2000)::bigint) STORED,
    PRIMARY KEY (run_id,job_name),
    CHECK (job_name IN ('/benfeuer/atlas-db-recovery-dba5aaeb0d-r1-pg','/benfeuer/atlas-db-recovery-dba5aaeb0d-r1-control')),
    CHECK (submitted_at<=terminal_at AND terminal_at<=observed_at)
);
CREATE FUNCTION atlas_recovery.check_history() RETURNS TRIGGER LANGUAGE plpgsql AS $$
DECLARE subject UUID; config atlas_recovery.run; runtime_total BIGINT; failures BIGINT;
    runtime_count BIGINT; failure_count BIGINT; windows BIGINT; bound BIGINT;
    metered_count BIGINT; metered_total BIGINT; current_count BIGINT; current_total BIGINT;
BEGIN
    IF TG_TABLE_NAME='run' THEN subject=NEW.id; ELSE subject=NEW.run_id; END IF;
    SELECT * INTO STRICT config FROM atlas_recovery.run WHERE id=subject;
    SELECT count(*) FILTER (WHERE category='runtime'),
        sum(allocated_cpu_milliseconds) FILTER (WHERE category='runtime'),
        count(*) FILTER (WHERE category='failed_recovery'),
        sum(allocated_cpu_milliseconds) FILTER (WHERE category='failed_recovery')
        INTO runtime_count,runtime_total,failure_count,failures
        FROM atlas_recovery.history_attempt WHERE run_id=subject;
    SELECT count(*),sum(cpu_milliseconds_bound) INTO windows,bound
        FROM atlas_recovery.failed_root_window WHERE run_id=subject;
    SELECT count(*),sum(allocated_cpu_milliseconds) INTO metered_count,metered_total
        FROM atlas_recovery.history_attempt WHERE run_id=subject AND category='metered_failure';
    SELECT count(*),sum(allocated_cpu_milliseconds) INTO current_count,current_total
        FROM atlas_recovery.history_attempt WHERE run_id=subject AND category='current_runtime';
    IF runtime_count<>3 OR failure_count<>3 OR windows<>2 OR metered_count<>3 OR current_count<>3
        OR current_total<>config.fresh_image_cpu_milliseconds
        OR metered_total<>config.metered_failure_cpu_milliseconds
        OR runtime_total<>config.runtime_cpu_milliseconds OR bound<>config.failed_recovery_cpu_milliseconds
        OR failures>bound OR EXISTS (
            SELECT 1 FROM atlas_recovery.history_attempt a
            LEFT JOIN atlas_recovery.failed_root_window w USING (run_id,job_name)
            WHERE a.run_id=subject AND a.category='failed_recovery'
              AND (w.job_name IS NULL OR a.started_at<w.submitted_at OR a.finished_at>w.terminal_at)) THEN
        RAISE EXCEPTION 'native historical allocation evidence is incomplete or undercharged' USING ERRCODE='23514';
    END IF;
    RETURN NULL;
END $$;
CREATE CONSTRAINT TRIGGER native_history_complete AFTER INSERT ON atlas_recovery.run
    DEFERRABLE INITIALLY DEFERRED FOR EACH ROW EXECUTE FUNCTION atlas_recovery.check_history();
CREATE CONSTRAINT TRIGGER native_history_complete AFTER INSERT ON atlas_recovery.history_attempt
    DEFERRABLE INITIALLY DEFERRED FOR EACH ROW EXECUTE FUNCTION atlas_recovery.check_history();
CREATE CONSTRAINT TRIGGER native_history_complete AFTER INSERT ON atlas_recovery.failed_root_window
    DEFERRABLE INITIALLY DEFERRED FOR EACH ROW EXECUTE FUNCTION atlas_recovery.check_history();
DO $$ DECLARE name TEXT; BEGIN
    FOREACH name IN ARRAY ARRAY['history_attempt','failed_root_window'] LOOP
        EXECUTE format('CREATE TRIGGER immutable_fact BEFORE UPDATE OR DELETE ON atlas_recovery.%I '
            'FOR EACH ROW EXECUTE FUNCTION atlas_ledger.reject_mutation()',name);
    END LOOP;
END $$;
