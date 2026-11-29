DO $$
BEGIN
    IF EXISTS (SELECT 1 FROM atlas_ledger.dispatch_intent i WHERE NOT EXISTS (
        SELECT 1 FROM atlas_ledger.dispatch_observation o JOIN atlas_ledger.dispatch_terminal_result t
            ON t.observation_id=o.id WHERE o.intent_id=i.id
    )) THEN
        RAISE EXCEPTION 'resolve legacy open dispatch intents before migration 2' USING ERRCODE='23514';
    END IF;
END;
$$;

CREATE TABLE atlas_ledger.dispatch_descriptor (
    intent_id UUID PRIMARY KEY REFERENCES atlas_ledger.dispatch_intent,
    contract_version INTEGER NOT NULL CHECK (contract_version=1),
    scheduler_job_name TEXT NOT NULL CHECK (scheduler_job_name ~ '^/[^[:space:]/]+(/[^[:space:]/]+)+$'),
    workspace_artifact_id UUID NOT NULL REFERENCES atlas_ledger.artifact,
    environment_definition_id UUID REFERENCES atlas_ledger.environment_image_definition,
    cpu_millicores BIGINT NOT NULL CHECK (cpu_millicores>0),
    memory_bytes BIGINT NOT NULL CHECK (memory_bytes>0),
    disk_bytes BIGINT NOT NULL CHECK (disk_bytes>=0),
    gpu_count INTEGER NOT NULL CHECK (gpu_count>=0),
    gpu_kind TEXT,
    region TEXT NOT NULL CHECK (btrim(region)<>''),
    container_profile TEXT NOT NULL CHECK (btrim(container_profile)<>''),
    network_mode TEXT NOT NULL CHECK (network_mode IN ('enabled','disabled')),
    failure_retries INTEGER NOT NULL CHECK (failure_retries>=0),
    preemption_retries INTEGER NOT NULL CHECK (preemption_retries>=0),
    max_task_failures INTEGER NOT NULL CHECK (max_task_failures>=0),
    timeout_seconds BIGINT NOT NULL CHECK (timeout_seconds>0),
    scheduling_timeout_seconds BIGINT NOT NULL CHECK (scheduling_timeout_seconds>0),
    CHECK ((gpu_count=0 AND gpu_kind IS NULL) OR (gpu_count>0 AND gpu_kind IS NOT NULL AND btrim(gpu_kind)<>'')),
    CHECK (scheduler_job_name LIKE ('%/atlas-' || replace(intent_id::TEXT,'-','')))
);
CREATE TABLE atlas_ledger.dispatch_argument (
    intent_id UUID NOT NULL REFERENCES atlas_ledger.dispatch_descriptor,
    ordinal INTEGER NOT NULL CHECK (ordinal>=0),
    argument TEXT NOT NULL,
    PRIMARY KEY (intent_id,ordinal)
);
CREATE TABLE atlas_ledger.dispatch_secret_reference (
    intent_id UUID NOT NULL REFERENCES atlas_ledger.dispatch_descriptor,
    ordinal INTEGER NOT NULL CHECK (ordinal>=0),
    environment_name TEXT NOT NULL CHECK (environment_name ~ '^[A-Za-z_][A-Za-z0-9_]*$'),
    provider TEXT NOT NULL CHECK (provider IN ('environment','gcp_secret_manager','iris')),
    reference TEXT NOT NULL CHECK (btrim(reference)<>''),
    PRIMARY KEY (intent_id,environment_name),
    UNIQUE (intent_id,ordinal),
    CHECK (provider<>'environment' OR reference ~ '^[A-Za-z_][A-Za-z0-9_]*$'),
    CHECK (provider<>'iris' OR reference ~ '^[A-Za-z_][A-Za-z0-9_.-]*$'),
    CHECK (provider<>'gcp_secret_manager' OR reference ~ '^projects/[^/]+/secrets/[^/]+/versions/[^/]+$')
);

CREATE CONSTRAINT TRIGGER seal_children AFTER INSERT ON atlas_ledger.dispatch_intent
    DEFERRABLE INITIALLY DEFERRED FOR EACH ROW EXECUTE FUNCTION atlas_ledger.seal_fact('id');
DO $$
DECLARE child TEXT;
BEGIN
    FOREACH child IN ARRAY ARRAY['dispatch_descriptor','dispatch_argument','dispatch_secret_reference'] LOOP
        EXECUTE format('CREATE TRIGGER frozen_parent BEFORE INSERT ON atlas_ledger.%I '
            'FOR EACH ROW EXECUTE FUNCTION atlas_ledger.check_fact_child(''dispatch_intent'',''intent_id'',''id'')',child);
        EXECUTE format('CREATE TRIGGER immutable_fact BEFORE UPDATE OR DELETE ON atlas_ledger.%I '
            'FOR EACH ROW EXECUTE FUNCTION atlas_ledger.reject_mutation()',child);
    END LOOP;
END;
$$;

CREATE FUNCTION atlas_ledger.check_dispatch_job_identity() RETURNS TRIGGER LANGUAGE plpgsql AS $$
DECLARE expected_job TEXT;
BEGIN
    SELECT scheduler_job_name INTO STRICT expected_job FROM atlas_ledger.dispatch_descriptor WHERE intent_id=NEW.intent_id;
    IF NEW.scheduler_job IS NOT NULL AND NEW.scheduler_job<>expected_job THEN
        RAISE EXCEPTION 'scheduler job identity differs from dispatch descriptor' USING ERRCODE='23514';
    END IF;
    RETURN NEW;
END;
$$;
CREATE TRIGGER dispatch_job_identity BEFORE INSERT ON atlas_ledger.dispatch_observation
    FOR EACH ROW EXECUTE FUNCTION atlas_ledger.check_dispatch_job_identity();
