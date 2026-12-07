# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Execution contracts, budgets and pre-start rejection receipts, frozen before work authority.

Frozen snapshot: immutable once applied; later changes are new numbered
migrations recorded in `atlas_ledger.schema_migrations`.
"""

from sqlalchemy import Connection

STATEMENTS = (
    """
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

""",
    """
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

""",
    """
CREATE TABLE atlas_ledger.output_role_requirement (
    definition_id UUID NOT NULL REFERENCES atlas_ledger.output_contract_definition,
    role TEXT NOT NULL CHECK (btrim(role)<>''),
    kind TEXT NOT NULL CHECK (kind IN ('artifact','evidence','measurement')),
    minimum_count INTEGER NOT NULL CHECK (minimum_count>=0),
    maximum_count INTEGER NOT NULL CHECK (maximum_count>=minimum_count),
    PRIMARY KEY (definition_id,role),
    CHECK (kind='artifact' OR maximum_count<=1)
);
CREATE TRIGGER frozen_parent BEFORE INSERT ON atlas_ledger.output_role_requirement
    FOR EACH ROW EXECUTE FUNCTION atlas_ledger.check_fact_child('definition','definition_id','id');
CREATE TRIGGER immutable_fact BEFORE UPDATE OR DELETE ON atlas_ledger.output_role_requirement
    FOR EACH ROW EXECUTE FUNCTION atlas_ledger.reject_mutation();

CREATE FUNCTION atlas_ledger.require_output_roles() RETURNS TRIGGER LANGUAGE plpgsql AS $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM atlas_ledger.output_role_requirement WHERE definition_id=NEW.definition_id) THEN
        RAISE EXCEPTION 'output contract must declare at least one role requirement' USING ERRCODE='23514';
    END IF;
    RETURN NULL;
END;
$$;
CREATE CONSTRAINT TRIGGER required_roles AFTER INSERT ON atlas_ledger.output_contract_definition
    DEFERRABLE INITIALLY DEFERRED FOR EACH ROW EXECUTE FUNCTION atlas_ledger.require_output_roles();

CREATE FUNCTION atlas_ledger.check_completion_roles() RETURNS TRIGGER LANGUAGE plpgsql AS $$
DECLARE contract UUID;
BEGIN
    SELECT output_contract_id INTO STRICT contract FROM atlas_ledger.run WHERE id=NEW.run_id;
    IF NOT EXISTS (SELECT 1 FROM atlas_ledger.output_role_requirement WHERE definition_id=contract) THEN
        RAISE EXCEPTION 'output contract must declare at least one role requirement' USING ERRCODE='23514';
    END IF;
    IF EXISTS (
        WITH requirements AS (
            SELECT * FROM atlas_ledger.output_role_requirement WHERE definition_id=contract
        ), outputs AS (
            SELECT role,'artifact' AS kind,count(*) AS amount FROM atlas_ledger.stage_output
                WHERE completion_id=NEW.id GROUP BY role
            UNION ALL
            SELECT role,CASE WHEN evidence_id IS NOT NULL THEN 'evidence' ELSE 'measurement' END,1
                FROM atlas_ledger.stage_evidence WHERE completion_id=NEW.id
        )
        SELECT 1 FROM requirements r FULL JOIN outputs o ON o.role=r.role AND o.kind=r.kind
            WHERE r.role IS NULL OR COALESCE(o.amount,0)<r.minimum_count OR o.amount>r.maximum_count
    ) THEN
        RAISE EXCEPTION 'stage output roles do not match the output contract' USING ERRCODE='23514';
    END IF;
    PERFORM h.aggregate_id FROM atlas_ledger.aggregate_head h
        JOIN atlas_ledger.output_registration o ON o.artifact_id=h.aggregate_id AND h.aggregate_type='artifact'
        JOIN atlas_ledger.stage_output s ON s.registration_id=o.id
        WHERE s.completion_id=NEW.id ORDER BY h.aggregate_id FOR UPDATE OF h;
    IF EXISTS (
        SELECT 1 FROM atlas_ledger.stage_output s
        JOIN atlas_ledger.output_registration o ON o.id=s.registration_id
        JOIN atlas_ledger.artifact a ON a.id=o.artifact_id
        LEFT JOIN atlas_ledger.aggregate_head h ON h.aggregate_type='artifact' AND h.aggregate_id=a.id
        WHERE s.completion_id=NEW.id AND (s.role<>o.role OR a.output_contract_id<>contract
            OR COALESCE(a.produced_by_run_id,a.imported_by_run_id)<>NEW.run_id
            OR h.state IS DISTINCT FROM 'verified' OR h.event_id IS DISTINCT FROM o.verification_event_id)
    ) THEN
        RAISE EXCEPTION 'stage output is mismatched or no longer verified' USING ERRCODE='23514';
    END IF;
    PERFORM atlas_ledger.check_stage_evidence(NEW.id,NEW.run_id);
    RETURN NULL;
END;
$$;
CREATE CONSTRAINT TRIGGER completion_output_contract AFTER INSERT ON atlas_ledger.stage_completion
    DEFERRABLE INITIALLY DEFERRED FOR EACH ROW EXECUTE FUNCTION atlas_ledger.check_completion_roles();

""",
    """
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

""",
    """
ALTER TABLE atlas_ledger.aggregate_head DROP CONSTRAINT aggregate_head_aggregate_type_check;
ALTER TABLE atlas_ledger.aggregate_head ADD CHECK (aggregate_type IN (
    'source_registration','source_lifecycle','source_version','execution','run','artifact',
    'work_item','release','measurement','evidence'
));
ALTER TABLE atlas_ledger.run_binding ADD COLUMN measurement_id UUID REFERENCES atlas_ledger.measurement;
ALTER TABLE atlas_ledger.run_binding ADD COLUMN evidence_id UUID REFERENCES atlas_ledger.evidence;
ALTER TABLE atlas_ledger.run_binding DROP CONSTRAINT run_binding_check;
ALTER TABLE atlas_ledger.run_binding ADD CHECK (
    num_nonnulls(source_version_id,population_id,artifact_id,definition_id,measurement_id,evidence_id)=1
);

CREATE FUNCTION atlas_ledger.check_stage_evidence(completion UUID, producer UUID)
RETURNS VOID LANGUAGE plpgsql AS $$
BEGIN
    PERFORM h.aggregate_id FROM atlas_ledger.aggregate_head h
        WHERE (h.aggregate_type='measurement' AND h.aggregate_id IN (
            SELECT measurement_id FROM atlas_ledger.stage_evidence WHERE completion_id=completion
        )) OR (h.aggregate_type='evidence' AND h.aggregate_id IN (
            SELECT evidence_id FROM atlas_ledger.stage_evidence WHERE completion_id=completion
        )) ORDER BY h.aggregate_type,h.aggregate_id FOR UPDATE;
    IF EXISTS (
        SELECT 1 FROM atlas_ledger.stage_evidence s
        JOIN atlas_ledger.measurement m ON m.id=s.measurement_id
        LEFT JOIN atlas_ledger.aggregate_head h ON h.aggregate_type='measurement' AND h.aggregate_id=m.id
        WHERE s.completion_id=completion AND (
            NOT m.verified OR m.outcome<>'measured' OR h.state IS DISTINCT FROM 'verified'
            OR h.event_id IS DISTINCT FROM m.verification_event_id
            OR (m.run_id<>producer AND NOT EXISTS (
                SELECT 1 FROM atlas_ledger.run_binding b WHERE b.run_id=producer AND b.measurement_id=m.id))
            OR (EXISTS (SELECT 1 FROM atlas_ledger.measurement n
                JOIN atlas_ledger.aggregate_head nh ON nh.aggregate_type='measurement' AND nh.aggregate_id=n.id
                WHERE n.supersedes_id=m.id AND n.verified AND n.outcome='measured' AND nh.state='verified') AND NOT EXISTS (
                SELECT 1 FROM atlas_ledger.run_binding b WHERE b.run_id=producer AND b.measurement_id=m.id))
        )
    ) OR EXISTS (
        SELECT 1 FROM atlas_ledger.stage_evidence s
        JOIN atlas_ledger.evidence e ON e.id=s.evidence_id
        LEFT JOIN atlas_ledger.aggregate_head h ON h.aggregate_type='evidence' AND h.aggregate_id=e.id
        LEFT JOIN atlas_ledger.receipt_evidence r ON r.evidence_id=e.id
        WHERE s.completion_id=completion AND (
            h.state IS DISTINCT FROM 'verified' OR (e.kind='receipt' AND NOT r.verified)
            OR (e.run_id<>producer AND NOT EXISTS (
                SELECT 1 FROM atlas_ledger.run_binding b WHERE b.run_id=producer AND b.evidence_id=e.id))
        )
    ) THEN
        RAISE EXCEPTION 'stage evidence must be verified and produced by this run or bound as input' USING ERRCODE='23514';
    END IF;
END;
$$;

-- Commands lock authority before resource heads; invalidation follows that order.
CREATE FUNCTION atlas_ledger.lock_invalidation_authority() RETURNS TRIGGER LANGUAGE plpgsql AS $$
BEGIN
    PERFORM 1 FROM atlas_ledger.authority_head WHERE singleton FOR UPDATE;
    RETURN NEW;
END;
$$;
CREATE TRIGGER a_invalidation_lock BEFORE INSERT ON atlas_ledger.transition
    FOR EACH ROW WHEN (NEW.event='invalidated') EXECUTE FUNCTION atlas_ledger.lock_invalidation_authority();

CREATE FUNCTION atlas_ledger.require_terminal_result() RETURNS TRIGGER LANGUAGE plpgsql AS $$
BEGIN
    IF NEW.outcome IN ('terminal','rejected') AND NOT EXISTS (
        SELECT 1 FROM atlas_ledger.dispatch_terminal_result WHERE observation_id=NEW.id
    ) THEN
        RAISE EXCEPTION 'terminal observation requires a typed terminal result' USING ERRCODE='23514';
    END IF;
    RETURN NULL;
END;
$$;
CREATE CONSTRAINT TRIGGER terminal_result AFTER INSERT ON atlas_ledger.dispatch_observation
    DEFERRABLE INITIALLY DEFERRED FOR EACH ROW EXECUTE FUNCTION atlas_ledger.require_terminal_result();

CREATE FUNCTION atlas_ledger.check_terminal_parent() RETURNS TRIGGER LANGUAGE plpgsql AS $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM atlas_ledger.dispatch_observation
        WHERE id=NEW.observation_id AND outcome IN ('terminal','rejected')) THEN
        RAISE EXCEPTION 'terminal result requires a terminal observation' USING ERRCODE='23514';
    END IF;
    RETURN NULL;
END;
$$;
CREATE CONSTRAINT TRIGGER terminal_parent AFTER INSERT ON atlas_ledger.dispatch_terminal_result
    DEFERRABLE INITIALLY DEFERRED FOR EACH ROW EXECUTE FUNCTION atlas_ledger.check_terminal_parent();

""",
    """
CREATE TABLE atlas_ledger.dispatch_rejection (
    observation_id UUID PRIMARY KEY REFERENCES atlas_ledger.dispatch_terminal_result,
    provider TEXT NOT NULL CHECK (btrim(provider)<>''),
    external_receipt_id TEXT NOT NULL CHECK (btrim(external_receipt_id)<>''),
    provider_observed_at TIMESTAMPTZ NOT NULL,
    reason_code TEXT NOT NULL CHECK (reason_code ~ '^[A-Za-z0-9_]+$'),
    recorded_by TEXT NOT NULL CHECK (btrim(recorded_by)<>''),
    UNIQUE (provider,external_receipt_id)
);
CREATE TABLE atlas_ledger.known_zero_usage (
    usage_id UUID PRIMARY KEY REFERENCES atlas_ledger.run_usage,
    rejection_observation_id UUID NOT NULL UNIQUE REFERENCES atlas_ledger.dispatch_rejection
);

-- Serialize direct observation writes as well as the reconciler's write path.
CREATE FUNCTION atlas_ledger.lock_dispatch_observation() RETURNS TRIGGER LANGUAGE plpgsql AS $$
BEGIN
    -- Match the reconciler's work-head then intent lock order.
    PERFORM h.aggregate_id FROM atlas_ledger.aggregate_head h
        JOIN atlas_ledger.dispatch_intent i ON i.work_item_id=h.aggregate_id
        WHERE i.id=NEW.intent_id AND h.aggregate_type='work_item' FOR UPDATE OF h;
    PERFORM 1 FROM atlas_ledger.dispatch_intent WHERE id=NEW.intent_id FOR NO KEY UPDATE;
    IF NEW.outcome='rejected' AND (
        EXISTS (SELECT 1 FROM atlas_ledger.dispatch_observation prior
            WHERE prior.intent_id=NEW.intent_id AND prior.outcome IN ('accepted','reconciled','terminal','rejected'))
        OR EXISTS (SELECT 1 FROM atlas_ledger.run_usage u JOIN atlas_ledger.dispatch_intent i ON i.run_id=u.run_id
            WHERE i.id=NEW.intent_id)
    ) THEN
        RAISE EXCEPTION 'pre-start rejection cannot follow acceptance, terminal history, rejection or usage' USING ERRCODE='23514';
    END IF;
    RETURN NEW;
END;
$$;
CREATE TRIGGER a_dispatch_observation_lock BEFORE INSERT ON atlas_ledger.dispatch_observation
    FOR EACH ROW EXECUTE FUNCTION atlas_ledger.lock_dispatch_observation();

CREATE FUNCTION atlas_ledger.check_prestart_rejection() RETURNS TRIGGER LANGUAGE plpgsql AS $$
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM atlas_ledger.dispatch_observation o JOIN atlas_ledger.dispatch_terminal_result t
            ON t.observation_id=o.id JOIN atlas_ledger.dispatch_intent i ON i.id=o.intent_id
        JOIN atlas_ledger.dispatch_rejection r ON r.observation_id=o.id
        JOIN atlas_ledger.known_zero_usage z ON z.rejection_observation_id=o.id
        JOIN atlas_ledger.run_usage u ON u.id=z.usage_id AND u.run_id=i.run_id
        JOIN atlas_ledger.metering_completion c ON c.terminal_observation_id=o.id AND c.run_id=i.run_id
        JOIN atlas_ledger.budget_settlement s ON s.metering_completion_id=c.id AND s.intent_id=i.id
        WHERE o.id=NEW.id AND t.outcome='failed' AND t.cost_microunits=0
            AND t.failure_attempts=0 AND t.preemption_attempts=0
            AND (u.chip_milliseconds,u.input_tokens,u.output_tokens,u.cost_microunits)=(0,0,0,0)
            AND c.actual_cost_microunits=0 AND c.usage_event_count=1
            AND (c.provider,c.external_receipt_id,c.provider_completed_at)
                =(r.provider,r.external_receipt_id,r.provider_observed_at)
    ) OR EXISTS (
        SELECT 1 FROM atlas_ledger.dispatch_observation prior
        WHERE prior.intent_id=NEW.intent_id AND prior.id<>NEW.id
            AND prior.outcome IN ('accepted','reconciled','terminal','rejected')
    ) OR EXISTS (
        SELECT 1 FROM atlas_ledger.run_usage u JOIN atlas_ledger.dispatch_intent i ON i.run_id=u.run_id
        WHERE i.id=NEW.intent_id AND NOT EXISTS (SELECT 1 FROM atlas_ledger.known_zero_usage z
            WHERE z.rejection_observation_id=NEW.id AND z.usage_id=u.id)
    ) THEN
        RAISE EXCEPTION 'pre-start rejection requires typed known-zero usage and cannot follow acceptance, terminal history, rejection or other usage' USING ERRCODE='23514';
    END IF;
    RETURN NULL;
END;
$$;
CREATE CONSTRAINT TRIGGER prestart_rejection AFTER INSERT ON atlas_ledger.dispatch_observation
    DEFERRABLE INITIALLY DEFERRED FOR EACH ROW WHEN (NEW.outcome='rejected')
    EXECUTE FUNCTION atlas_ledger.check_prestart_rejection();

CREATE FUNCTION atlas_ledger.check_known_zero_usage() RETURNS TRIGGER LANGUAGE plpgsql AS $$
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM atlas_ledger.run_usage u JOIN atlas_ledger.dispatch_observation o
            ON o.id=NEW.rejection_observation_id AND o.outcome='rejected'
        JOIN atlas_ledger.dispatch_intent i ON i.id=o.intent_id AND i.run_id=u.run_id
        WHERE u.id=NEW.usage_id AND (u.chip_milliseconds,u.input_tokens,u.output_tokens,u.cost_microunits)=(0,0,0,0)
    ) THEN
        RAISE EXCEPTION 'known-zero usage must cite pre-start rejection for the same run' USING ERRCODE='23514';
    END IF;
    RETURN NULL;
END;
$$;
CREATE CONSTRAINT TRIGGER known_zero_subject AFTER INSERT ON atlas_ledger.known_zero_usage
    DEFERRABLE INITIALLY DEFERRED FOR EACH ROW EXECUTE FUNCTION atlas_ledger.check_known_zero_usage();
CREATE TRIGGER immutable_fact BEFORE UPDATE OR DELETE ON atlas_ledger.dispatch_rejection
    FOR EACH ROW EXECUTE FUNCTION atlas_ledger.reject_mutation();
CREATE TRIGGER immutable_fact BEFORE UPDATE OR DELETE ON atlas_ledger.known_zero_usage
    FOR EACH ROW EXECUTE FUNCTION atlas_ledger.reject_mutation();

-- A definitive rejected dispatch is terminal without a started scheduler job.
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
    reconciled := NEW.reconciliation_observation_id IS NOT NULL;
    IF reconciled THEN
        IF NEW.aggregate_type<>'work_item' OR NEW.event NOT IN ('failed','completed','cancelled','budget_exhausted')
           OR NOT EXISTS (
            SELECT 1 FROM atlas_ledger.dispatch_terminal_result t
            JOIN atlas_ledger.dispatch_observation o ON o.id=t.observation_id AND o.outcome IN ('terminal','rejected')
            JOIN atlas_ledger.dispatch_intent i ON i.id=o.intent_id
            WHERE t.observation_id=NEW.reconciliation_observation_id
                AND i.work_item_id=NEW.aggregate_id AND i.fencing_token=prior.fencing_token
                AND o.scheduler_job=NEW.scheduler_job
                AND (t.outcome<>'succeeded' OR EXISTS (
                    SELECT 1 FROM atlas_ledger.stage_completion c WHERE c.run_id=i.run_id
                        AND c.work_item_id=i.work_item_id AND c.fencing_token=i.fencing_token))
                AND NEW.event=(CASE t.outcome WHEN 'succeeded' THEN 'completed'
                    WHEN 'exhausted' THEN 'budget_exhausted' WHEN 'cancelled' THEN 'cancelled' ELSE 'failed' END)
           ) THEN
            RAISE EXCEPTION 'reconciliation must cite matching terminal dispatch' USING ERRCODE='23514';
        END IF;
    END IF;
    IF NEW.event='claimed' THEN
        IF NEW.owner IS NULL OR NEW.actor IS DISTINCT FROM NEW.owner
           OR NEW.fencing_token<=prior.fencing_token
           OR (prior.owner IS NOT NULL AND prior.lease_expires_at>clock_timestamp()) THEN
            RAISE EXCEPTION 'claim is stale or already held' USING ERRCODE='40001';
        END IF;
    ELSIF NEW.fencing_token<>prior.fencing_token THEN
        RAISE EXCEPTION 'stale fencing token' USING ERRCODE='40001';
    ELSIF prior.owner IS NOT NULL AND NOT reconciled THEN
        IF NEW.actor<>prior.owner OR prior.lease_expires_at<clock_timestamp() THEN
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

""",
)


def upgrade(connection: Connection) -> None:
    for statement in STATEMENTS:
        connection.exec_driver_sql(statement)
