# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Deliberate pruning of settled dispatch observation history.

Only non-immutable operational history (dispatch observations and their
terminal results) is prunable, and only for a settled dispatch whose claim
reached SUCCEEDED or closed a suspect as FAILED while the work head is
terminal. The immutable fact tables' ``reject_mutation`` triggers are never
bypassed; the prune fails closed when any remaining row is still referenced —
by a foreign key such as metering, or by an open suspect whose proof would be
lost. Retention of sealed loads remains the ground-truth slice's deliberate
migration path.

Frozen snapshot: immutable once applied; later changes are new numbered
migrations recorded in `atlas_ledger.schema_migrations`.
"""

from sqlalchemy import Connection

STATEMENTS = (
    """
-- A retry generation's first claim re-binds the work head at the new job's
-- attempt slot 0: the strictly-higher-attempt admission applies only within
-- one job name (a native preemption), not across generations. m0004 is frozen;
-- this replacement supersedes its advance_head.
-- Supersedes m0004's advance_head (frozen): a native preemption within one
-- job requires the strictly higher attempt; a retry generation re-binds the
-- head at its new job's slot after its predecessor's claim FAILED.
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
                AND i.owner=prior.owner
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
                    IF EXISTS (
                        SELECT 1 FROM atlas_ledger.dispatch_claim_event prior_e
                        JOIN atlas_ledger.transition prior_t ON prior_t.dispatch_claim_event_id=prior_e.id
                        JOIN atlas_ledger.dispatch_claim_event e ON e.id=NEW.dispatch_claim_event_id
                        WHERE prior_t.id=prior.event_id AND prior_e.job_name=e.job_name
                    ) AND NOT EXISTS (
                        SELECT 1 FROM atlas_ledger.dispatch_claim_event prior_e
                        JOIN atlas_ledger.transition prior_t ON prior_t.dispatch_claim_event_id=prior_e.id
                        JOIN atlas_ledger.dispatch_claim_event e ON e.id=NEW.dispatch_claim_event_id
                        WHERE prior_t.id=prior.event_id
                            AND prior_e.job_name=e.job_name
                            AND prior_e.native_replica=e.native_replica
                            AND prior_e.native_attempt<e.native_attempt
                    ) THEN
                        RAISE EXCEPTION 'dispatch claim must advance its native attempt' USING ERRCODE='40001';
                    END IF;
                    IF EXISTS (
                        SELECT 1 FROM atlas_ledger.dispatch_claim_event prior_e
                        JOIN atlas_ledger.transition prior_t ON prior_t.dispatch_claim_event_id=prior_e.id
                        WHERE prior_t.id=prior.event_id AND prior_e.job_name
                            <> (SELECT e.job_name FROM atlas_ledger.dispatch_claim_event e
                                WHERE e.id=NEW.dispatch_claim_event_id)
                    ) AND EXISTS (SELECT 1 FROM atlas_ledger.dispatch_claim d
                        WHERE d.request_id=(SELECT prior_e.request_id
                            FROM atlas_ledger.dispatch_claim_event prior_e
                            JOIN atlas_ledger.transition prior_t
                                ON prior_t.dispatch_claim_event_id=prior_e.id
                            WHERE prior_t.id=prior.event_id)
                            AND d.job_name=(SELECT prior_e.job_name
                                FROM atlas_ledger.dispatch_claim_event prior_e
                                JOIN atlas_ledger.transition prior_t
                                    ON prior_t.dispatch_claim_event_id=prior_e.id
                                WHERE prior_t.id=prior.event_id)
                            AND d.state='RUNNING'
                            AND d.lease_expires_at>atlas_ledger.dispatch_clock()) THEN
                        RAISE EXCEPTION 'claim is stale or already held' USING ERRCODE='40001';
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

CREATE FUNCTION atlas_ledger.prune_settled_dispatch_history(in_request UUID)
RETURNS BIGINT LANGUAGE plpgsql AS $$
DECLARE
    held atlas_ledger.dispatch_claim%ROWTYPE;
    head atlas_ledger.aggregate_head%ROWTYPE;
    pruned BIGINT;
BEGIN
    PERFORM atlas_ledger.lock_dispatch_request(in_request);
    SELECT * INTO held FROM atlas_ledger.dispatch_claim WHERE request_id=in_request FOR UPDATE;
    IF held.request_id IS NULL THEN
        RAISE EXCEPTION 'prune cites an unknown dispatch' USING ERRCODE='23514';
    END IF;
    IF NOT (
        held.state='SUCCEEDED'
        OR (held.state='FAILED' AND EXISTS (
            SELECT 1 FROM atlas_ledger.dispatch_suspect_closure c
            WHERE c.request_id=in_request AND c.claim_epoch=held.claim_epoch
                AND c.incarnation_id IS NOT DISTINCT FROM held.incarnation_id))
    ) THEN
        RAISE EXCEPTION 'prune requires a settled claim' USING ERRCODE='23514';
    END IF;
    SELECT * INTO STRICT head FROM atlas_ledger.aggregate_head
        WHERE aggregate_type='work_item' AND aggregate_id=held.work_item_id;
    IF head.state NOT IN ('completed','failed','cancelled','budget_exhausted','published','invalidated') THEN
        RAISE EXCEPTION 'prune requires a terminal work head' USING ERRCODE='23514';
    END IF;
    IF EXISTS (SELECT 1 FROM atlas_ledger.dispatch_suspect s
        LEFT JOIN atlas_ledger.dispatch_suspect_closure c
            ON c.request_id=s.request_id AND c.claim_epoch=s.claim_epoch
                AND c.incarnation_id=s.incarnation_id
        WHERE s.request_id=in_request AND c.request_id IS NULL) THEN
        RAISE EXCEPTION 'prune fails closed while a suspect stands open' USING ERRCODE='23514';
    END IF;
    DELETE FROM atlas_ledger.dispatch_terminal_result t
        USING atlas_ledger.dispatch_observation o
        WHERE t.observation_id=o.id AND o.intent_id=in_request;
    DELETE FROM atlas_ledger.dispatch_observation WHERE intent_id=in_request;
    GET DIAGNOSTICS pruned = ROW_COUNT;
    RETURN pruned;
END;
$$;
""",
)


def upgrade(connection: Connection) -> None:
    for statement in STATEMENTS:
        connection.exec_driver_sql(statement)
