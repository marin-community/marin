# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Dispatch attempt termination: the superseded disposition, typed and append-only.

A superseded attempt's supervisor confirms the termination of its epoch without
touching `dispatch_claim` (whose row already belongs to the takeover attempt)
or `aggregate_head` (whose token the takeover transition already advanced).

Frozen snapshot: immutable once applied; later changes are new numbered
migrations recorded in `atlas_ledger.schema_migrations`.
"""

from sqlalchemy import Connection

STATEMENTS = (
    """
CREATE TABLE atlas_ledger.dispatch_attempt_termination (
    request_id UUID NOT NULL REFERENCES atlas_ledger.dispatch_claim,
    claim_epoch BIGINT NOT NULL CHECK (claim_epoch>0),
    incarnation_id UUID NOT NULL,
    actor TEXT NOT NULL CHECK (btrim(actor)<>''),
    reason_code TEXT NOT NULL CHECK (reason_code IN ('superseded_by_native_attempt','lease_lost')),
    terminated_at TIMESTAMPTZ NOT NULL DEFAULT atlas_ledger.dispatch_clock(),
    PRIMARY KEY (request_id,claim_epoch,incarnation_id)
);
CREATE TRIGGER immutable_attempt_termination BEFORE UPDATE OR DELETE
    ON atlas_ledger.dispatch_attempt_termination
    FOR EACH ROW EXECUTE FUNCTION atlas_ledger.reject_mutation();

CREATE FUNCTION atlas_ledger.confirm_superseded_dispatch(
    request UUID, epoch BIGINT, incarnation UUID, principal TEXT
) RETURNS TEXT LANGUAGE plpgsql AS $$
DECLARE reason TEXT;
BEGIN
    -- Serialize against a concurrent takeover of the same request.
    PERFORM atlas_ledger.lock_dispatch_request(request);
    -- The cited incarnation must have held a live RUNNING claim event.
    IF NOT EXISTS (SELECT 1 FROM atlas_ledger.dispatch_claim_event e
        WHERE e.request_id=request AND e.claim_epoch=epoch
            AND e.incarnation_id=incarnation AND e.actor=principal AND e.state='RUNNING') THEN
        RAISE EXCEPTION 'superseded disposition cites an unknown claim' USING ERRCODE='23514';
    END IF;
    -- The cited attempt must no longer be the live owner: another epoch took
    -- over, or its lease is gone. A still-live owner is refused.
    IF EXISTS (SELECT 1 FROM atlas_ledger.dispatch_claim c
        WHERE c.request_id=request AND c.state='RUNNING'
            AND c.claim_epoch=epoch AND c.incarnation_id=incarnation
            AND c.lease_expires_at>atlas_ledger.dispatch_clock()) THEN
        RAISE EXCEPTION 'superseded disposition still owns the live claim' USING ERRCODE='40001';
    END IF;
    -- A committed completion is reconciled as success, never as a termination.
    IF atlas_ledger.dispatch_has_completion(request,epoch,incarnation) THEN
        RAISE EXCEPTION 'committed completion must be reconciled as success' USING ERRCODE='23514';
    END IF;
    -- A later epoch took over even if it already reached a terminal state.
    IF EXISTS (SELECT 1 FROM atlas_ledger.dispatch_claim c
        WHERE c.request_id=request AND c.claim_epoch>epoch) THEN
        reason := 'superseded_by_native_attempt';
    ELSE
        reason := 'lease_lost';
    END IF;
    INSERT INTO atlas_ledger.dispatch_attempt_termination
        (request_id,claim_epoch,incarnation_id,actor,reason_code)
        VALUES (request,epoch,incarnation,principal,reason)
        ON CONFLICT (request_id,claim_epoch,incarnation_id) DO NOTHING;
    RETURN reason;
END;
$$;
""",
)


def upgrade(connection: Connection) -> None:
    for statement in STATEMENTS:
        connection.exec_driver_sql(statement)
