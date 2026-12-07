# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Durable owner recovery: the reconciler's lease and the SUSPECT challenge.

The owner lease is a singleton with an epoch CAS: no two live owners, and a
restarted owner adopts only after the previous lease expired. An expired
dispatch lease is dead and is never revived; SUSPECT holds it out of
FAILED/retry until positive proof arrives, so timeout alone never fails a
claim.

Frozen snapshot: immutable once applied; later changes are new numbered
migrations recorded in `atlas_ledger.schema_migrations`.
"""

from sqlalchemy import Connection

STATEMENTS = (
    """
CREATE FUNCTION atlas_ledger.dispatch_owner_lease_seconds() RETURNS INTEGER LANGUAGE SQL IMMUTABLE AS $$
    SELECT 300
$$;
CREATE TABLE atlas_ledger.dispatch_owner_lease (
    singleton BOOLEAN PRIMARY KEY DEFAULT TRUE CHECK (singleton),
    actor TEXT NOT NULL CHECK (btrim(actor)<>''),
    incarnation_id UUID NOT NULL,
    claim_epoch BIGINT NOT NULL CHECK (claim_epoch>0),
    lease_expires_at TIMESTAMPTZ NOT NULL
);

CREATE FUNCTION atlas_ledger.adopt_owner_lease(principal TEXT, incarnation UUID)
RETURNS SETOF atlas_ledger.dispatch_owner_lease LANGUAGE plpgsql AS $$
BEGIN
    RETURN QUERY INSERT INTO atlas_ledger.dispatch_owner_lease (singleton,actor,incarnation_id,claim_epoch,lease_expires_at)
        VALUES (TRUE,principal,incarnation,1,atlas_ledger.dispatch_clock()+make_interval(secs=>atlas_ledger.dispatch_owner_lease_seconds()))
        ON CONFLICT (singleton) DO UPDATE SET
            actor=EXCLUDED.actor,incarnation_id=EXCLUDED.incarnation_id,claim_epoch=dispatch_owner_lease.claim_epoch+1,
            lease_expires_at=EXCLUDED.lease_expires_at
        WHERE atlas_ledger.dispatch_owner_lease.lease_expires_at<=atlas_ledger.dispatch_clock()
        RETURNING *;
END;
$$;
CREATE FUNCTION atlas_ledger.renew_owner_lease(epoch BIGINT, incarnation UUID, principal TEXT)
RETURNS SETOF atlas_ledger.dispatch_owner_lease LANGUAGE plpgsql AS $$
BEGIN
    RETURN QUERY UPDATE atlas_ledger.dispatch_owner_lease SET
        lease_expires_at=atlas_ledger.dispatch_clock()+make_interval(secs=>atlas_ledger.dispatch_owner_lease_seconds())
        WHERE singleton AND claim_epoch=epoch AND incarnation_id=incarnation AND actor=principal
            AND lease_expires_at>atlas_ledger.dispatch_clock()
        RETURNING *;
END;
$$;

""",
    """
-- SUSPECT holds an expired dispatch out of FAILED/retry until positive proof.
-- A SUBMITTED request has no incarnation: the zero UUID stands for anonymous.
CREATE FUNCTION atlas_ledger.anonymous_incarnation() RETURNS UUID LANGUAGE SQL IMMUTABLE AS $$
    SELECT '00000000-0000-0000-0000-000000000000'::uuid
$$;
CREATE TABLE atlas_ledger.dispatch_suspect (
    request_id UUID NOT NULL REFERENCES atlas_ledger.dispatch_claim,
    claim_epoch BIGINT NOT NULL CHECK (claim_epoch>=0),
    incarnation_id UUID NOT NULL DEFAULT atlas_ledger.anonymous_incarnation(),
    reason_code TEXT NOT NULL CHECK (reason_code IN ('lease_expired','launch_unconfirmed')),
    suspected_at TIMESTAMPTZ NOT NULL DEFAULT atlas_ledger.dispatch_clock(),
    challenge_deadline TIMESTAMPTZ NOT NULL
        DEFAULT atlas_ledger.dispatch_clock()+make_interval(secs=>atlas_ledger.dispatch_owner_lease_seconds()),
    PRIMARY KEY (request_id,claim_epoch,incarnation_id)
);
CREATE TRIGGER immutable_suspect BEFORE UPDATE OR DELETE ON atlas_ledger.dispatch_suspect
    FOR EACH ROW EXECUTE FUNCTION atlas_ledger.reject_mutation();
CREATE TABLE atlas_ledger.dispatch_suspect_closure (
    request_id UUID NOT NULL,
    claim_epoch BIGINT NOT NULL CHECK (claim_epoch>=0),
    incarnation_id UUID NOT NULL DEFAULT atlas_ledger.anonymous_incarnation(),
    proof_kind TEXT NOT NULL CHECK (proof_kind IN ('provider_terminal','attempt_termination','recorded_cancellation')),
    proof_reference UUID NOT NULL,
    actor TEXT NOT NULL CHECK (btrim(actor)<>''),
    closed_at TIMESTAMPTZ NOT NULL DEFAULT atlas_ledger.dispatch_clock(),
    PRIMARY KEY (request_id,claim_epoch,incarnation_id),
    FOREIGN KEY (request_id,claim_epoch,incarnation_id)
        REFERENCES atlas_ledger.dispatch_suspect (request_id,claim_epoch,incarnation_id)
);
CREATE TRIGGER immutable_suspect_closure BEFORE UPDATE OR DELETE ON atlas_ledger.dispatch_suspect_closure
    FOR EACH ROW EXECUTE FUNCTION atlas_ledger.reject_mutation();

CREATE FUNCTION atlas_ledger.raise_dispatch_suspect(
    request UUID, epoch BIGINT, incarnation UUID, reason TEXT
) RETURNS BOOLEAN LANGUAGE plpgsql AS $$
BEGIN
    incarnation := COALESCE(incarnation,atlas_ledger.anonymous_incarnation());
    IF EXISTS (SELECT 1 FROM atlas_ledger.dispatch_suspect s
        WHERE s.request_id=request AND s.claim_epoch=epoch AND s.incarnation_id=incarnation) THEN
        RETURN FALSE;
    END IF;
    INSERT INTO atlas_ledger.dispatch_suspect (request_id,claim_epoch,incarnation_id,reason_code)
        VALUES (request,epoch,incarnation,reason);
    RETURN TRUE;
END;
$$;

CREATE FUNCTION atlas_ledger.close_suspect_dispatch(
    request UUID, epoch BIGINT, incarnation UUID, principal TEXT,
    proof_kind TEXT, proof UUID
) RETURNS BOOLEAN LANGUAGE plpgsql AS $$
DECLARE
    held atlas_ledger.dispatch_claim%ROWTYPE;
BEGIN
    PERFORM atlas_ledger.lock_dispatch_request(request);
    incarnation := COALESCE(incarnation,atlas_ledger.anonymous_incarnation());
    SELECT * INTO held FROM atlas_ledger.dispatch_claim WHERE request_id=request FOR UPDATE;
    IF NOT EXISTS (SELECT 1 FROM atlas_ledger.dispatch_suspect s
        WHERE s.request_id=request AND s.claim_epoch=epoch AND s.incarnation_id=incarnation) THEN
        RAISE EXCEPTION 'closure cites an open suspect row' USING ERRCODE='23514';
    END IF;
    IF EXISTS (SELECT 1 FROM atlas_ledger.dispatch_suspect_closure c
        WHERE c.request_id=request AND c.claim_epoch=epoch AND c.incarnation_id=incarnation) THEN
        RETURN FALSE;
    END IF;
    IF proof_kind='provider_terminal' AND NOT EXISTS (
        SELECT 1 FROM atlas_ledger.dispatch_terminal_result t
        JOIN atlas_ledger.dispatch_observation o ON o.id=t.observation_id AND o.id=proof
        WHERE o.intent_id=request AND o.outcome IN ('terminal','rejected')) THEN
        RAISE EXCEPTION 'provider_terminal closure needs that terminal observation' USING ERRCODE='23514';
    ELSIF proof_kind='attempt_termination' AND NOT EXISTS (
        SELECT 1 FROM atlas_ledger.dispatch_attempt_termination t
        WHERE t.request_id=request AND t.claim_epoch=epoch
            AND t.incarnation_id IS NOT DISTINCT FROM incarnation AND t.incarnation_id=proof) THEN
        RAISE EXCEPTION 'attempt_termination closure needs the exact-incarnation termination' USING ERRCODE='23514';
    ELSIF proof_kind='recorded_cancellation' AND NOT EXISTS (
        SELECT 1 FROM atlas_ledger.dispatch_terminal_result t
        JOIN atlas_ledger.dispatch_observation o ON o.id=t.observation_id AND o.id=proof
        WHERE o.intent_id=request AND t.outcome='cancelled') THEN
        RAISE EXCEPTION 'recorded_cancellation closure needs that cancelled terminal result' USING ERRCODE='23514';
    END IF;
    INSERT INTO atlas_ledger.dispatch_suspect_closure
        (request_id,claim_epoch,incarnation_id,proof_kind,proof_reference,actor)
        VALUES (request,epoch,incarnation,proof_kind,proof,principal);
    UPDATE atlas_ledger.dispatch_claim SET state='FAILED',
        reason_code='suspect_closed_'||proof_kind
        WHERE request_id=request AND state='RUNNING' AND claim_epoch=epoch AND incarnation_id=incarnation;
    IF FOUND THEN RETURN TRUE; END IF;
    IF incarnation=atlas_ledger.anonymous_incarnation() THEN
        UPDATE atlas_ledger.dispatch_claim SET state='FAILED',
            reason_code='suspect_closed_'||proof_kind
            WHERE request_id=request AND state='SUBMITTED' AND claim_epoch=epoch;
        RETURN FOUND;
    END IF;
    RETURN FALSE;
END;
$$;
""",
    """
-- Expired leases are dead: SUBMITTED without a launch reservation fails by its
-- deadline, anything else raises SUSPECT instead of a timeout-only failure.
CREATE OR REPLACE FUNCTION atlas_ledger.expire_dispatch_claim(request UUID)
RETURNS BOOLEAN LANGUAGE plpgsql AS $$
DECLARE
    held atlas_ledger.dispatch_claim%ROWTYPE;
BEGIN
    PERFORM atlas_ledger.lock_dispatch_request(request);
    UPDATE atlas_ledger.dispatch_claim SET state='SUCCEEDED',reason_code='committed_completion'
        WHERE request_id=request AND state='RUNNING' AND
            atlas_ledger.dispatch_has_completion(request_id,claim_epoch,incarnation_id);
    IF FOUND THEN RETURN FALSE; END IF;
    SELECT * INTO held FROM atlas_ledger.dispatch_claim WHERE request_id=request FOR UPDATE;
    IF held.request_id IS NULL THEN RETURN FALSE; END IF;
    IF held.state='SUBMITTED' AND held.start_deadline_at<=atlas_ledger.dispatch_clock() THEN
        IF NOT EXISTS (SELECT 1 FROM atlas_ledger.dispatch_launch l
            WHERE l.request_id=request AND l.generation=held.generation) THEN
            UPDATE atlas_ledger.dispatch_claim SET state='FAILED',reason_code='start_deadline_exceeded'
                WHERE request_id=request AND state='SUBMITTED';
            RETURN FOUND;
        END IF;
        RETURN atlas_ledger.raise_dispatch_suspect(request,held.claim_epoch,NULL,'launch_unconfirmed');
    END IF;
    IF held.state='RUNNING' AND held.lease_expires_at<=atlas_ledger.dispatch_clock() THEN
        RETURN atlas_ledger.raise_dispatch_suspect(
            request,held.claim_epoch,held.incarnation_id,'lease_expired');
    END IF;
    RETURN FALSE;
END;
$$;
""",
)


def upgrade(connection: Connection) -> None:
    for statement in STATEMENTS:
        connection.exec_driver_sql(statement)
