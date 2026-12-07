# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Authority tokens: enrollments, capabilities and invocation receipts.

The authority service derives every decision from these database records —
never from caller-supplied scopes, session GUCs or ``SET ROLE``. Revocations
are append-only rows; the base tables are immutable. All expiry comparisons
use ``atlas_ledger.dispatch_clock()``. Possession verification is read-only;
the receipt recording is a separate insert whose unique per-subject challenge
constraints make single-use atomic across invocations. A claim invocation
binds to the enrollment (no capability exists yet); every other method binds
to the capability and its live claim epoch, so a superseded attempt's
capability is fenced immediately.

Frozen snapshot: immutable once applied; later changes are new numbered
migrations recorded in `atlas_ledger.schema_migrations`.
"""

from sqlalchemy import Connection

STATEMENTS = (
    """
CREATE DOMAIN atlas_ledger.authority_digest AS TEXT CHECK (VALUE ~ '^[0-9a-f]{64}$');

CREATE TABLE atlas_ledger.authority_enrollment (
    id UUID PRIMARY KEY,
    request_id UUID NOT NULL REFERENCES atlas_ledger.dispatch_claim,
    generation BIGINT NOT NULL CHECK (generation>0),
    enrollment_hash atlas_ledger.authority_digest NOT NULL UNIQUE,
    allowed_operations TEXT[] NOT NULL CHECK (array_length(allowed_operations,1)>=1),
    audience TEXT NOT NULL CHECK (btrim(audience)<>''),
    expires_at TIMESTAMPTZ NOT NULL,
    recorded_at TIMESTAMPTZ NOT NULL DEFAULT atlas_ledger.dispatch_clock(),
    UNIQUE (request_id,generation)
);
CREATE TRIGGER immutable_enrollment BEFORE UPDATE OR DELETE ON atlas_ledger.authority_enrollment
    FOR EACH ROW EXECUTE FUNCTION atlas_ledger.reject_mutation();
CREATE TABLE atlas_ledger.authority_enrollment_revocation (
    enrollment_id UUID PRIMARY KEY REFERENCES atlas_ledger.authority_enrollment,
    actor TEXT NOT NULL CHECK (btrim(actor)<>''),
    reason_code TEXT NOT NULL CHECK (btrim(reason_code)<>''),
    revoked_at TIMESTAMPTZ NOT NULL DEFAULT atlas_ledger.dispatch_clock()
);
CREATE TRIGGER immutable_enrollment_revocation BEFORE UPDATE OR DELETE
    ON atlas_ledger.authority_enrollment_revocation
    FOR EACH ROW EXECUTE FUNCTION atlas_ledger.reject_mutation();

CREATE TABLE atlas_ledger.authority_capability (
    id UUID PRIMARY KEY,
    enrollment_id UUID NOT NULL REFERENCES atlas_ledger.authority_enrollment,
    claim_epoch BIGINT NOT NULL CHECK (claim_epoch>0),
    incarnation_id UUID NOT NULL,
    supervisor_key_fingerprint atlas_ledger.authority_digest NOT NULL,
    operations TEXT[] NOT NULL CHECK (array_length(operations,1)>=1),
    audience TEXT NOT NULL CHECK (btrim(audience)<>''),
    expires_at TIMESTAMPTZ NOT NULL,
    recorded_at TIMESTAMPTZ NOT NULL DEFAULT atlas_ledger.dispatch_clock()
);
CREATE TRIGGER immutable_capability BEFORE UPDATE OR DELETE ON atlas_ledger.authority_capability
    FOR EACH ROW EXECUTE FUNCTION atlas_ledger.reject_mutation();
CREATE TABLE atlas_ledger.authority_capability_revocation (
    capability_id UUID PRIMARY KEY REFERENCES atlas_ledger.authority_capability,
    actor TEXT NOT NULL CHECK (btrim(actor)<>''),
    reason_code TEXT NOT NULL CHECK (btrim(reason_code)<>''),
    revoked_at TIMESTAMPTZ NOT NULL DEFAULT atlas_ledger.dispatch_clock()
);
CREATE TRIGGER immutable_capability_revocation BEFORE UPDATE OR DELETE
    ON atlas_ledger.authority_capability_revocation
    FOR EACH ROW EXECUTE FUNCTION atlas_ledger.reject_mutation();

CREATE TABLE atlas_ledger.authority_invocation_receipt (
    invocation_id UUID PRIMARY KEY,
    enrollment_id UUID NOT NULL REFERENCES atlas_ledger.authority_enrollment,
    capability_id UUID REFERENCES atlas_ledger.authority_capability,
    method TEXT NOT NULL CHECK (btrim(method)<>''),
    body_sha256 atlas_ledger.authority_digest NOT NULL,
    challenge_hash atlas_ledger.authority_digest NOT NULL,
    response_epoch BIGINT,
    response_incarnation UUID,
    recorded_at TIMESTAMPTZ NOT NULL DEFAULT atlas_ledger.dispatch_clock(),
    CHECK (method='claim' OR capability_id IS NOT NULL),
    UNIQUE (enrollment_id,challenge_hash),
    UNIQUE (capability_id,challenge_hash)
);
CREATE TRIGGER immutable_invocation_receipt BEFORE UPDATE OR DELETE
    ON atlas_ledger.authority_invocation_receipt
    FOR EACH ROW EXECUTE FUNCTION atlas_ledger.reject_mutation();

CREATE FUNCTION atlas_ledger.enroll_authority_request(
    in_request UUID, in_generation BIGINT, in_enrollment_hash TEXT,
    in_operations TEXT[], in_audience TEXT, in_lifetime_seconds BIGINT
) RETURNS UUID LANGUAGE plpgsql AS $$
DECLARE enrollment UUID;
BEGIN
    IF NOT EXISTS (SELECT 1 FROM atlas_ledger.dispatch_claim c
        WHERE c.request_id=in_request AND c.generation=in_generation
            AND c.state IN ('SUBMITTED','RUNNING')) THEN
        RAISE EXCEPTION 'enrollment requires an open dispatched generation' USING ERRCODE='23514';
    END IF;
    INSERT INTO atlas_ledger.authority_enrollment
        (id,request_id,generation,enrollment_hash,allowed_operations,audience,expires_at)
        VALUES (gen_random_uuid(),in_request,in_generation,in_enrollment_hash,
            in_operations,in_audience,
            atlas_ledger.dispatch_clock()+make_interval(secs=>in_lifetime_seconds))
        RETURNING id INTO enrollment;
    RETURN enrollment;
END;
$$;

CREATE FUNCTION atlas_ledger.revoke_authority_enrollment(
    in_enrollment UUID, in_actor TEXT, in_reason TEXT
) RETURNS BOOLEAN LANGUAGE plpgsql AS $$
BEGIN
    INSERT INTO atlas_ledger.authority_enrollment_revocation (enrollment_id,actor,reason_code)
        VALUES (in_enrollment,in_actor,in_reason) ON CONFLICT (enrollment_id) DO NOTHING;
    RETURN FOUND;
END;
$$;

CREATE FUNCTION atlas_ledger.revoke_authority_capability(
    in_capability UUID, in_actor TEXT, in_reason TEXT
) RETURNS BOOLEAN LANGUAGE plpgsql AS $$
BEGIN
    INSERT INTO atlas_ledger.authority_capability_revocation (capability_id,actor,reason_code)
        VALUES (in_capability,in_actor,in_reason) ON CONFLICT (capability_id) DO NOTHING;
    RETURN FOUND;
END;
$$;

CREATE FUNCTION atlas_ledger.mint_authority_capability(
    in_enrollment_hash TEXT, in_expected_epoch BIGINT, in_expected_incarnation UUID,
    in_supervisor_key_fingerprint TEXT, in_operations TEXT[], in_audience TEXT,
    in_lifetime_seconds BIGINT
) RETURNS SETOF atlas_ledger.authority_capability LANGUAGE plpgsql AS $$
DECLARE
    enrollment atlas_ledger.authority_enrollment%ROWTYPE;
BEGIN
    SELECT * INTO STRICT enrollment FROM atlas_ledger.authority_enrollment
        WHERE enrollment_hash=in_enrollment_hash FOR UPDATE;
    IF EXISTS (SELECT 1 FROM atlas_ledger.authority_enrollment_revocation r
        WHERE r.enrollment_id=enrollment.id)
       OR enrollment.expires_at<=atlas_ledger.dispatch_clock() THEN
        RAISE EXCEPTION 'enrollment is revoked or expired' USING ERRCODE='28000';
    END IF;
    IF NOT EXISTS (SELECT 1 FROM atlas_ledger.dispatch_claim d
        WHERE d.request_id=enrollment.request_id AND d.generation=enrollment.generation
            AND d.state='RUNNING' AND d.claim_epoch=in_expected_epoch
            AND d.incarnation_id=in_expected_incarnation
            AND d.lease_expires_at>atlas_ledger.dispatch_clock()) THEN
        RAISE EXCEPTION 'capability mint requires the live claimed epoch' USING ERRCODE='40001';
    END IF;
    IF in_operations IS NULL OR EXISTS (
        SELECT 1 FROM unnest(in_operations) op
        WHERE NOT op = ANY (enrollment.allowed_operations)) THEN
        RAISE EXCEPTION 'capability operations exceed the enrollment scope' USING ERRCODE='23514';
    END IF;
    RETURN QUERY INSERT INTO atlas_ledger.authority_capability
        (id,enrollment_id,claim_epoch,incarnation_id,supervisor_key_fingerprint,operations,audience,expires_at)
        VALUES (gen_random_uuid(),enrollment.id,in_expected_epoch,in_expected_incarnation,
            in_supervisor_key_fingerprint,in_operations,in_audience,
            atlas_ledger.dispatch_clock()+make_interval(secs=>in_lifetime_seconds))
        RETURNING *;
END;
$$;
""",
    """
CREATE FUNCTION atlas_ledger.authority_possession(
    in_enrollment_hash TEXT, in_capability UUID, in_invocation UUID,
    in_rpc TEXT, in_body_digest TEXT, in_challenge_digest TEXT, in_operation TEXT
) RETURNS TEXT LANGUAGE plpgsql AS $$
DECLARE
    cap atlas_ledger.authority_capability%ROWTYPE;
    enrollment atlas_ledger.authority_enrollment%ROWTYPE;
    prior atlas_ledger.authority_invocation_receipt%ROWTYPE;
    subject UUID;
BEGIN
    IF in_rpc='claim' THEN
        IF in_capability IS NOT NULL OR in_operation<>'claim' THEN
            RAISE EXCEPTION 'a claim invocation binds to its enrollment' USING ERRCODE='23514';
        END IF;
        SELECT * INTO STRICT enrollment FROM atlas_ledger.authority_enrollment
            WHERE enrollment_hash=in_enrollment_hash;
        subject := enrollment.id;
    ELSE
        IF in_capability IS NULL THEN
            RAISE EXCEPTION 'a capability method binds to its capability' USING ERRCODE='23514';
        END IF;
        SELECT * INTO STRICT cap FROM atlas_ledger.authority_capability WHERE id=in_capability;
        SELECT * INTO STRICT enrollment FROM atlas_ledger.authority_enrollment WHERE id=cap.enrollment_id;
        subject := cap.id;
        IF EXISTS (SELECT 1 FROM atlas_ledger.authority_capability_revocation r
            WHERE r.capability_id=cap.id) THEN
            RAISE EXCEPTION 'authority capability is revoked' USING ERRCODE='28000';
        END IF;
        -- Epoch fencing is immediate: the capability must match the live claim.
        IF NOT EXISTS (SELECT 1 FROM atlas_ledger.dispatch_claim d
            WHERE d.request_id=enrollment.request_id AND d.generation=enrollment.generation
                AND d.state='RUNNING'
                AND d.claim_epoch=cap.claim_epoch AND d.incarnation_id=cap.incarnation_id
                AND d.lease_expires_at>atlas_ledger.dispatch_clock()) THEN
            RAISE EXCEPTION 'authority capability no longer owns the live claim' USING ERRCODE='40001';
        END IF;
    END IF;
    IF EXISTS (SELECT 1 FROM atlas_ledger.authority_enrollment_revocation r
        WHERE r.enrollment_id=enrollment.id)
       OR enrollment.expires_at<=atlas_ledger.dispatch_clock()
       OR (in_rpc<>'claim' AND cap.expires_at<=atlas_ledger.dispatch_clock()) THEN
        RAISE EXCEPTION 'authority grant is revoked or expired' USING ERRCODE='28000';
    END IF;
    IF in_rpc<>'claim'
       AND (in_operation IS NULL OR NOT in_operation = ANY (cap.operations)) THEN
        RAISE EXCEPTION 'operation is outside the capability scope' USING ERRCODE='23514';
    END IF;
    IF EXISTS (SELECT 1 FROM atlas_ledger.authority_invocation_receipt r
        WHERE (in_rpc='claim' AND r.enrollment_id=subject OR r.capability_id=subject)
            AND r.challenge_hash=in_challenge_digest
            AND r.invocation_id IS DISTINCT FROM in_invocation) THEN
        RAISE EXCEPTION 'proof-of-possession challenge was already used' USING ERRCODE='28000';
    END IF;
    SELECT * INTO prior FROM atlas_ledger.authority_invocation_receipt WHERE invocation_id=in_invocation;
    IF prior.invocation_id IS NOT NULL THEN
        IF (prior.enrollment_id,prior.capability_id,prior.method,prior.body_sha256,prior.challenge_hash)
            IS DISTINCT FROM (enrollment.id,
                CASE WHEN in_rpc='claim' THEN NULL ELSE in_capability END,
                in_rpc,in_body_digest,in_challenge_digest) THEN
            RAISE EXCEPTION 'invocation id already records different request content' USING ERRCODE='23514';
        END IF;
        RETURN 'prior';
    END IF;
    RETURN 'fresh';
END;
$$;

CREATE FUNCTION atlas_ledger.authority_record_invocation(
    in_enrollment_hash TEXT, in_capability UUID, in_invocation UUID,
    in_rpc TEXT, in_body_digest TEXT, in_challenge_digest TEXT,
    in_response_epoch BIGINT, in_response_incarnation UUID
) RETURNS TEXT LANGUAGE plpgsql AS $$
DECLARE subject UUID;
BEGIN
    IF in_rpc='claim' THEN
        SELECT id INTO STRICT subject FROM atlas_ledger.authority_enrollment
            WHERE enrollment_hash=in_enrollment_hash;
    ELSE
        SELECT enrollment_id INTO STRICT subject FROM atlas_ledger.authority_capability WHERE id=in_capability;
    END IF;
    INSERT INTO atlas_ledger.authority_invocation_receipt
        (invocation_id,enrollment_id,capability_id,method,body_sha256,challenge_hash,
         response_epoch,response_incarnation)
        VALUES (in_invocation,subject,CASE WHEN in_rpc='claim' THEN NULL ELSE in_capability END,
            in_rpc,in_body_digest,in_challenge_digest,in_response_epoch,in_response_incarnation)
        ON CONFLICT (invocation_id) DO NOTHING;
    IF NOT FOUND THEN RETURN 'prior'; END IF;
    RETURN 'recorded';
END;
$$;
""",
)


def upgrade(connection: Connection) -> None:
    for statement in STATEMENTS:
        connection.exec_driver_sql(statement)
