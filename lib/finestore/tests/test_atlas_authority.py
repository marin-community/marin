# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Authority token regressions: enrollments, capabilities, receipts, fencing."""

from datetime import timedelta
from uuid import UUID, uuid4

import pytest
from finestore.atlas.authority_service import (
    AuthorityRefusal,
    AuthorityService,
    _sqlstate,
)
from finestore.atlas.dispatch_claims import (
    DispatchClaim,
    NativeAttempt,
    claim_dispatch,
    request_dispatch,
)
from finestore.testing.atlas import AtlasFixture
from finestore.testing.atlas_claims import set_dispatch_clock
from finestore.testing.atlas_dispatch import seed_dispatched_run
from sqlalchemy import Engine, text
from sqlalchemy.exc import DBAPIError

pytestmark = pytest.mark.docker

ENROLLMENT_SECRET = "fixture-enrollment-secret"
SUPERVISOR_KEY = "fixture-supervisor-key"


ACTOR = "service:new"


@pytest.fixture
def service(atlas_engine: Engine) -> AuthorityService:
    return AuthorityService(atlas_engine, actor=ACTOR)


@pytest.fixture
def dispatched(atlas_engine: Engine, atlas_case: AtlasFixture) -> DispatchClaim:
    values = seed_dispatched_run(atlas_engine, atlas_case, maximum_cost_microunits=10)
    with atlas_engine.begin() as connection:
        return request_dispatch(connection, UUID(values["intent"]), actor=ACTOR)


def test_enrollment_is_scoped_to_one_generation(atlas_engine: Engine, service: AuthorityService, dispatched):
    enrollment = service.enroll(dispatched.request_id, dispatched.generation, ENROLLMENT_SECRET)
    with pytest.raises(DBAPIError) as repeat:
        service.enroll(dispatched.request_id, dispatched.generation, ENROLLMENT_SECRET)
    assert _sqlstate(repeat.value) == "23505", "the second enrollment for the generation is refused"
    with atlas_engine.connect() as connection:
        assert (
            connection.execute(
                text("SELECT count(*) FROM atlas_ledger.authority_enrollment WHERE id=:id"),
                {"id": str(enrollment)},
            ).scalar_one()
            == 1
        )
        assert connection.execute(
            text("SELECT allowed_operations FROM atlas_ledger.authority_enrollment WHERE id=:id"),
            {"id": str(enrollment)},
        ).scalar_one() == ["claim", "renew", "append_ledger"]


def test_claim_mints_the_capability_and_a_replay_returns_the_original(
    atlas_engine: Engine, service: AuthorityService, dispatched
):
    service.enroll(dispatched.request_id, dispatched.generation, ENROLLMENT_SECRET)
    invocation = uuid4()
    first = service.claim(
        dispatched.request_id,
        generation=dispatched.generation,
        job_name=dispatched.job_name,
        native=NativeAttempt(replica=0, attempt=0, uid="000000000000000a"),
        enrollment_secret=ENROLLMENT_SECRET,
        supervisor_key=SUPERVISOR_KEY,
        invocation_id=invocation,
    )
    assert first.state == "RUNNING"
    replay = service.claim(
        dispatched.request_id,
        generation=dispatched.generation,
        job_name=dispatched.job_name,
        native=NativeAttempt(replica=0, attempt=0, uid="000000000000000a"),
        enrollment_secret=ENROLLMENT_SECRET,
        supervisor_key=SUPERVISOR_KEY,
        invocation_id=invocation,
    )
    assert (replay.claim_epoch, replay.incarnation_id) == (first.claim_epoch, first.incarnation_id)
    with atlas_engine.connect() as connection:
        assert (
            connection.execute(
                text("SELECT count(*) FROM atlas_ledger.authority_invocation_receipt WHERE invocation_id=:id"),
                {"id": str(invocation)},
            ).scalar_one()
            == 1
        )
        capabilities = connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.authority_capability").scalar_one()
    assert capabilities == 1


def test_renew_replay_returns_the_prior_grant(atlas_engine: Engine, service: AuthorityService, dispatched):
    service.enroll(dispatched.request_id, dispatched.generation, ENROLLMENT_SECRET)
    first = service.claim(
        dispatched.request_id,
        generation=dispatched.generation,
        job_name=dispatched.job_name,
        native=NativeAttempt(replica=0, attempt=0, uid="000000000000000a"),
        enrollment_secret=ENROLLMENT_SECRET,
        supervisor_key=SUPERVISOR_KEY,
    )
    assert first is not None
    invocation = uuid4()
    renewed = service.renew(first.fence(), invocation_id=invocation)
    replay = service.renew(first.fence(), invocation_id=invocation)
    assert (replay.claim_epoch, replay.incarnation_id) == (renewed.claim_epoch, renewed.incarnation_id)
    with atlas_engine.connect() as connection:
        assert (
            connection.exec_driver_sql(
                "SELECT count(*) FROM atlas_ledger.authority_invocation_receipt WHERE method='renew'"
            ).scalar_one()
            == 1
        )


def test_losing_duplicate_mints_nothing(atlas_engine: Engine, service: AuthorityService, dispatched):
    service.enroll(dispatched.request_id, dispatched.generation, ENROLLMENT_SECRET)
    first = service.claim(
        dispatched.request_id,
        generation=dispatched.generation,
        job_name=dispatched.job_name,
        native=NativeAttempt(replica=0, attempt=0, uid="000000000000000a"),
        enrollment_secret=ENROLLMENT_SECRET,
        supervisor_key=SUPERVISOR_KEY,
    )
    assert first is not None
    with pytest.raises(AuthorityRefusal):
        service.claim(
            dispatched.request_id,
            generation=dispatched.generation,
            job_name=dispatched.job_name,
            native=NativeAttempt(replica=0, attempt=0, uid="000000000000000b"),
            enrollment_secret=ENROLLMENT_SECRET,
            supervisor_key=SUPERVISOR_KEY,
        )
    with atlas_engine.connect() as connection:
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.authority_capability").scalar_one() == 1


def test_revoked_enrollment_and_capability_refuse_at_once(atlas_engine: Engine, service: AuthorityService, dispatched):
    service.enroll(dispatched.request_id, dispatched.generation, ENROLLMENT_SECRET)
    first = service.claim(
        dispatched.request_id,
        generation=dispatched.generation,
        job_name=dispatched.job_name,
        native=NativeAttempt(replica=0, attempt=0, uid="000000000000000a"),
        enrollment_secret=ENROLLMENT_SECRET,
        supervisor_key=SUPERVISOR_KEY,
    )
    with atlas_engine.begin() as connection:
        enrollment_id = connection.exec_driver_sql("SELECT id FROM atlas_ledger.authority_enrollment").scalar_one()
        capability_id = connection.exec_driver_sql("SELECT id FROM atlas_ledger.authority_capability").scalar_one()
        connection.execute(
            text("SELECT atlas_ledger.revoke_authority_enrollment(:enrollment,'service:owner','superseded')"),
            {"enrollment": str(enrollment_id)},
        )
        connection.execute(
            text("SELECT atlas_ledger.revoke_authority_capability(:capability,'service:owner','superseded')"),
            {"capability": str(capability_id)},
        )
    with pytest.raises(AuthorityRefusal):
        service.renew(first.fence())
    with pytest.raises(AuthorityRefusal):
        service.append_ledger(first.fence(), "register_output", "body")


def test_superseded_capability_is_fenced_immediately_mid_ttl(
    atlas_engine: Engine, service: AuthorityService, dispatched
):
    service.enroll(dispatched.request_id, dispatched.generation, ENROLLMENT_SECRET)
    first = service.claim(
        dispatched.request_id,
        generation=dispatched.generation,
        job_name=dispatched.job_name,
        native=NativeAttempt(replica=0, attempt=0, uid="000000000000000a"),
        enrollment_secret=ENROLLMENT_SECRET,
        supervisor_key=SUPERVISOR_KEY,
    )
    with atlas_engine.connect() as connection:
        expires_at = connection.exec_driver_sql("SELECT expires_at FROM atlas_ledger.authority_capability").scalar_one()
    assert expires_at is not None, "the capability carries a TTL before the takeover"
    # Take over while the 0:0 capability is well inside its TTL.
    winner = claim_dispatch(
        atlas_engine,
        dispatched.request_id,
        generation=dispatched.generation,
        job_name=dispatched.job_name,
        native=NativeAttempt(replica=0, attempt=1, uid="000000000000000b"),
        incarnation_id=uuid4(),
        actor=ACTOR,
    )
    assert winner is not None and winner.claim_epoch == first.claim_epoch + 1
    with pytest.raises(AuthorityRefusal):
        service.renew(first.fence())
    with atlas_engine.connect() as connection:
        assert (
            connection.exec_driver_sql(
                "SELECT count(*) FROM atlas_ledger.authority_invocation_receipt WHERE method='renew'"
            ).scalar_one()
            == 0
        ), "the fenced invocation records no receipt"


def test_challenge_reuse_across_invocations_is_refused(atlas_engine: Engine, service: AuthorityService, dispatched):
    service.enroll(dispatched.request_id, dispatched.generation, ENROLLMENT_SECRET)
    first = service.claim(
        dispatched.request_id,
        generation=dispatched.generation,
        job_name=dispatched.job_name,
        native=NativeAttempt(replica=0, attempt=0, uid="000000000000000a"),
        enrollment_secret=ENROLLMENT_SECRET,
        supervisor_key=SUPERVISOR_KEY,
    )
    assert first is not None
    # A replayed renewal with the SAME invocation returns the prior receipt;
    # a different invocation must present a fresh challenge.
    renewed = service.renew(first.fence(), invocation_id=uuid4())
    assert renewed.lease_expires_at > first.lease_expires_at
    with atlas_engine.connect() as connection:
        challenge = connection.exec_driver_sql(
            "SELECT challenge_hash FROM atlas_ledger.authority_invocation_receipt ORDER BY recorded_at DESC LIMIT 1"
        ).scalar_one()
    with pytest.raises(Exception, match="challenge was already used"):
        # The possession check is read-only, but a refusal aborts its own
        # transaction; the aborted block rolls back and never commits.
        with atlas_engine.begin() as connection:
            connection.execute(
                text(
                    "SELECT atlas_ledger.authority_possession("
                    " (SELECT enrollment_hash FROM atlas_ledger.authority_enrollment),"
                    " (SELECT id FROM atlas_ledger.authority_capability),"
                    " :fresh_invocation,'renew',:body,:challenge,'renew')"
                ),
                {
                    "fresh_invocation": str(uuid4()),
                    "body": "0" * 64,
                    "challenge": challenge,
                },
            )
            # The aborted statement rolls the transaction back; the connection
            # cannot run anything further in this block.


def test_operation_scope_refuses_append_and_flip(atlas_engine: Engine, service: AuthorityService, dispatched):
    service.enroll(dispatched.request_id, dispatched.generation, ENROLLMENT_SECRET)
    first = service.claim(
        dispatched.request_id,
        generation=dispatched.generation,
        job_name=dispatched.job_name,
        native=NativeAttempt(replica=0, attempt=0, uid="000000000000000a"),
        enrollment_secret=ENROLLMENT_SECRET,
        supervisor_key=SUPERVISOR_KEY,
    )
    assert first is not None
    assert service.append_ledger(first.fence(), "register_output", "payload").startswith("accepted:")
    with pytest.raises(AuthorityRefusal):
        service.append_ledger(first.fence(), "drop_table", "payload")
    with pytest.raises(AuthorityRefusal, match="no capability"):
        service.flip_pointer(first.fence(), binding_id=uuid4())


def test_expiry_uses_the_database_clock(atlas_engine: Engine, service: AuthorityService, dispatched):
    service.enroll(dispatched.request_id, dispatched.generation, ENROLLMENT_SECRET)
    first = service.claim(
        dispatched.request_id,
        generation=dispatched.generation,
        job_name=dispatched.job_name,
        native=NativeAttempt(replica=0, attempt=0, uid="000000000000000a"),
        enrollment_secret=ENROLLMENT_SECRET,
        supervisor_key=SUPERVISOR_KEY,
    )
    with atlas_engine.connect() as connection:
        expires_at = connection.exec_driver_sql("SELECT expires_at FROM atlas_ledger.authority_capability").scalar_one()
    with atlas_engine.begin() as connection:
        # Move the database clock beyond the capability's fifteen-minute TTL,
        # independent of the dispatch lease duration.
        set_dispatch_clock(connection, expires_at + timedelta(seconds=1))
    with pytest.raises(AuthorityRefusal):
        service.renew(first.fence())
