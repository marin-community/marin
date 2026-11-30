# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from threading import Barrier
from uuid import UUID, uuid4

import pytest
from finestore.atlas.claim_control import PostgresClaimControl
from finestore.atlas.claimed_command import ClaimedCommandOutcome, run_claimed_command
from finestore.atlas.dispatch_claims import (
    DispatchClaim,
    DispatchClaimLost,
    DispatchState,
    claim_dispatch,
    expire_dispatch_claims,
    renew_dispatch_claim,
    request_dispatch,
    retry_dispatch_claim,
)
from finestore.atlas.dispatch_fencing import dispatch_write_scope
from finestore.testing.atlas import AtlasFixture
from finestore.testing.atlas_claims import set_dispatch_clock
from finestore.testing.atlas_dispatch import seed_dispatched_run
from sqlalchemy import Engine, text
from sqlalchemy.exc import DBAPIError

pytestmark = pytest.mark.docker
ACTOR = "service:new"


@pytest.fixture
def submitted(atlas_engine: Engine, atlas_case: AtlasFixture) -> DispatchClaim:
    values = seed_dispatched_run(atlas_engine, atlas_case, maximum_cost_microunits=10)
    with atlas_engine.begin() as connection:
        return request_dispatch(connection, UUID(values["intent"]), actor=ACTOR)


def claim(engine: Engine, submitted: DispatchClaim) -> DispatchClaim | None:
    return claim_dispatch(
        engine,
        submitted.request_id,
        generation=submitted.generation,
        job_name=submitted.job_name,
        incarnation_id=uuid4(),
        actor=ACTOR,
    )


def test_concurrent_startup_claims_commit_one_winner(atlas_engine: Engine, submitted: DispatchClaim):
    barrier = Barrier(2)

    def start() -> DispatchClaim | None:
        barrier.wait(timeout=10)
        return claim(atlas_engine, submitted)

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _: start(), range(2)))
    winners = [r for r in results if r is not None]
    assert len(winners) == 1
    assert winners[0].claim_epoch == 1 and winners[0].state == DispatchState.RUNNING
    with atlas_engine.connect() as connection:
        assert (
            connection.exec_driver_sql(
                "SELECT count(*) FROM atlas_ledger.dispatch_claim_event WHERE state='RUNNING'"
            ).scalar_one()
            == 1
        )


def test_expiry_records_failure_and_retry_uses_a_higher_epoch(atlas_engine: Engine, submitted: DispatchClaim):
    first = claim(atlas_engine, submitted)
    assert first is not None and first.lease_expires_at is not None
    with atlas_engine.begin() as connection:
        set_dispatch_clock(connection, first.lease_expires_at + timedelta(seconds=1))
    assert expire_dispatch_claims(atlas_engine) == (first.request_id,)
    with atlas_engine.connect() as connection:
        assert connection.exec_driver_sql("SELECT state,reason_code FROM atlas_ledger.dispatch_claim").one() == (
            "FAILED",
            "lease_expired",
        )
    retry = retry_dispatch_claim(atlas_engine, first.request_id, actor=ACTOR)
    assert retry.generation == submitted.generation + 1
    assert retry.job_name != submitted.job_name
    assert claim(atlas_engine, submitted) is None
    second = claim(atlas_engine, retry)
    assert second is not None and second.claim_epoch == first.claim_epoch + 1


def test_stale_epoch_write_rolls_back_after_retry(
    atlas_engine: Engine, submitted: DispatchClaim, atlas_case: AtlasFixture
):
    first = claim(atlas_engine, submitted)
    assert first is not None and first.lease_expires_at is not None
    with atlas_engine.begin() as connection:
        set_dispatch_clock(connection, first.lease_expires_at + timedelta(seconds=1))
    expire_dispatch_claims(atlas_engine)
    retry = retry_dispatch_claim(atlas_engine, first.request_id, actor=ACTOR)
    second = claim(atlas_engine, retry)
    assert second is not None
    artifact = str(uuid4())
    sql = text(
        "INSERT INTO atlas_ledger.artifact "
        "(id,kind,uri,object_version,region,sha256,bytes,produced_by_run_id,output_contract_id) "
        "VALUES (:id,'tasks','s3://fixture/candidate','immutable','fixture',repeat('a',64),1,:run,:contract)"
    )
    values = {"id": artifact, "run": atlas_case.run, "contract": atlas_case.contract}
    with pytest.raises(DBAPIError, match="stale or expired dispatch claim epoch"):
        with dispatch_write_scope(atlas_engine, first.fence(), actor=ACTOR) as connection:
            connection.execute(sql, values)
    with atlas_engine.connect() as connection:
        assert (
            connection.execute(
                text("SELECT count(*) FROM atlas_ledger.artifact WHERE id=:id"), {"id": artifact}
            ).scalar_one()
            == 0
        )
    with dispatch_write_scope(atlas_engine, second.fence(), actor=ACTOR) as connection:
        connection.execute(sql, values)
    with atlas_engine.connect() as connection:
        assert (
            connection.execute(
                text("SELECT count(*) FROM atlas_ledger.artifact WHERE id=:id"), {"id": artifact}
            ).scalar_one()
            == 1
        )


def test_duplicate_job_exits_before_its_task_process(atlas_engine: Engine, submitted: DispatchClaim, tmp_path):
    winner = claim(atlas_engine, submitted)
    assert winner is not None

    marker = tmp_path / "task-work"
    outcome = run_claimed_command(
        PostgresClaimControl(atlas_engine, ACTOR),
        request_id=submitted.request_id,
        generation=submitted.generation,
        job_name=submitted.job_name,
        argv=(
            sys.executable,
            "-c",
            "from pathlib import Path; import sys; Path(sys.argv[1]).write_text('ran')",
            str(marker),
        ),
        environment={},
    )
    assert outcome == ClaimedCommandOutcome.DUPLICATE
    assert not marker.exists()


def test_unstarted_dispatch_expires_without_scheduler_lookup(atlas_engine: Engine, submitted: DispatchClaim):
    with atlas_engine.begin() as connection:
        set_dispatch_clock(connection, submitted.start_deadline_at + timedelta(seconds=1))
    assert expire_dispatch_claims(atlas_engine) == (submitted.request_id,)
    assert claim(atlas_engine, submitted) is None
    with atlas_engine.connect() as connection:
        assert (
            connection.exec_driver_sql("SELECT reason_code FROM atlas_ledger.dispatch_claim").scalar_one()
            == "start_deadline_exceeded"
        )
    retry = retry_dispatch_claim(atlas_engine, submitted.request_id, actor=ACTOR)
    assert claim(atlas_engine, retry) is not None


def test_heartbeat_extends_live_lease_but_cannot_revive_expired_holder(atlas_engine: Engine, submitted: DispatchClaim):
    held = claim(atlas_engine, submitted)
    assert held is not None and held.lease_expires_at is not None
    with atlas_engine.begin() as connection:
        set_dispatch_clock(connection, held.lease_expires_at - timedelta(minutes=5))
    renewed = renew_dispatch_claim(atlas_engine, held.fence(), actor=ACTOR)
    assert renewed.claim_epoch == held.claim_epoch and renewed.lease_expires_at > held.lease_expires_at
    with atlas_engine.begin() as connection:
        set_dispatch_clock(connection, renewed.lease_expires_at + timedelta(seconds=1))
    with pytest.raises(DispatchClaimLost):
        renew_dispatch_claim(atlas_engine, held.fence(), actor=ACTOR)
    assert expire_dispatch_claims(atlas_engine) == (held.request_id,)


def test_expiry_at_commit_rolls_back_the_entire_write(atlas_engine: Engine, submitted: DispatchClaim):
    held = claim(atlas_engine, submitted)
    assert held is not None and held.lease_expires_at is not None
    with pytest.raises(DBAPIError, match="stale or expired dispatch claim epoch"):
        with dispatch_write_scope(atlas_engine, held.fence(), actor=ACTOR) as connection:
            connection.execute(
                text(
                    "INSERT INTO atlas_ledger.source (id,canonical_id,display_name,upstream_url) "
                    "VALUES (:id,'rollback-expired','fixture','https://example.invalid')"
                ),
                {"id": str(uuid4())},
            )
            set_dispatch_clock(connection, held.lease_expires_at + timedelta(seconds=1))
    with atlas_engine.connect() as connection:
        assert (
            connection.exec_driver_sql(
                "SELECT count(*) FROM atlas_ledger.source WHERE canonical_id='rollback-expired'"
            ).scalar_one()
            == 0
        )


def test_exit_zero_without_committed_stage_result_cannot_succeed(
    atlas_engine: Engine, submitted: DispatchClaim, tmp_path
):
    control = PostgresClaimControl(atlas_engine, ACTOR)
    marker = tmp_path / "attempted-work"
    with pytest.raises(DispatchClaimLost):
        run_claimed_command(
            control,
            request_id=submitted.request_id,
            generation=submitted.generation,
            job_name=submitted.job_name,
            argv=(
                sys.executable,
                "-c",
                "from pathlib import Path; import sys; Path(sys.argv[1]).write_text('ran')",
                str(marker),
            ),
            environment={},
        )
    assert marker.read_text() == "ran"
    with atlas_engine.connect() as connection:
        assert connection.exec_driver_sql("SELECT state FROM atlas_ledger.dispatch_claim").scalar_one() == "RUNNING"
