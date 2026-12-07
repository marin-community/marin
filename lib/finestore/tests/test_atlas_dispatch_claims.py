# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from threading import Barrier
from uuid import UUID, uuid4

import pytest
from finestore.atlas.claim_control import PostgresClaimControl
from finestore.atlas.claimed_command import (
    DUPLICATE_EXIT_CODE,
    ClaimedCommandOutcome,
    outcome_exit_code,
    run_claimed_command,
)
from finestore.atlas.dispatch_claims import (
    ANONYMOUS_INCARNATION,
    DispatchClaim,
    DispatchClaimLost,
    DispatchState,
    DispatchSuspect,
    NativeAttempt,
    adopt_owner_lease,
    claim_dispatch,
    close_dispatch_suspect,
    confirm_superseded_dispatch,
    expire_dispatch_claims,
    open_dispatch_suspects,
    renew_dispatch_claim,
    renew_owner_lease,
    request_dispatch,
    retry_dispatch_claim,
)
from finestore.atlas.dispatch_fencing import dispatch_write_scope
from finestore.atlas.execution_reconciliation import ClaimReconciliation, OwnerRecovery
from finestore.atlas.execution_service import ExecutionService
from finestore.atlas.reconciliation import UnresolvedDispatch
from finestore.testing.atlas import AtlasFixture
from finestore.testing.atlas_claims import set_dispatch_clock
from finestore.testing.atlas_dispatch import seed_dispatched_run
from finestore.testing.atlas_execution import (
    LocalPayloadVerifier,
    ScratchIntake,
    completion_request,
    execution_request,
    output_request,
)
from sqlalchemy import Engine, text
from sqlalchemy.exc import DBAPIError

pytestmark = pytest.mark.docker
ACTOR = "service:new"
# Simulated provider fields: the transport gate still has to verify native identity.
ATTEMPT_ZERO = "000000000000000a"
ATTEMPT_ONE = "000000000000000b"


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
        native=NativeAttempt(replica=0, attempt=0, uid=ATTEMPT_ZERO),
        incarnation_id=uuid4(),
        actor=ACTOR,
    )


def work_head_token(connection, submitted: DispatchClaim) -> int:
    return connection.execute(
        text(
            "SELECT fencing_token FROM atlas_ledger.aggregate_head "
            "WHERE aggregate_type='work_item' AND aggregate_id=:work"
        ),
        {"work": str(submitted.work_item_id)},
    ).scalar_one()


def test_concurrent_startup_claims_commit_one_winner(atlas_engine: Engine, submitted: DispatchClaim):
    barrier = Barrier(2)
    with atlas_engine.connect() as connection:
        prior_token = work_head_token(connection, submitted)

    def start() -> DispatchClaim | None:
        barrier.wait(timeout=10)
        return claim(atlas_engine, submitted)

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _: start(), range(2)))
    winners = [r for r in results if r is not None]
    assert len(winners) == 1
    assert winners[0].state == DispatchState.RUNNING
    with atlas_engine.connect() as connection:
        assert winners[0].claim_epoch == work_head_token(connection, submitted)
        assert winners[0].claim_epoch == prior_token + 1
        assert (
            connection.exec_driver_sql(
                "SELECT count(*) FROM atlas_ledger.dispatch_claim_event WHERE state='RUNNING'"
            ).scalar_one()
            == 1
        )


def test_native_preemption_attempt_one_supersedes_attempt_zero_with_live_lease(
    atlas_engine: Engine, submitted: DispatchClaim, monkeypatch, tmp_path
):
    # Local wrapper/real-PG regression only; native identity authentication is a
    # separate authority-transport gate. These are simulated provider fields.
    monkeypatch.setenv("IRIS_TASK_ID", f"{submitted.job_name}/0:0")
    monkeypatch.setenv("IRIS_ATTEMPT_UID", "000000000000000a")
    first = claim(atlas_engine, submitted)
    assert first is not None and first.lease_expires_at is not None
    with atlas_engine.begin() as connection:
        set_dispatch_clock(connection, first.lease_expires_at - timedelta(minutes=29, seconds=59))
        assert connection.execute(
            text("SELECT atlas_ledger.dispatch_clock() < :expiry"), {"expiry": first.lease_expires_at}
        ).scalar_one()

    monkeypatch.setenv("IRIS_TASK_ID", f"{submitted.job_name}/0:1")
    monkeypatch.setenv("IRIS_ATTEMPT_UID", "000000000000000b")
    marker = tmp_path / "native-retry-work"
    # Reaching the worker's deliberate failure proves attempt 1 was admitted;
    # returning DUPLICATE would suppress the native retry before any work.
    with pytest.raises(subprocess.CalledProcessError) as failure:
        outcome = run_claimed_command(
            PostgresClaimControl(atlas_engine, ACTOR),
            request_id=submitted.request_id,
            generation=submitted.generation,
            job_name=submitted.job_name,
            argv=(
                sys.executable,
                "-c",
                "from pathlib import Path; import sys; Path(sys.argv[1]).write_text('attempt-1'); sys.exit(7)",
                str(marker),
            ),
            environment={},
        )
        assert outcome != ClaimedCommandOutcome.DUPLICATE, "native attempt 1 was fenced as a duplicate"
    assert failure.value.returncode == 7
    assert marker.read_text() == "attempt-1"
    with atlas_engine.connect() as connection:
        epoch = connection.execute(
            text(
                "SELECT fencing_token FROM atlas_ledger.aggregate_head "
                "WHERE aggregate_type='work_item' AND aggregate_id=:work"
            ),
            {"work": str(submitted.work_item_id)},
        ).scalar_one()
        assert epoch == first.claim_epoch + 1
    with pytest.raises(DispatchClaimLost):
        renew_dispatch_claim(atlas_engine, first.fence(), actor=ACTOR)
    stale_source = str(uuid4())
    with pytest.raises(DBAPIError):
        with dispatch_write_scope(atlas_engine, first.fence(), actor=ACTOR) as connection:
            connection.execute(
                text(
                    "INSERT INTO atlas_ledger.source (id,canonical_id,display_name,upstream_url) "
                    "VALUES (:id,'stale-preempted-source','fixture','https://example.invalid')"
                ),
                {"id": stale_source},
            )
    with atlas_engine.connect() as connection:
        assert (
            connection.execute(
                text("SELECT count(*) FROM atlas_ledger.source WHERE id=:id"), {"id": stale_source}
            ).scalar_one()
            == 0
        )


def test_attempt_one_takeover_completes_the_work(atlas_engine: Engine, atlas_case: AtlasFixture, tmp_path):
    service = ExecutionService(
        atlas_engine,
        ClaimReconciliation(atlas_engine),
        LocalPayloadVerifier(tmp_path),
        ScratchIntake(atlas_engine),
        "service:execution",
    )
    with atlas_engine.begin() as connection:
        start = execution_request(connection, atlas_case)
    started = service.start_work(start)
    with atlas_engine.begin() as connection:
        request = request_dispatch(connection, start.dispatch.intent_id, actor="service:execution")

    def attempt(replica: int, index: int, uid: str) -> DispatchClaim:
        claimed = claim_dispatch(
            atlas_engine,
            request.request_id,
            generation=request.generation,
            job_name=request.job_name,
            native=NativeAttempt(replica=replica, attempt=index, uid=uid),
            incarnation_id=uuid4(),
            actor="service:execution",
        )
        assert claimed is not None
        return claimed

    attempt(0, 0, ATTEMPT_ZERO)
    holder = attempt(0, 1, ATTEMPT_ONE)
    with atlas_engine.connect() as connection:
        assert work_head_token(connection, request) == holder.claim_epoch

    command = output_request(start, started.lease, tmp_path)
    command = command.model_copy(
        update={"context": command.context.model_copy(update={"dispatch_fence": holder.fence()})}
    )
    registered = service.register_output(command)
    finish = completion_request(start, started.lease, registered.registration_id)
    finish = finish.model_copy(update={"context": finish.context.model_copy(update={"dispatch_fence": holder.fence()})})
    service.finish_stage(finish)
    with atlas_engine.connect() as connection:
        assert connection.exec_driver_sql("SELECT state FROM atlas_ledger.dispatch_claim").scalar_one() == "SUCCEEDED"
        assert connection.execute(
            text(
                "SELECT state,owner,lease_expires_at,fencing_token FROM atlas_ledger.aggregate_head "
                "WHERE aggregate_type='work_item' AND aggregate_id=:work"
            ),
            {"work": str(request.work_item_id)},
        ).one() == ("completed", None, None, holder.claim_epoch)


def close_with_termination_proof(engine: Engine, held: DispatchClaim, actor: str) -> bool:
    """The exact-incarnation termination row is positive proof for the owner."""
    return close_dispatch_suspect(
        engine,
        held.request_id,
        claim_epoch=held.claim_epoch,
        incarnation_id=held.incarnation_id or ANONYMOUS_INCARNATION,
        actor=actor,
        proof_kind="attempt_termination",
        proof_reference=held.incarnation_id or ANONYMOUS_INCARNATION,
    )


def test_expiry_records_failure_and_retry_uses_a_higher_epoch(atlas_engine: Engine, submitted: DispatchClaim):
    first = claim(atlas_engine, submitted)
    assert first is not None and first.lease_expires_at is not None
    with atlas_engine.begin() as connection:
        set_dispatch_clock(connection, first.lease_expires_at + timedelta(seconds=1))
    assert expire_dispatch_claims(atlas_engine) == (first.request_id,)
    with atlas_engine.connect() as connection:
        assert connection.exec_driver_sql("SELECT state,reason_code FROM atlas_ledger.dispatch_claim").one() == (
            "RUNNING",
            "claimed",
        )
        # Timeout alone never fails the claim: the expired lease is held suspect.
        assert (
            connection.execute(
                text("SELECT reason_code FROM atlas_ledger.dispatch_suspect WHERE request_id=:request"),
                {"request": str(first.request_id)},
            ).scalar_one()
            == "lease_expired"
        )
        # The holder-side termination is positive exact-incarnation evidence.
        assert confirm_superseded_dispatch(atlas_engine, first.fence(), actor=ACTOR) == "lease_lost"
    assert close_with_termination_proof(atlas_engine, first, ACTOR)
    with atlas_engine.connect() as connection:
        assert connection.exec_driver_sql("SELECT state,reason_code FROM atlas_ledger.dispatch_claim").one() == (
            "FAILED",
            "suspect_closed_attempt_termination",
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
    assert confirm_superseded_dispatch(atlas_engine, first.fence(), actor=ACTOR) == "lease_lost"
    assert close_with_termination_proof(atlas_engine, first, ACTOR)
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


def test_duplicate_job_exits_before_its_task_process(
    atlas_engine: Engine, submitted: DispatchClaim, tmp_path, monkeypatch
):
    winner = claim(atlas_engine, submitted)
    assert winner is not None
    with atlas_engine.connect() as connection:
        head_token = work_head_token(connection, submitted)

    # The auditor's companion regression: the same attempt slot with a distinct
    # process key loses with the DUPLICATE outcome before any worker execution,
    # and the work head keeps its fencing token.
    marker = tmp_path / "task-work"
    monkeypatch.setenv("IRIS_TASK_ID", f"{submitted.job_name}/0:0")
    monkeypatch.setenv("IRIS_ATTEMPT_UID", "0000000000000099")
    loser = run_claimed_command(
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
    assert loser == ClaimedCommandOutcome.DUPLICATE and outcome_exit_code(loser) == DUPLICATE_EXIT_CODE == 79
    assert not marker.exists()
    with atlas_engine.connect() as connection:
        assert work_head_token(connection, submitted) == head_token
        assert (
            connection.execute(
                text(
                    "SELECT count(*) FROM atlas_ledger.dispatch_claim_event WHERE native_attempt_uid='0000000000000099'"
                )
            ).scalar_one()
            == 0
        )

    # The wrapper entrypoint maps the same outcome to process exit 79.
    child_source = (
        "import os,sys;from uuid import UUID;from sqlalchemy import create_engine;"
        "from finestore.atlas.claim_control import PostgresClaimControl;"
        "from finestore.atlas.claimed_command import main;"
        "engine=create_engine(os.environ['ATLAS_TEST_ENGINE']);"
        f"sys.exit(main(PostgresClaimControl(engine,{ACTOR!r}),"
        "request_id=UUID(sys.argv[1]),generation=1,job_name=sys.argv[2],"
        "argv=(sys.executable,'-c','from pathlib import Path; "
        "Path(sys.argv[1]).write_text(chr(114)+chr(97)+chr(110))','" + str(tmp_path / "task-work-process") + "')))"
    )
    child = subprocess.run(
        (
            sys.executable,
            "-c",
            child_source,
            str(submitted.request_id),
            submitted.job_name,
        ),
        env={
            "PATH": os.environ["PATH"],
            "ATLAS_TEST_ENGINE": atlas_engine.url.render_as_string(hide_password=False),
            "IRIS_TASK_ID": f"{submitted.job_name}/0:0",
            "IRIS_ATTEMPT_UID": "0000000000000099",
        },
        capture_output=True,
        text=True,
    )
    assert child.returncode == 79, child.stderr
    assert not (tmp_path / "task-work-process").exists()


class AmbiguousReadback:
    """A scheduler whose lookups stay unresolved; never submits during lookup."""

    def __init__(self, reason: str) -> None:
        self.reason = reason
        self.lookups = 0

    def lookup(self, dispatch):
        self.lookups += 1
        return UnresolvedDispatch(reason=self.reason)


def wait_for_running_claim(engine: Engine, request: DispatchClaim, timeout: float = 15.0) -> None:
    """Wait until the request's claim is RUNNING; never race the wrapper's start."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        with engine.connect() as connection:
            state = connection.execute(
                text("SELECT state FROM atlas_ledger.dispatch_claim WHERE request_id=:request"),
                {"request": str(request.request_id)},
            ).scalar_one()
        if state == "RUNNING":
            return
        time.sleep(0.1)
    raise AssertionError("the wrapper never claimed RUNNING within the timeout")


def test_takeover_kills_the_superseded_child_and_the_winner_completes(
    atlas_engine: Engine, atlas_case: AtlasFixture, tmp_path, monkeypatch
):
    service = ExecutionService(
        atlas_engine,
        ClaimReconciliation(atlas_engine),
        LocalPayloadVerifier(tmp_path),
        ScratchIntake(atlas_engine),
        "service:execution",
    )
    with atlas_engine.begin() as connection:
        start = execution_request(connection, atlas_case)
    started = service.start_work(start)
    with atlas_engine.begin() as connection:
        request = request_dispatch(connection, start.dispatch.intent_id, actor="service:execution")
    monkeypatch.setenv("IRIS_TASK_ID", f"{request.job_name}/0:0")
    monkeypatch.setenv("IRIS_ATTEMPT_UID", ATTEMPT_ZERO)
    marker = tmp_path / "slow-child-work"
    startup = tmp_path / "slow-child-started"

    def superseded_child() -> None:
        control = PostgresClaimControl(atlas_engine, "service:execution")
        with pytest.raises(DispatchClaimLost, match="child terminated"):
            run_claimed_command(
                control,
                request_id=request.request_id,
                generation=request.generation,
                job_name=request.job_name,
                argv=(
                    sys.executable,
                    "-c",
                    "import sys,time;"
                    f"open({str(startup)!r},'w').write('started');"
                    "time.sleep(30);"
                    f"open({str(marker)!r},'w').write('late');sys.exit(0)",
                ),
                environment={},
                renewal_interval=1,
                termination_grace_seconds=2,
            )

    loser = threading.Thread(target=superseded_child)
    loser.start()
    # The loser's claim is live and its child has started before the takeover.
    wait_for_running_claim(atlas_engine, request)
    deadline = time.monotonic() + 10
    while not startup.exists() and time.monotonic() < deadline:
        time.sleep(0.1)
    assert startup.exists(), "the superseded child never started"
    winner = claim_dispatch(
        atlas_engine,
        request.request_id,
        generation=request.generation,
        job_name=request.job_name,
        native=NativeAttempt(replica=0, attempt=1, uid=ATTEMPT_ONE),
        incarnation_id=uuid4(),
        actor="service:execution",
    )
    assert winner is not None
    loser.join(timeout=30)
    assert not loser.is_alive()
    assert not marker.exists(), "the superseded child must die before it writes"
    with atlas_engine.connect() as connection:
        termination = connection.execute(
            text(
                "SELECT reason_code FROM atlas_ledger.dispatch_attempt_termination "
                "WHERE request_id=:request AND claim_epoch=:epoch"
            ),
            {"request": str(request.request_id), "epoch": winner.claim_epoch - 1},
        ).scalar_one_or_none()
        assert termination == "superseded_by_native_attempt"
        # The auditor's assertion: the winner's claim stays RUNNING and keeps working.
        row = connection.execute(
            text("SELECT state,claim_epoch FROM atlas_ledger.dispatch_claim WHERE request_id=:request"),
            {"request": str(request.request_id)},
        ).one()
        assert row.state == "RUNNING" and row.claim_epoch == winner.claim_epoch
    renewed = renew_dispatch_claim(atlas_engine, winner.fence(), actor="service:execution")
    assert renewed.claim_epoch == winner.claim_epoch and renewed.lease_expires_at > winner.lease_expires_at

    command = output_request(start, started.lease, tmp_path)
    command = command.model_copy(
        update={"context": command.context.model_copy(update={"dispatch_fence": winner.fence()})}
    )
    registered = service.register_output(command)
    finish = completion_request(start, started.lease, registered.registration_id)
    finish = finish.model_copy(update={"context": finish.context.model_copy(update={"dispatch_fence": winner.fence()})})
    service.finish_stage(finish)
    with atlas_engine.connect() as connection:
        assert connection.exec_driver_sql("SELECT state FROM atlas_ledger.dispatch_claim").scalar_one() == "SUCCEEDED"


def test_expired_lease_kills_the_child_and_confirms_the_loss(
    atlas_engine: Engine, submitted: DispatchClaim, monkeypatch, tmp_path
):
    monkeypatch.setenv("IRIS_TASK_ID", f"{submitted.job_name}/0:0")
    monkeypatch.setenv("IRIS_ATTEMPT_UID", ATTEMPT_ZERO)
    marker = tmp_path / "expired-child-work"
    control = PostgresClaimControl(atlas_engine, ACTOR)
    child = threading.Thread(
        target=lambda: run_claimed_command(
            control,
            request_id=submitted.request_id,
            generation=submitted.generation,
            job_name=submitted.job_name,
            argv=(
                sys.executable,
                "-c",
                "import time; time.sleep(30); open(sys.argv[1], 'w').write('late')",
                str(marker),
            ),
            environment={},
            renewal_interval=1,
            termination_grace_seconds=2,
        )
    )
    child.start()
    wait_for_running_claim(atlas_engine, submitted)
    with atlas_engine.begin() as connection:
        set_dispatch_clock(connection, datetime.now(UTC) + timedelta(minutes=35))
    child.join(timeout=30)
    assert not child.is_alive()
    assert not marker.exists(), "the child must die before it can write its marker"

    with atlas_engine.connect() as connection:
        assert (
            connection.execute(
                text("SELECT reason_code FROM atlas_ledger.dispatch_attempt_termination WHERE request_id=:request"),
                {"request": str(submitted.request_id)},
            ).scalar_one()
            == "lease_lost"
        )


def test_sigterm_ignored_child_dies_within_the_kill_grace(
    atlas_engine: Engine, submitted: DispatchClaim, monkeypatch, tmp_path
):
    monkeypatch.setenv("IRIS_TASK_ID", f"{submitted.job_name}/0:0")
    monkeypatch.setenv("IRIS_ATTEMPT_UID", ATTEMPT_ZERO)
    control = PostgresClaimControl(atlas_engine, ACTOR)
    started_at = time.monotonic()
    wrapper = threading.Thread(
        target=lambda: run_claimed_command(
            control,
            request_id=submitted.request_id,
            generation=submitted.generation,
            job_name=submitted.job_name,
            argv=(
                sys.executable,
                "-c",
                "import signal,sys,time;signal.signal(signal.SIGTERM,signal.SIG_IGN);time.sleep(60)",
            ),
            environment={},
            renewal_interval=1,
            termination_grace_seconds=2,
        )
    )
    wrapper.start()
    wait_for_running_claim(atlas_engine, submitted)
    with atlas_engine.begin() as connection:
        set_dispatch_clock(connection, datetime.now(UTC) + timedelta(minutes=35))
    wrapper.join(timeout=30)
    elapsed = time.monotonic() - started_at
    assert not wrapper.is_alive()
    assert elapsed < 20, "an ignored SIGTERM must be followed by SIGKILL within the grace bound"
    with atlas_engine.connect() as connection:
        assert (
            connection.execute(
                text("SELECT count(*) FROM atlas_ledger.dispatch_attempt_termination WHERE request_id=:request"),
                {"request": str(submitted.request_id)},
            ).scalar_one()
            == 1
        )


def test_owner_lease_adopts_renews_and_refuses_a_second_live_owner(atlas_engine: Engine, submitted: DispatchClaim):
    first = adopt_owner_lease(atlas_engine, "owner:a")
    assert first is not None and first.claim_epoch == 1
    assert adopt_owner_lease(atlas_engine, "owner:b") is None
    renewed = renew_owner_lease(atlas_engine, first)
    assert renewed.claim_epoch == 1 and renewed.lease_expires_at > first.lease_expires_at
    # A restarted owner adopts only after the previous lease expired.
    with atlas_engine.begin() as connection:
        set_dispatch_clock(connection, renewed.lease_expires_at + timedelta(seconds=1))
    second = adopt_owner_lease(atlas_engine, "owner:b")
    assert second is not None and second.claim_epoch == 2
    with pytest.raises(DispatchClaimLost):
        renew_owner_lease(atlas_engine, first)


def test_owner_restart_recovers_without_duplicate_or_invented_work(atlas_engine: Engine, atlas_case: AtlasFixture):

    values = seed_dispatched_run(atlas_engine, atlas_case, maximum_cost_microunits=10)
    request = UUID(values["intent"])
    with atlas_engine.begin() as connection:
        request_dispatch(connection, request, actor=ACTOR)
    scheduler = AmbiguousReadback("provider readback unavailable")
    first = OwnerRecovery(atlas_engine, scheduler, "service:owner").recover()
    assert first is not None
    # A second pass by the same owner renews and stays clean.
    again = OwnerRecovery(atlas_engine, scheduler, "service:owner").recover(first.lease)
    assert again is not None and not again.suspects
    assert again.unresolved_intent_ids == (request,)
    # The owner lease expired while the readback stayed ambiguous; the restart
    # adopts and still launches nothing and fails nothing.
    with atlas_engine.begin() as connection:
        set_dispatch_clock(connection, submitted_start_deadline(atlas_engine, request) + timedelta(seconds=1))
    restarted = OwnerRecovery(atlas_engine, scheduler, "service:owner:b").recover()
    assert restarted is not None and restarted.lease.claim_epoch == 2
    with atlas_engine.connect() as connection:
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.dispatch_launch").scalar_one() == 0


def submitted_start_deadline(engine: Engine, request: UUID):
    with engine.connect() as connection:
        return connection.execute(
            text("SELECT start_deadline_at FROM atlas_ledger.dispatch_claim WHERE request_id=:request"),
            {"request": str(request)},
        ).scalar_one()


def test_running_expired_raises_suspect_and_never_fails_by_timeout(atlas_engine: Engine, submitted: DispatchClaim):
    first = claim(atlas_engine, submitted)
    assert first is not None and first.lease_expires_at is not None
    with atlas_engine.begin() as connection:
        set_dispatch_clock(connection, first.lease_expires_at + timedelta(seconds=1))
    expire_dispatch_claims(atlas_engine)
    suspects = open_dispatch_suspects(atlas_engine)
    assert suspects == (
        DispatchSuspect(
            request_id=first.request_id,
            claim_epoch=first.claim_epoch,
            incarnation_id=first.incarnation_id,
            reason_code="lease_expired",
        ),
    )
    # No proof, no closure: the provider lookup stays ambiguous and the claim stands.
    with pytest.raises(DBAPIError, match="terminal observation"):
        close_dispatch_suspect(
            atlas_engine,
            first.request_id,
            claim_epoch=first.claim_epoch,
            incarnation_id=first.incarnation_id,
            actor="service:owner",
            proof_kind="provider_terminal",
            proof_reference=uuid4(),
        )
    with atlas_engine.connect() as connection:
        assert connection.exec_driver_sql("SELECT state FROM atlas_ledger.dispatch_claim").scalar_one() == "RUNNING"


def test_launch_reserved_deadline_raises_suspect_instead_of_failing(atlas_engine: Engine, atlas_case: AtlasFixture):
    values = seed_dispatched_run(atlas_engine, atlas_case, maximum_cost_microunits=10)
    request = UUID(values["intent"])
    with atlas_engine.begin() as connection:
        submitted = request_dispatch(connection, request, actor=ACTOR)
        connection.execute(
            text(
                "INSERT INTO atlas_ledger.dispatch_launch "
                "(id,request_id,generation,job_name,request_sha256,actor) "
                "SELECT gen_random_uuid(),c.request_id,c.generation,c.job_name,i.request_sha256,c.actor "
                "FROM atlas_ledger.dispatch_claim c JOIN atlas_ledger.dispatch_intent i ON i.id=c.request_id "
                "WHERE c.request_id=:request"
            ),
            {"request": str(request)},
        )
        set_dispatch_clock(connection, submitted.start_deadline_at + timedelta(seconds=1))
    expire_dispatch_claims(atlas_engine)
    suspects = open_dispatch_suspects(atlas_engine)
    assert suspects == (
        DispatchSuspect(
            request_id=request,
            claim_epoch=0,
            incarnation_id=ANONYMOUS_INCARNATION,
            reason_code="launch_unconfirmed",
        ),
    )
    with atlas_engine.connect() as connection:
        assert connection.exec_driver_sql("SELECT state FROM atlas_ledger.dispatch_claim").scalar_one() == "SUBMITTED"


def test_suspect_closes_only_with_positive_proof_and_retry_gets_the_next_token(
    atlas_engine: Engine, submitted: DispatchClaim
):
    first = claim(atlas_engine, submitted)
    assert first is not None and first.lease_expires_at is not None
    with atlas_engine.begin() as connection:
        set_dispatch_clock(connection, first.lease_expires_at + timedelta(seconds=1))
    expire_dispatch_claims(atlas_engine)
    # The holder confirms its own termination: exact-incarnation absence evidence.
    assert confirm_superseded_dispatch(atlas_engine, first.fence(), actor=ACTOR) == "lease_lost"
    assert close_dispatch_suspect(
        atlas_engine,
        first.request_id,
        claim_epoch=first.claim_epoch,
        incarnation_id=first.incarnation_id,
        actor=adopt_owner_lease(atlas_engine, "service:owner").actor,
        proof_kind="attempt_termination",
        proof_reference=first.incarnation_id,
    )
    suspects = open_dispatch_suspects(atlas_engine)
    assert suspects == (), "a closed suspect must not stand"
    with atlas_engine.connect() as connection:
        assert connection.exec_driver_sql("SELECT state,reason_code FROM atlas_ledger.dispatch_claim").one() == (
            "FAILED",
            "suspect_closed_attempt_termination",
        )
        assert (
            connection.execute(
                text("SELECT proof_kind FROM atlas_ledger.dispatch_suspect_closure WHERE request_id=:request"),
                {"request": str(first.request_id)},
            ).scalar_one()
            == "attempt_termination"
        )
    retry = retry_dispatch_claim(atlas_engine, first.request_id, actor=ACTOR)
    second = claim(atlas_engine, retry)
    assert second is not None and second.claim_epoch == first.claim_epoch + 1
    # An unknown claim can never raise a suspect row.
    with pytest.raises(DBAPIError):
        close_dispatch_suspect(
            atlas_engine,
            first.request_id,
            claim_epoch=second.claim_epoch,
            incarnation_id=second.incarnation_id,
            actor="service:owner",
            proof_kind="attempt_termination",
            proof_reference=second.incarnation_id,
        )


def test_takeover_refuses_lower_equal_or_cross_task_attempts(atlas_engine: Engine, submitted: DispatchClaim):
    first = claim(atlas_engine, submitted)
    assert first is not None
    with atlas_engine.connect() as connection:
        head_token = work_head_token(connection, submitted)

    def attempt(replica: int, index: int, uid: str) -> DispatchClaim | None:
        return claim_dispatch(
            atlas_engine,
            submitted.request_id,
            generation=submitted.generation,
            job_name=submitted.job_name,
            native=NativeAttempt(replica=replica, attempt=index, uid=uid),
            incarnation_id=uuid4(),
            actor=ACTOR,
        )

    # The same attempt with a different process, an equal index, a lower index,
    # and a different task slot all lose without advancing the head.
    assert attempt(0, 0, "00000000000000f2") is None  # equal index, distinct process
    assert attempt(0, 0, "00000000000000f3") is None  # equal index, another process
    with atlas_engine.connect() as connection:
        assert work_head_token(connection, submitted) == head_token
        assert (
            connection.execute(
                text("SELECT claim_epoch FROM atlas_ledger.dispatch_claim WHERE request_id=:request"),
                {"request": str(submitted.request_id)},
            ).scalar_one()
            == first.claim_epoch
        )
    # A higher integer index supersedes even when lexicographic order would not.
    higher = attempt(0, 10, "00000000000000fa")
    assert higher is not None and higher.claim_epoch == head_token + 1
    with atlas_engine.connect() as connection:
        assert work_head_token(connection, submitted) == head_token + 1
    # A different task slot never takes this request's lease.
    assert attempt(1, 11, "00000000000000fb") is None
    with atlas_engine.connect() as connection:
        assert work_head_token(connection, submitted) == head_token + 1
    # A lower index after the takeover is refused again.
    assert attempt(0, 9, "00000000000000fc") is None
    with atlas_engine.connect() as connection:
        assert work_head_token(connection, submitted) == head_token + 1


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
    atlas_engine: Engine, submitted: DispatchClaim, tmp_path, monkeypatch
):
    control = PostgresClaimControl(atlas_engine, ACTOR)
    monkeypatch.setenv("IRIS_TASK_ID", f"{submitted.job_name}/0:0")
    monkeypatch.setenv("IRIS_ATTEMPT_UID", ATTEMPT_ZERO)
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
