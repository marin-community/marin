# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Finding 5 closure regressions: pruning, cancellation, whole-job retry."""

import subprocess
import sys
from contextlib import contextmanager
from datetime import timedelta
from uuid import UUID, uuid4

import pytest
from finestore.atlas.claim_control import PostgresClaimControl
from finestore.atlas.claim_submission import submit_claimed
from finestore.atlas.claimed_command import run_claimed_command
from finestore.atlas.dispatch_claims import (
    NativeAttempt,
    claim_dispatch,
    close_dispatch_suspect,
    confirm_superseded_dispatch,
    expire_dispatch_claims,
    open_dispatch_suspects,
    prune_settled_dispatch_history,
    request_dispatch,
    retry_dispatch_claim,
)
from finestore.atlas.execution_reconciliation import ClaimReconciliation
from finestore.atlas.execution_service import ExecutionService
from finestore.atlas.reconciliation import (
    RootOutcome,
    TerminalDispatch,
    UnresolvedDispatch,
    reconcile_open_dispatches,
)
from finestore.atlas.rejection import ErrorClass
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
from sqlalchemy import Engine
from sqlalchemy.exc import DBAPIError

pytestmark = pytest.mark.docker
ACTOR = "service:new"
OWNER = "service:owner"


class Readback:
    """A scheduler boundary returning one scripted observation per lookup."""

    def __init__(self, *observations) -> None:
        self.observations = list(observations)
        self.seen: list[UUID] = []

    def lookup(self, dispatch):
        self.seen.append(dispatch.id)
        return self.observations.pop(0)


def terminal(outcome: RootOutcome, job: str) -> TerminalDispatch:
    return TerminalDispatch(
        scheduler_job=job,
        outcome=outcome,
        error_class=None if outcome is RootOutcome.SUCCEEDED else ErrorClass.INFRA,
        reason_code="scheduler_terminal",
        failure_attempts=0,
        preemption_attempts=0,
        cost_microunits=None,
    )


def claim(atlas_engine: Engine, submitted) -> object:
    return claim_dispatch(
        atlas_engine,
        submitted.request_id,
        generation=submitted.generation,
        job_name=submitted.job_name,
        native=NativeAttempt(replica=0, attempt=0, uid="000000000000000a"),
        incarnation_id=uuid4(),
        actor=ACTOR,
    )


def test_pruned_history_leaves_settled_work_unobserved(atlas_engine: Engine, atlas_case: AtlasFixture, tmp_path):
    values = seed_dispatched_run(atlas_engine, atlas_case, maximum_cost_microunits=30)
    exec_actor = "service:execution"
    service = ExecutionService(
        atlas_engine,
        ClaimReconciliation(atlas_engine),
        LocalPayloadVerifier(tmp_path),
        ScratchIntake(atlas_engine),
        exec_actor,
    )
    with atlas_engine.begin() as connection:
        start = execution_request(connection, atlas_case)
    started = service.start_work(start)
    with atlas_engine.begin() as connection:
        request = request_dispatch(connection, start.dispatch.intent_id, actor=exec_actor)
    claimed = claim_dispatch(
        atlas_engine,
        request.request_id,
        generation=request.generation,
        job_name=request.job_name,
        native=NativeAttempt(replica=0, attempt=0, uid="000000000000000a"),
        incarnation_id=uuid4(),
        actor=exec_actor,
    )
    assert claimed is not None
    command = output_request(start, started.lease, tmp_path)
    command = command.model_copy(
        update={"context": command.context.model_copy(update={"dispatch_fence": claimed.fence()})}
    )
    registered = service.register_output(command)
    finish = completion_request(start, started.lease, registered.registration_id)
    finish = finish.model_copy(update={"context": finish.context.model_copy(update={"dispatch_fence": claimed.fence()})})
    service.finish_stage(finish)
    with atlas_engine.begin() as connection:
        set_dispatch_clock(connection, claimed.lease_expires_at + timedelta(seconds=1))
    assert expire_dispatch_claims(atlas_engine) == ()
    with atlas_engine.connect() as connection:
        assert connection.exec_driver_sql("SELECT state FROM atlas_ledger.dispatch_claim").scalar_one() == "SUCCEEDED"

    pruned = prune_settled_dispatch_history(atlas_engine, request.request_id)
    assert pruned == 0, "a settled dispatch without readbacks has no observation history to prune"
    # The later recovery pass neither resurrects nor re-observes the settled
    # dispatch: its seeded intent never reaches the scheduler readback.
    scheduler = Readback(terminal(RootOutcome.SUCCEEDED, values["scheduler_job"]))
    reconcile_open_dispatches(atlas_engine, scheduler, actor=OWNER)
    assert str(request.request_id) not in [
        str(i) for i in scheduler.seen
    ], "a settled dispatch must not be re-observed after its history is pruned"


def test_prune_fails_closed_over_an_open_suspect(atlas_engine: Engine, atlas_case: AtlasFixture):
    values = seed_dispatched_run(atlas_engine, atlas_case, maximum_cost_microunits=10)
    with atlas_engine.begin() as connection:
        submitted = request_dispatch(connection, UUID(values["intent"]), actor=ACTOR)
    first = claim(atlas_engine, submitted)
    assert first is not None and first.lease_expires_at is not None
    with atlas_engine.begin() as connection:
        set_dispatch_clock(connection, first.lease_expires_at + timedelta(seconds=1))
    expire_dispatch_claims(atlas_engine)
    assert len(open_dispatch_suspects(atlas_engine)) == 1
    with pytest.raises(DBAPIError, match="settled claim"):
        prune_settled_dispatch_history(atlas_engine, first.request_id)
    # Closing with positive proof still leaves the work head live: no prune.
    assert confirm_superseded_dispatch(atlas_engine, first.fence(), actor=ACTOR) == "lease_lost"
    assert close_dispatch_suspect(
        atlas_engine,
        first.request_id,
        claim_epoch=first.claim_epoch,
        incarnation_id=first.incarnation_id,
        actor=OWNER,
        proof_kind="attempt_termination",
        proof_reference=first.incarnation_id,
    )
    with pytest.raises(DBAPIError, match="terminal work head"):
        prune_settled_dispatch_history(atlas_engine, first.request_id)


def test_cancellation_error_keeps_the_suspect_and_reservation(atlas_engine: Engine, atlas_case: AtlasFixture):
    values = seed_dispatched_run(atlas_engine, atlas_case, maximum_cost_microunits=20, failure_retries=0)
    with atlas_engine.begin() as connection:
        submitted = request_dispatch(connection, UUID(values["intent"]), actor=ACTOR)
    first = claim(atlas_engine, submitted)
    assert first is not None and first.lease_expires_at is not None
    with atlas_engine.begin() as connection:
        set_dispatch_clock(connection, first.lease_expires_at + timedelta(seconds=1))
    expire_dispatch_claims(atlas_engine)
    with atlas_engine.connect() as connection:
        exposure_before = connection.exec_driver_sql(
            "SELECT atlas_ledger.dispatch_cost_exposure(id) FROM atlas_ledger.execution"
        ).scalar_one()
    # The cancellation RPC fails: the readback is ambiguous, so nothing retires.
    scheduler = Readback(UnresolvedDispatch(reason="cancellation request lost"))
    result = reconcile_open_dispatches(atlas_engine, scheduler, actor=OWNER)
    assert result.unresolved_intent_ids == (submitted.request_id,)
    with atlas_engine.connect() as connection:
        assert connection.exec_driver_sql("SELECT state FROM atlas_ledger.dispatch_claim").scalar_one() == "RUNNING"
        assert len(open_dispatch_suspects(atlas_engine)) == 1
        exposure_after = connection.exec_driver_sql(
            "SELECT atlas_ledger.dispatch_cost_exposure(id) FROM atlas_ledger.execution"
        ).scalar_one()
    assert exposure_after == exposure_before, "an unresolved cancellation keeps its reservation"


def test_confirmed_cancellation_closes_with_recorded_cancellation(atlas_engine: Engine, atlas_case: AtlasFixture):
    values = seed_dispatched_run(atlas_engine, atlas_case, maximum_cost_microunits=20, failure_retries=0)
    with atlas_engine.begin() as connection:
        submitted = request_dispatch(connection, UUID(values["intent"]), actor=ACTOR)
    first = claim(atlas_engine, submitted)
    assert first is not None and first.lease_expires_at is not None
    with atlas_engine.begin() as connection:
        set_dispatch_clock(connection, first.lease_expires_at + timedelta(seconds=1))
    expire_dispatch_claims(atlas_engine)
    scheduler = Readback(terminal(RootOutcome.CANCELLED, values["scheduler_job"]))
    result = reconcile_open_dispatches(atlas_engine, scheduler, actor=OWNER)
    assert result.terminal_intent_ids == (submitted.request_id,)
    with atlas_engine.begin() as connection:
        observation = connection.exec_driver_sql(
            "SELECT id FROM atlas_ledger.dispatch_observation ORDER BY observed_at DESC LIMIT 1"
        ).scalar_one()
    assert close_dispatch_suspect(
        atlas_engine,
        submitted.request_id,
        claim_epoch=first.claim_epoch,
        incarnation_id=first.incarnation_id,
        actor=OWNER,
        proof_kind="recorded_cancellation",
        proof_reference=UUID(str(observation)),
    )
    with atlas_engine.connect() as connection:
        assert connection.exec_driver_sql("SELECT state,reason_code FROM atlas_ledger.dispatch_claim").one() == (
            "FAILED",
            "suspect_closed_recorded_cancellation",
        )


def test_individual_attempt_failure_never_retires_the_job(atlas_engine: Engine, atlas_case: AtlasFixture, monkeypatch):
    values = seed_dispatched_run(atlas_engine, atlas_case, maximum_cost_microunits=30)
    with atlas_engine.begin() as connection:
        submitted = request_dispatch(connection, UUID(values["intent"]), actor=ACTOR)
    monkeypatch.setenv("IRIS_TASK_ID", f"{submitted.job_name}/0:0")
    monkeypatch.setenv("IRIS_ATTEMPT_UID", "000000000000000a")
    with pytest.raises(subprocess.CalledProcessError):
        run_claimed_command(
            PostgresClaimControl(atlas_engine, ACTOR),
            request_id=submitted.request_id,
            generation=submitted.generation,
            job_name=submitted.job_name,
            argv=(sys.executable, "-c", "import sys; sys.exit(7)"),
            environment={},
            renewal_interval=1,
            termination_grace_seconds=2,
        )
    with atlas_engine.connect() as connection:
        assert connection.exec_driver_sql("SELECT state FROM atlas_ledger.dispatch_claim").scalar_one() == "FAILED"
        # The work item stays retryable: no terminal transition for the attempt.
        assert (
            connection.exec_driver_sql(
                "SELECT state FROM atlas_ledger.aggregate_head WHERE aggregate_type='work_item'"
            ).scalar_one()
            == "claimed"
        )
    retry = retry_dispatch_claim(atlas_engine, submitted.request_id, actor=ACTOR)
    assert retry.generation == submitted.generation + 1 and retry.job_name != submitted.job_name
    provider: list = []

    class Provider:
        @contextmanager
        def prepare(self, launch):
            provider.append(launch)
            yield self

        def submit(self):
            return None

    assert submit_claimed(atlas_engine, Provider(), submitted.request_id, actor=ACTOR)
    assert len(provider) == 1, "the retry generation launches exactly once"


def test_different_job_cannot_cross_a_live_predecessor_claim(atlas_engine: Engine, atlas_case: AtlasFixture):
    values = seed_dispatched_run(atlas_engine, atlas_case, maximum_cost_microunits=10)
    with atlas_engine.begin() as connection:
        submitted = request_dispatch(connection, UUID(values["intent"]), actor=ACTOR)
    first = claim(atlas_engine, submitted)
    assert first is not None and first.lease_expires_at is not None
    # A different job name loses while the predecessor claim is live: the
    # cross-generation re-bind is only reachable after the claim FAILED.
    loser = claim_dispatch(
        atlas_engine,
        submitted.request_id,
        generation=2,
        job_name=f"{submitted.job_name}-retry-2",
        native=NativeAttempt(replica=0, attempt=0, uid="000000000000000b"),
        incarnation_id=uuid4(),
        actor=ACTOR,
    )
    assert loser is None
    with atlas_engine.connect() as connection:
        assert connection.exec_driver_sql("SELECT state FROM atlas_ledger.dispatch_claim").scalar_one() == "RUNNING"


def test_final_retry_exhaustion_closes_the_whole_job_exactly_once(
    atlas_engine: Engine, atlas_case: AtlasFixture, monkeypatch
):
    # retry_budget 2 on the seeded execution: generations 1 and 2 may launch;
    # generation 3's reservation is refused before any RPC.
    values = seed_dispatched_run(atlas_engine, atlas_case, maximum_cost_microunits=30, failure_retries=0)
    with atlas_engine.begin() as connection:
        request = request_dispatch(connection, UUID(values["intent"]), actor=ACTOR)
    monkeypatch.setenv("IRIS_TASK_ID", f"{request.job_name}/0:0")
    monkeypatch.setenv("IRIS_ATTEMPT_UID", "000000000000000a")
    provider: list = []

    class Provider:
        @contextmanager
        def prepare(self, launch):
            provider.append(launch)
            yield self

        def submit(self):
            return None

    assert submit_claimed(atlas_engine, Provider(), request.request_id, actor=ACTOR)
    for generation in (1, 2):
        monkeypatch.setenv("IRIS_TASK_ID", f"{retry_job(request.job_name, generation)}/0:0")
        with pytest.raises(subprocess.CalledProcessError):
            run_claimed_command(
                PostgresClaimControl(atlas_engine, ACTOR),
                request_id=request.request_id,
                generation=generation,
                job_name=retry_job(request.job_name, generation),
                argv=(sys.executable, "-c", "import sys; sys.exit(7)"),
                environment={},
                renewal_interval=1,
                termination_grace_seconds=2,
            )
        retry = retry_dispatch_claim(atlas_engine, request.request_id, actor=ACTOR)
        assert retry.generation == generation + 1
        if generation == 1:
            assert submit_claimed(atlas_engine, Provider(), request.request_id, actor=ACTOR)
    with pytest.raises(DBAPIError, match="budget exhausted"):
        submit_claimed(atlas_engine, Provider(), request.request_id, actor=ACTOR)
    # The reconciler closes the whole job on the exhausted readback, exactly once.
    scheduler = Readback(terminal(RootOutcome.EXHAUSTED, request.job_name))
    result = reconcile_open_dispatches(atlas_engine, scheduler, actor=OWNER)
    assert result.terminal_intent_ids == (request.request_id,)
    again = reconcile_open_dispatches(
        atlas_engine, Readback(terminal(RootOutcome.EXHAUSTED, request.job_name)), actor=OWNER
    )
    assert again.terminal_intent_ids == ()
    with atlas_engine.connect() as connection:
        assert (
            connection.exec_driver_sql(
                "SELECT state FROM atlas_ledger.aggregate_head WHERE aggregate_type='work_item'"
            ).scalar_one()
            == "budget_exhausted"
        )
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.dispatch_launch").scalar_one() == 2


def retry_job(base: str, generation: int) -> str:
    """The deterministic retry generation name (generation 1 keeps the base)."""
    return base if generation == 1 else f"{base}-retry-{generation}"
