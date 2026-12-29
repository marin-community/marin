# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import asyncio
import json
from contextlib import ExitStack
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from types import SimpleNamespace

import pytest
from daytona import DaytonaConnectionError
from finestore.rl.rollouts import read_rollout, read_rollout_group
from finestore.rl.run_records import run_records_root
from rolloutengine.test_support import shell_call
from rolloutengine.models import CLEANUP_ERRORS_DIAGNOSTIC
from shellbox.backends.shellsim.machine import ShellSimMachineFactory
from shellbox.backends.docker.machine import DockerMachineFactory
from shellbox.backends.daytona.errors import machine_errors
from shellbox.context import ShellboxContext
from taskcompendium.models import ResourceGroups, ScriptGrader
from taskcompendium.runtime.resources import inline_resource
from tests.cpu.task_specs import NATIVE_ENVIRONMENT
from hydra import compose, initialize_config_dir
from shellbox.machine import Machine as ShellboxMachine
from shellbox.machine import Backend, Command, Machine, MachineOperationFailed, MachineSpec, Result
from shellbox.task import MachineFactory
from skyrl_train.config.rollout_validation import Refill
from skyrl_train.rollouts import activity
from skyrl_train.rollouts.activity import ResponseActivity, activity_fields
from skyrl_train.rollouts.archive import RolloutArchive
from skyrl_train.rollouts.buffer import RolloutLease, RolloutTask
from skyrl_train.rollouts.task_projections import WholeTaskProjection
from skyrl_train.rollouts.task_worker import TaskRolloutWorker, TaskRolloutWorkerSpec
from skyrl_train.rollouts.workers import WorkerShard
from rigging.task_errors import (
    ENVIRONMENT_START_TIMEOUT_ERROR,
    TRIAL_TIMEOUT_ERROR,
    RetrySettings,
    RetryDisposition,
)
from skyrl_train.trajectory_runners.model_clients import ModelServerError
from daytona import DaytonaError
from skyrl_train.trajectory_runners.types import TaskRequestBatch, TrajectoryBatch
from skyrl_train.rollouts.training_record import TrainingRollout
from tests.cpu.task_specs import SHELL_ENVIRONMENT, lowered_task, task_input, text_task

from cloud.iris.tests.task_worker_fixtures import ScriptedClient, WorkerTokenizer, sampled_reply

RETRY_SETTINGS = RetrySettings(jitter=0, max_retries=2, min_wait_sec=1, wait_multiplier=2)

SETUP_ENVIRONMENT = SHELL_ENVIRONMENT.model_copy(update={"setup_commands": ("true",)})


class Reset(StrEnum):
    CREATE = "create"
    COMMAND = "command"
    UPLOAD = "upload"


@dataclass
class ResettingMachine(ShellboxMachine):
    machine: Machine
    connection_resets: bool
    operation: Reset

    @machine_errors("run")
    async def run(self, command: Command) -> Result:
        if self.connection_resets and self.operation is Reset.COMMAND:
            raise DaytonaConnectionError("Failed to execute command: [Errno 104] Connection reset by peer")
        return await self.machine.run(command)

    @machine_errors("upload")
    async def upload(self, source: Path, target: str) -> None:
        if self.connection_resets and self.operation is Reset.UPLOAD:
            raise DaytonaConnectionError("Connection reset while uploading resources")
        await self.machine.upload(source, target)

    async def download(self, source: str, target: Path) -> None:
        await self.machine.download(source, target)

    async def close(self) -> None:
        await self.machine.close()


@dataclass
class ResettingFactory:
    """Reset the connection of the first ``failures`` machines, as Daytona does."""

    failures: int
    reset: Reset = Reset.CREATE
    backend: Backend = Backend.SHELLSIM
    creations: int = 0

    def matches(self, spec: MachineSpec) -> bool:
        return ShellSimMachineFactory().matches(spec)

    @machine_errors("create")
    async def create(self, spec: MachineSpec) -> Machine:
        self.creations += 1
        fails = self.creations <= self.failures
        if fails and self.reset == Reset.CREATE:
            raise DaytonaConnectionError("Failed to upload file: [Errno 104] Connection reset by peer")
        return ResettingMachine(await ShellSimMachineFactory().create(spec), connection_resets=fails, operation=self.reset)


@dataclass
class RolloutEvidence:
    result: TrainingRollout
    waits: list[float]
    batch: TrajectoryBatch


async def rollout_evidence(
    worker_config,
    *factories: MachineFactory,
    environment=SHELL_ENVIRONMENT,
    replies=None,
    retry=RETRY_SETTINGS,
    resources=None,
    grader=None,
    attempt_timeout=None,
):
    waits = []

    async def wait(delay):
        waits.append(delay)

    task = text_task().model_copy(update={"environment_requirements": environment})
    if resources is not None:
        task = task.model_copy(update={"resources": resources})
    if grader is not None:
        task = task.model_copy(update={"grader": grader})
    machines = ShellboxContext(factories)
    worker = TaskRolloutWorker(
        worker_config,
        WholeTaskProjection(worker_config, WorkerTokenizer()),
        ScriptedClient(replies or [sampled_reply("Done")]),
        machines,
        retry_wait=wait,
        retry=retry,
        shutdown_timeout=5,
    )
    lowered = lowered_task(task, max_turns=2, machine=True, verifier=grader is not None, attempt_timeout=attempt_timeout)
    request = TaskRequestBatch(rows=(task_input(lowered),))
    try:
        (result,) = await worker.generate(request)
        batch = worker.projection.project([result], request)
    finally:
        await worker.shutdown()
    return RolloutEvidence(result, waits, batch)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("failures", "recovers"),
    [(RETRY_SETTINGS.max_retries, True), (RETRY_SETTINGS.max_retries + 1, False)],
    ids=["recovers", "gives-up"],
)
async def test_lost_connection_at_machine_start_restarts_the_rollout(worker_config, failures, recovers):
    factory = ResettingFactory(failures)
    evidence = await rollout_evidence(worker_config, factory)
    assert factory.creations == RETRY_SETTINGS.max_retries + 1
    assert (evidence.result.failure is None) == recovers
    # Each restart waits first, because the resets arrive in bursts.
    assert len(evidence.waits) == RETRY_SETTINGS.max_retries and all(wait > 0 for wait in evidence.waits)
    assert evidence.result.metrics["rollout_retries"] == RETRY_SETTINGS.max_retries


@pytest.mark.asyncio
async def test_trial_clock_during_machine_start_masks_instead_of_scoring_zero(worker_config):
    class SlowStartFactory(ResettingFactory):
        async def create(self, spec):
            await asyncio.sleep(0.15)
            return await super().create(spec)

    worker_config.error_handling = {
        "enable_error_classification": True,
        "zero_exceptions": [TRIAL_TIMEOUT_ERROR],
    }
    factory = SlowStartFactory(failures=0)
    retry = RETRY_SETTINGS.model_copy(update={"exclude_exceptions": {TRIAL_TIMEOUT_ERROR}})
    evidence = await rollout_evidence(worker_config, factory, retry=retry, attempt_timeout=0.05)

    assert factory.creations == 1
    assert evidence.result.failure.exception_type == ENVIRONMENT_START_TIMEOUT_ERROR
    assert evidence.result.failure.operation == "start"
    assert evidence.batch["error_treatments"] == ["mask"]
    assert evidence.batch["exclude_from_baseline"] == [True]
    assert not any(evidence.batch["loss_masks"][0])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "operation, environment, resources",
    [
        (Reset.COMMAND, SETUP_ENVIRONMENT, None),
        (Reset.UPLOAD, SHELL_ENVIRONMENT, ResourceGroups(worker=(inline_resource("input.txt", b"task input"),))),
    ],
    ids=["setup-command", "resource-upload"],
)
async def test_connection_loss_before_first_model_turn_restarts_machine(
    worker_config, operation, environment, resources
):
    factory = ResettingFactory(failures=1, reset=operation)
    evidence = await rollout_evidence(worker_config, factory, environment=environment, resources=resources)
    assert factory.creations == 2
    assert evidence.waits == [1]
    assert evidence.result.failure is None


@pytest.mark.asyncio
async def test_lost_connection_in_a_model_command_keeps_the_failure(worker_config):
    factory = ResettingFactory(failures=1, reset=Reset.COMMAND)
    replies = [sampled_reply(None, tool_calls=shell_call("true")["tool_calls"])]
    evidence = await rollout_evidence(worker_config, factory, replies=replies)
    assert factory.creations == 1
    assert evidence.waits == []
    assert evidence.result.failure.exception_type == "TaskMachineError"
    assert evidence.batch["error_treatments"] == ["mask"]
    assert evidence.batch["exclude_from_baseline"] == [True]
    assert not any(evidence.batch["loss_masks"][0])


@pytest.mark.asyncio
async def test_task_obeys_zero_retry_budget(worker_config):
    factory = ResettingFactory(failures=1)
    evidence = await rollout_evidence(
        worker_config,
        factory,
        retry=RetrySettings(
            jitter=0,
        ),
    )
    assert factory.creations == 1
    assert evidence.waits == []
    assert evidence.result.failure.exception_type == "TaskMachineError"


@pytest.mark.asyncio
async def test_permanent_provider_failure_does_not_restart_the_machine(worker_config):
    class UnauthorizedFactory(ResettingFactory):
        @machine_errors("create")
        async def create(self, _spec):
            self.creations += 1
            raise DaytonaError("unauthorized", status_code=401)

    factory = UnauthorizedFactory(failures=1)
    evidence = await rollout_evidence(worker_config, factory)
    assert factory.creations == 1
    assert evidence.waits == []
    assert evidence.result.failure.cause_type == "DaytonaError"
    assert evidence.result.failure.provider_status_code == 401


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failure, disposition",
    [
        (DaytonaConnectionError("Connection reset during grading"), RetryDisposition.TRANSIENT),
        (MachineOperationFailed("Docker staging failed"), RetryDisposition.UNKNOWN),
    ],
)
async def test_machine_failure_during_grading_keeps_the_sampled_rollout(worker_config, failure, disposition):
    class UnavailableVerifier(DockerMachineFactory):
        @machine_errors("create")
        async def create(self, _spec):
            raise failure

    factory = ResettingFactory(failures=0)
    grader = ScriptGrader(argv=("true",), placement={"kind": "grader_machine", "environment": NATIVE_ENVIRONMENT})
    evidence = await rollout_evidence(worker_config, factory, UnavailableVerifier(), grader=grader)
    assert factory.creations == 1
    assert evidence.waits == []
    assert evidence.result.failure.exception_type == "TaskMachineError"
    assert evidence.result.failure.operation == "grade"
    assert evidence.result.failure.retry_disposition is disposition
    assert evidence.result.steps
    assert evidence.batch["error_treatments"] == ["mask"]
    assert evidence.batch["exclude_from_baseline"] == [True]
    assert not any(evidence.batch["loss_masks"][0])


@pytest.mark.asyncio
async def test_yaml_spec_worker_retries_machine_start(monkeypatch, tmp_path):
    attempt_id = "retry-fixture"
    directory = Path(__file__).resolve().parents[3] / "skyrl-train/skyrl_train/config"
    with initialize_config_dir(config_dir=str(directory), version_base=None):
        config = compose(
            config_name="ppo_base_config",
            overrides=[
                "+environment.task_sessions.retry.max_retries=2",
                "+environment.task_sessions.retry.wait_multiplier=2",
                "+environment.task_sessions.retry.jitter=0",
                "trajectory_runner.max_concurrent_training_machine_tasks=1",
                f"trainer.export_path={tmp_path}",
                f"+runtime.attempt_id={attempt_id}",
            ],
        )
    factory = ResettingFactory(failures=2)
    machines = ShellboxContext((factory,))
    monkeypatch.setattr("skyrl_train.rollouts.task_worker.machine_contexts", lambda _: (machines, machines))
    worker = TaskRolloutWorkerSpec.from_config(config, []).build(WorkerTokenizer(), WorkerShard(0, 1))
    worker.model_client = ScriptedClient([sampled_reply("Done")])
    waits = []

    async def wait(delay):
        report = worker.activity.snapshot()
        assert report.machine_free == 1 and report.machine_in_use == 0
        waits.append(delay)

    worker.retry_wait = wait
    task = text_task().model_copy(update={"environment_requirements": SHELL_ENVIRONMENT})
    request = TaskRequestBatch(rows=(task_input(lowered_task(task, max_turns=2, machine=True)),))
    try:
        (result,) = await worker.generate(request)
    finally:
        await worker.shutdown()
    assert result.failure is None
    assert factory.creations == 3
    assert waits == [1, 2]
    final = read_rollout(run_records_root(str(tmp_path)), attempt_id=attempt_id, rollout_id=result.rollout_id)
    assert final is not None
    records = read_rollout_group(run_records_root(str(tmp_path)), attempt_id=attempt_id, group_id=final.attempt.group_id)
    assert [record.attempt.retry_index for record in records] == [0, 1, 2]
    assert all(not record.conversations for record in records[:2])
    assert len({record.attempt.rollout_id for record in records}) == 3
    assert [record.attempt.failure.operation if record.attempt.failure else None for record in records] == ["start", "start", None]
    assert {metric.name: metric.value for metric in final.attempt.metrics}["rollout_retries"] == 2
    assert "timing/task_slot_wait" not in result.metrics
    assert "timing/training_machine_slot_wait" not in result.metrics


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failure", [ConnectionError("connection reset"), ModelServerError("server_error", "fixture", 503)]
)
async def test_model_failure_after_sampled_work_does_not_restart(worker_config, failure):
    factory = ResettingFactory(failures=0)
    replies = [sampled_reply(None, tool_calls=shell_call("true")["tool_calls"]), failure]
    evidence = await rollout_evidence(worker_config, factory, replies=replies)
    assert factory.creations == 1
    assert evidence.waits == []
    assert evidence.result.steps
    assert evidence.result.failure.retry_disposition is RetryDisposition.TRANSIENT


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("exit_code", "retries", "disposition"),
    [(2, 0, RetryDisposition.PERMANENT), (137, 1, RetryDisposition.TRANSIENT)],
    ids=["task-failure", "signal-exit"],
)
async def test_agent_setup_retries_signal_exit(worker_config, exit_code, retries, disposition):
    setup_error = "missing snapshot 2f18c31c8ad595a4ed0dbc9a5e592fd20b71318d"
    environment = SHELL_ENVIRONMENT.model_copy(
        update={"setup_commands": (f"echo '{setup_error}' >&2; exit {exit_code}",)}
    )
    evidence = await rollout_evidence(
        worker_config,
        ResettingFactory(failures=0),
        environment=environment,
        retry=RetrySettings(max_retries=1, jitter=0),
    )
    assert evidence.result.failure is not None
    assert evidence.result.failure.diagnostics["setup_exit_code"] == exit_code
    assert evidence.result.failure.diagnostics["setup_stderr"] == setup_error
    assert evidence.result.failure.retry_disposition is disposition
    assert evidence.result.metrics["rollout_retries"] == retries
    assert len(evidence.waits) == retries


@pytest.mark.asyncio
async def test_unconfirmed_cleanup_keeps_a_transient_startup_failure_terminal(worker_config):
    close_error = ConnectionError("cleanup confirmation lost")

    class FailedCleanupMachine(ResettingMachine):
        async def close(self):
            await self.machine.close()
            raise close_error

    class FailedCleanupFactory(ResettingFactory):
        async def create(self, spec):
            self.creations += 1
            return FailedCleanupMachine(
                await ShellSimMachineFactory().create(spec), connection_resets=True, operation=Reset.UPLOAD
            )

    factory = FailedCleanupFactory(failures=1)
    waits = []

    async def wait(delay):
        waits.append(delay)

    task = text_task().model_copy(
        update={
            "environment_requirements": SHELL_ENVIRONMENT,
            "resources": ResourceGroups(worker=(inline_resource("input.txt", b"task input"),)),
        }
    )
    worker = TaskRolloutWorker(
        worker_config,
        WholeTaskProjection(worker_config, WorkerTokenizer()),
        ScriptedClient([sampled_reply()]),
        ShellboxContext((factory,)),
        retry=RETRY_SETTINGS,
        retry_wait=wait,
        shutdown_timeout=5,
    )
    request = TaskRequestBatch(rows=(task_input(lowered_task(task, machine=True)),))
    try:
        (result,) = await worker.generate(request)
    finally:
        await worker.shutdown()
    assert factory.creations == 1
    assert waits == []
    assert not result.steps
    assert result.grade.diagnostics[CLEANUP_ERRORS_DIAGNOSTIC]
    assert result.failure.retry_disposition is RetryDisposition.TRANSIENT


@pytest.mark.asyncio
async def test_completion_refill_keeps_slot_across_machine_retries(worker_config):
    factory = ResettingFactory(failures=2)
    events = []

    async def wait(_delay):
        assert worker.activity.snapshot().families["fixture"].count == 1
        events.append("retry")

    async def finish_response(lease_id, index):
        assert not worker.activity.snapshot().families
        events.append((lease_id, index))

    async def write_rollout(_lease, _group):
        events.append("commit")

    writer = SimpleNamespace(
        finish_response=finish_response,
        write_rollout=write_rollout,
    )
    worker = TaskRolloutWorker(
        worker_config,
        WholeTaskProjection(worker_config, WorkerTokenizer()),
        ScriptedClient([sampled_reply("Done")]),
        ShellboxContext((factory,)),
        retry_wait=wait,
        retry=RETRY_SETTINGS,
        shutdown_timeout=5,
    )
    task = text_task().model_copy(update={"environment_requirements": SHELL_ENVIRONMENT})
    request = TaskRequestBatch(rows=(task_input(lowered_task(task, max_turns=2, machine=True)),))
    lease = RolloutLease("prompt", 1, 1, refill=Refill.COMPLETION)
    try:
        await worker.run_task(RolloutTask(lease, {"uid": task.id}, request), writer)
    finally:
        await worker.shutdown()
    assert events == ["retry", "retry", ("prompt", 0), "commit"]


@pytest.mark.asyncio
async def test_cancelled_response_leaves_no_unfinished_work(worker_config):
    retrying = asyncio.Event()

    async def backoff(_delay):
        retrying.set()
        await asyncio.Future()

    worker = TaskRolloutWorker(
        worker_config,
        WholeTaskProjection(worker_config, WorkerTokenizer()),
        ScriptedClient([]),
        ShellboxContext((ResettingFactory(failures=1),)),
        retry_wait=backoff,
        retry=RETRY_SETTINGS,
        shutdown_timeout=5,
    )
    spec = text_task(source="shell").model_copy(update={"environment_requirements": SHELL_ENVIRONMENT})
    request = TaskRequestBatch(rows=(task_input(lowered_task(spec, machine=True)),))
    pending = asyncio.create_task(worker.generate(request))
    try:
        await asyncio.wait_for(retrying.wait(), timeout=5)
        assert worker.activity.snapshot().families["shell"].count == 1
        pending.cancel()
        with pytest.raises(asyncio.CancelledError):
            await pending
        assert not worker.activity.snapshot().families
    finally:
        await worker.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("machines, tasks", [(1, 2), (2, 1)])
async def test_worker_reports_local_contention_during_sandbox_start_and_clears_on_cancel(worker_config, machines, tasks):
    starting = asyncio.Event()
    release = asyncio.Event()

    class BlockedFactory(ResettingFactory):
        async def create(self, spec):
            starting.set()
            await release.wait()
            return await super().create(spec)

    worker = TaskRolloutWorker(
        worker_config,
        WholeTaskProjection(worker_config, WorkerTokenizer()),
        ScriptedClient([]),
        ShellboxContext((BlockedFactory(0),)),
        concurrent_training_machine_tasks=machines,
        concurrent_tasks=tasks,
        retry=RETRY_SETTINGS,
        shutdown_timeout=5,
    )
    task = text_task().model_copy(update={"environment_requirements": SHELL_ENVIRONMENT})
    row = task_input(lowered_task(task, machine=True))
    pending = asyncio.create_task(worker.generate(TaskRequestBatch(rows=(row, row))))
    idle = ResponseActivity(machine_limit=machines)
    try:
        await asyncio.wait_for(starting.wait(), timeout=5)
        snapshot = worker.activity.snapshot()
        assert activity_fields([snapshot, None]) == {"workers": 2, "reporting": 1}
        uneven = activity_fields([snapshot, idle.snapshot()])
        assert uneven["machine_free"] == machines
        assert uneven["machine_in_use"] == machines
        assert uneven["machine_waiting"] == uneven["machine_max_waiting"] == (2 - machines)
        assert uneven["machine_queued_workers"] == (2 - machines)
        assert uneven["task_waiting"] == (2 - tasks)
        full = activity_fields([snapshot, snapshot])
        assert full["machine_free"] == 0
        assert full["machine_waiting"] == 2 * (2 - machines)
        assert full["machine_queued_workers"] == 2 * (2 - machines)
    finally:
        pending.cancel()
        # Shellbox owns the pending creation until the provider returns, even after cancellation.
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await pending
        await worker.shutdown()
    assert worker.activity.snapshot() == idle.snapshot()


@pytest.mark.asyncio
async def test_archive_separates_permit_waits_across_retries(worker_config, tmp_path):
    now = 0.0

    async def wait(delay):
        nonlocal now
        now += delay

    worker = TaskRolloutWorker(
        worker_config,
        WholeTaskProjection(worker_config, WorkerTokenizer()),
        ScriptedClient([sampled_reply("Done")]),
        ShellboxContext((ResettingFactory(failures=1),)),
        retry=RETRY_SETTINGS,
        retry_wait=wait,
        shutdown_timeout=5,
        archive=RolloutArchive(str(tmp_path), "waits", None),
    )
    worker.activity = ResponseActivity(lambda: now, machine_limit=1, task_limit=1)
    task = text_task().model_copy(update={"environment_requirements": SHELL_ENVIRONMENT})
    request = TaskRequestBatch(rows=(task_input(lowered_task(task, machine=True)),))
    try:
        async with asyncio.timeout(10), asyncio.TaskGroup() as group:
            async with worker.activity.tasks.hold():
                async with worker.activity.machines.hold():
                    pending = group.create_task(worker.generate(request))
                    while not worker.activity.snapshot().machine_waiting:
                        await asyncio.sleep(0)
                    now += 19
                while not worker.activity.snapshot().task_waiting:
                    await asyncio.sleep(0)
                now += 7
        (result,) = pending.result()
    finally:
        await worker.shutdown()

    root = run_records_root(str(tmp_path))
    final = read_rollout(root, attempt_id="waits", rollout_id=result.rollout_id)
    assert final is not None
    records = read_rollout_group(root, attempt_id="waits", group_id=final.attempt.group_id)
    delays = []
    for record in records:
        metrics = {metric.name: metric.value for metric in record.attempt.metrics}
        delays.append((metrics["timing/training_machine_slot_wait"], metrics["timing/task_slot_wait"]))
    assert delays == [(19, 7), (0, 0)]


@pytest.mark.asyncio
async def test_unbounded_and_skipped_permits_have_no_wait_metric():
    tracker = ResponseActivity(machine_limit=1)
    async with tracker.tasks.hold() as unbounded:
        assert unbounded is None
    async with tracker.machines.hold(required=False) as skipped:
        assert skipped is None
        assert tracker.snapshot().machine_free == 1


def test_pool_reports_oldest_response_and_withholds_totals_after_worker_loss():
    now = 0.0
    first, second = ResponseActivity(lambda: now), ResponseActivity(lambda: now)
    with first.response("shell"):
        now = 5.0
        with second.response("shell"), first.response("math"):
            now = 8.5
            report = activity_fields([first.snapshot(), second.snapshot()])
            assert "machine_free" not in report
            assert json.loads(report["families"]) == {"shell": [2, 8500], "math": [1, 3500]}
            assert activity_fields([first.snapshot(), None]) == {"workers": 2, "reporting": 1}
        assert json.loads(activity_fields([first.snapshot(), second.snapshot()])["families"]) == {"shell": [1, 8500]}
    assert json.loads(activity_fields([first.snapshot(), second.snapshot()])["families"]) == {}


def test_many_task_sources_fit_in_one_event_and_keep_total_count():
    workers = [ResponseActivity(), ResponseActivity()]
    with ExitStack() as stack:
        for index in range(100):
            stack.enter_context(workers[index % 2].response(f"{index:02}" + "x" * 90))
        stack.enter_context(workers[0].response("λ" * 2000))
        encoded = activity_fields([worker.snapshot() for worker in workers])["families"]
        assert len(encoded.encode()) <= 4096
        assert sum(count for count, _ in json.loads(encoded).values()) == 101


def test_pool_distinguishes_waiting_responses_from_workers_with_queues():
    reports = [
        activity.Snapshot(
            families={"train": activity.Activity(8 + waiting, 100)},
            machine_waiting=waiting,
            machine_in_use=8,
            machine_free=0,
            task_waiting=0,
        )
        for waiting in (3, 1, 0)
    ]
    report = activity_fields(reports)
    assert report["machine_waiting"] == 4
    assert report["machine_queued_workers"] == 2
    assert report["machine_max_waiting"] == 3


@pytest.mark.asyncio
async def test_slow_worker_does_not_block_new_coverage_or_replay_late_counts(monkeypatch):
    release = asyncio.Event()
    calls = 0
    events = asyncio.Queue()

    async def stalled():
        nonlocal calls
        calls += 1
        if calls == 1:
            await release.wait()
            return activity.Snapshot({"late": activity.Activity(1, 3000)}, 1, 1, 0, 0)
        return ResponseActivity().snapshot()

    async def idle():
        return ResponseActivity().snapshot()

    monkeypatch.setattr(activity, "DEADLINE", 0.05)
    monkeypatch.setattr(activity, "INTERVAL", 0.01)
    monkeypatch.setattr(activity, "record_event", lambda name, fields, **kwargs: events.put_nowait(fields))
    monitor = asyncio.create_task(activity.monitor_responses([stalled, idle]))
    try:
        async with asyncio.timeout(5):
            for _ in range(2):
                assert await events.get() == {"workers": 2, "reporting": 1}
            assert calls == 1
            release.set()
            assert await events.get() == {"workers": 2, "reporting": 2, "families": "{}", "task_waiting": 0}
    finally:
        monitor.cancel()
        with pytest.raises(asyncio.CancelledError):
            await monitor
