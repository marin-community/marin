# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import asyncio
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import override

import pytest
from lib.taskforge.tests.resources.rollout_fakes import FakeEngine
from rolloutengine.models import (
    GradedRollout,
    GradedRolloutInterrupted,
    ModelRequest,
    ModelTurn,
    Rollout,
    RolloutOperation,
    TraceMode,
)
from rolloutengine.test_support import arithmetic_task, machine_runtime, rollout_limits
from shellbox.backends.shellsim.machine import ShellSimMachineFactory
from shellbox.context import ShellboxContext
from shellbox.machine import (
    Backend,
    Command,
    ExitReason,
    Machine,
    MachineSpec,
    MachineTerminated,
    Result,
)
from shellbox.requirements import machine_spec
from shellbox.task import MachineFactory
from taskcompendium.grading_result import GradeResult, GradingFailure, Outcome
from taskcompendium.models import GraderMachine, ResourceGroups, ScriptGrader, StdoutReward
from taskcompendium.runtime.resources import inline_resource

from taskforge.effects.context import Context
from taskforge.effects.issues import Restart
from taskforge.effects.log import EventLog
from taskforge.harness.tools.adversary import AdversaryClaim
from taskforge.lowering import (
    LoweringSettings,
    lower,
    requirements,
    rollout_engine,
)
from taskforge.model.controls import Candidate, RewardBand
from taskforge.resources.grading import GradeCandidate, GradingResource, grade
from taskforge.resources.machine_pool import MachinePool
from taskforge.resources.rollouts import RolloutResource, SolverRollout
from taskforge.resources.verifier import RoundVerifier
from taskforge.stages.validate import claim_result

SCRIPT = b"""
from pathlib import Path
paths = [Path(root) / 'left-behind' for root in ['/app', '/workspace', '/tests', '/tmp']]
clean = all(not path.exists() for path in paths)
for path in paths:
    path.write_text('must not survive')
print(int(clean and Path('/app/answer.txt').read_text() == '12'))
"""


class CountedMachine(Machine):
    def __init__(
        self, machine: Machine, die: bool, failure: RuntimeError | None = None, grader_delay: float = 0
    ) -> None:
        self.machine, self.die, self.closed = machine, die, False
        self.failure, self.grader_delay = failure, grader_delay

    @override
    async def run(self, command: Command) -> Result:
        if command.argv == ("python3", "/tests/grade.py"):
            # A slow grader: the engine's verifier deadline runs on the event loop clock.
            await asyncio.sleep(self.grader_delay)
        if self.die and command.argv == ("python3", "/tests/grade.py"):
            self.die = False
            raise self.failure or MachineTerminated("killed during grader") from RuntimeError(
                "Iris exec failed: 'NoneType' object has no attribute 'decode'"
            )
        return await self.machine.run(command)

    @override
    async def upload(self, source: Path, target: str) -> None:
        await self.machine.upload(source, target)

    @override
    async def download(self, source: str, target: Path) -> None:
        await self.machine.download(source, target)

    @override
    async def reset(self) -> bool:
        await self.machine.run(
            Command(
                (
                    "sh",
                    "-c",
                    "rm -rf /app /workspace /tests /tmp /custom /rootfile; mkdir -p /app /workspace /tests /tmp",
                )
            )
        )
        return True

    @override
    async def close(self) -> None:
        self.closed = True
        await self.machine.close()


class CountedFactory(MachineFactory):
    backend = Backend.SHELLSIM

    def __init__(self, *, die: bool = False, failure: RuntimeError | None = None, grader_delay: float = 0) -> None:
        self.factory = ShellSimMachineFactory()
        self.machines: list[CountedMachine] = []
        self.die = die
        self.failure, self.grader_delay = failure, grader_delay

    @override
    def matches(self, spec: MachineSpec) -> bool:
        return self.factory.matches(spec)

    @override
    async def create(self, spec: MachineSpec) -> Machine:
        machine = CountedMachine(
            await self.factory.create(spec), self.die and not self.machines, self.failure, self.grader_delay
        )
        self.machines.append(machine)
        return machine


def setup(factory: CountedFactory) -> tuple[RoundVerifier, GradingResource]:
    engine = rollout_engine(ShellboxContext((factory,)), command_timeout=1)
    holder = RoundVerifier(engine, 5)
    return holder, GradingResource(holder.grades, "test", engine)


@pytest.fixture(scope="module", autouse=True)
def warm_shellsim() -> None:
    """Pay ShellSim's one-time CPython start in each test process before the timed tests run.

    The first python3 in a fresh process is a native start of about 10 s on a cold Linux host that cannot be
    interrupted. Under the 5 s grader timeout below it would close and replace the machines these tests count.
    """

    async def warm() -> None:
        holder, resource = setup(CountedFactory())
        try:
            assert (await resource.grade(event(grader_timeout=120))).reward == 1
        finally:
            await holder.close()

    asyncio.run(warm())


def event(script: bytes = SCRIPT, *, grader_timeout: float = 5) -> GradeCandidate:
    grader = ScriptGrader(
        argv=("python3", "/tests/grade.py"),
        reward=StdoutReward(),
        placement=GraderMachine(environment=requirements(image=None)),
        answer_path="/app/answer.txt",
        timeout=grader_timeout,
    )
    task = arithmetic_task(grader=grader, resources=ResourceGroups(verifier=(inline_resource("grade.py", script),)))
    spec = lower(
        task,
        LoweringSettings(machine_runtime(), rollout_limits()),
        ShellboxContext((ShellSimMachineFactory(),)),
    )
    return GradeCandidate(spec.model_copy(update={"trace": TraceMode.MESSAGES}), Candidate("12"))


async def twelve(request: ModelRequest) -> ModelTurn:
    return ModelTurn({"role": "assistant", "content": "12"}, (), (), None, "stop")


async def test_grades_and_solver_share_clean_machine_and_rehydrate_resources() -> None:
    factory = CountedFactory()
    pool, resource = setup(factory)
    try:
        for expected, candidate in [(1, event()), (1, event()), (0, event(SCRIPT.replace(b"== '12'", b"== '9'")))]:
            result = await resource.grade(candidate)
            assert result.reward == expected, result
        solver = RolloutResource(pool.rollouts, twelve, "test")
        result = await solver.run(SolverRollout(event().spec, 0, 0))
        assert result.grade.reward == 1
        assert len(factory.machines) == 1 and not factory.machines[0].closed
    finally:
        await pool.close()
    assert factory.machines[0].closed


@pytest.mark.parametrize(
    "failure",
    [
        None,
        RuntimeError(
            "Iris exec failed: invalid literal for int() with base 10: 'Internal error occurred: "
            "error executing command in container: stopped'"
        ),
    ],
)
async def test_dead_verifier_restarts_with_one_replacement(failure: RuntimeError | None) -> None:
    factory = CountedFactory(die=True, failure=failure)
    pool, resource = setup(factory)
    try:
        with pytest.raises(Restart):
            await resource.grade(event())
        assert factory.machines[0].closed
        assert (await resource.grade(event())).reward == 1
        assert (await resource.grade(event())).reward == 1
        assert len(factory.machines) == 2
    finally:
        await pool.close()


async def test_fresh_confirmation_and_replay_require_no_shared_machine_state() -> None:
    factory = CountedFactory()
    pool, resource = setup(factory)
    log = EventLog()
    candidate = event()
    claim = AdversaryClaim("passes", candidate.candidate, RewardBand(Outcome.GRADED, 1, 1))
    try:
        ctx = Context(log=log)
        ctx.resource(resource, resource.fingerprint)
        ctx.handle(GradeCandidate, lambda ev, res: grade(ev, res, notify=ctx.emit), uses=(resource,))
        first = await claim_result(ctx, candidate.spec, claim)
        await ctx.drain()
        assert first.met and first.grade is not None
        assert first.grade.diagnostics["verifier_fresh"] is True
        assert len(factory.machines) == 2 and factory.machines[1].closed
        await pool.close()
        replay = Context(log=EventLog(replay_from=log.records))
        replay.resource(resource, resource.fingerprint)
        replay.handle(GradeCandidate, lambda ev, res: grade(ev, res, notify=replay.emit), uses=(resource,))
        assert await claim_result(replay, candidate.spec, claim) == first
        await replay.drain()
        assert len(factory.machines) == 2
    finally:
        await pool.close()


async def test_spec_change_and_round_end_replace_machine() -> None:
    factory = CountedFactory()
    pool, resource = setup(factory)
    candidate = event()
    try:
        assert (await resource.grade(candidate)).reward == 1
        selection = candidate.spec.verifier_machine
        assert selection is not None
        changed = candidate.spec.model_copy(
            update={"verifier_machine": selection.model_copy(update={"memory_mb": 4096})}
        )
        assert (await resource.grade(replace(candidate, spec=changed))).reward == 1
        assert factory.machines[0].closed and len(factory.machines) == 2
        await pool.close()
        assert (await resource.grade(candidate)).reward == 1
        assert factory.machines[1].closed and len(factory.machines) == 3
    finally:
        await pool.close()


async def test_parallel_grades_are_serialized_on_one_machine() -> None:
    factory = CountedFactory()
    pool, resource = setup(factory)
    try:
        results = await asyncio.gather(*(resource.grade(event()) for _ in range(4)))
        assert all(result.reward == 1 for result in results)
        assert len(factory.machines) == 1
    finally:
        await pool.close()


async def test_queued_grades_wait_outside_the_verifier_deadline() -> None:
    factory = CountedFactory(grader_delay=1.0)
    pool, resource = setup(factory)
    candidate = event()
    limits = candidate.spec.limits.model_copy(update={"verifier_timeout": 2.5})
    candidate = replace(candidate, spec=candidate.spec.model_copy(update={"limits": limits}))
    try:
        results = await asyncio.gather(*(resource.grade(candidate) for _ in range(4)))
        assert [result.reward for result in results] == [1, 1, 1, 1]
    finally:
        await pool.close()


async def test_slow_verifier_cleanup_preserves_the_verifier_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    attempt_timeout, verifier_timeout = 601.0, 602.0
    deadlines: dict[float, asyncio.Timeout] = {}
    timeout = asyncio.timeout
    run = CountedMachine.run
    close = CountedMachine.close

    def track_timeout(delay: float | None) -> asyncio.Timeout:
        deadline = timeout(delay)
        if delay in (attempt_timeout, verifier_timeout):
            assert delay is not None
            deadlines[delay] = deadline
        return deadline

    def expire(deadline: float) -> None:
        deadlines[deadline].reschedule(asyncio.get_running_loop().time())

    async def interrupted_grade(machine: CountedMachine, command: Command) -> Result:
        if command.argv == ("python3", "/tests/grade.py"):
            expire(verifier_timeout)
            await asyncio.Event().wait()
        return await run(machine, command)

    async def close_during_attempt_deadline(machine: CountedMachine) -> None:
        try:
            expire(attempt_timeout)
        except RuntimeError:
            # Asyncio rejects rescheduling once the engine has left the attempt scope.
            pass
        scheduled = asyncio.Event()
        asyncio.get_running_loop().call_soon(scheduled.set)
        await scheduled.wait()
        await close(machine)

    monkeypatch.setattr(asyncio, "timeout", track_timeout)
    monkeypatch.setattr(CountedMachine, "run", interrupted_grade)
    monkeypatch.setattr(CountedMachine, "close", close_during_attempt_deadline)
    factory = CountedFactory()
    pool, _ = setup(factory)
    spec = event().spec
    limits = spec.limits.model_copy(update={"attempt_timeout": attempt_timeout, "verifier_timeout": verifier_timeout})
    spec = spec.model_copy(update={"limits": limits})
    try:
        with pytest.raises(GradedRolloutInterrupted) as interrupted:
            await pool.rollouts.run_task(spec, twelve)
        assert interrupted.value.operation is RolloutOperation.GRADE
        assert interrupted.value.grade.failure is GradingFailure.VERIFIER_DEADLINE
        assert factory.machines[0].closed
    finally:
        await pool.close()


async def test_worker_shutdown_drains_a_close_after_round_cleanup_times_out(monkeypatch: pytest.MonkeyPatch) -> None:
    close = CountedMachine.close
    finish = asyncio.Event()

    async def slow_close(machine: CountedMachine) -> None:
        await finish.wait()
        await close(machine)

    monkeypatch.setattr(CountedMachine, "close", slow_close)
    factory = CountedFactory()
    pool, resource = setup(factory)
    pool.cleanup_timeout = 0.01
    assert (await resource.grade(event())).reward == 1
    await pool.close()
    asyncio.get_running_loop().call_later(0.05, finish.set)
    async with asyncio.timeout(3):
        await pool.shutdown()
    assert factory.machines[0].closed


async def test_fresh_adversary_result_overrides_shared_confirmation() -> None:
    shared = FakeEngine((GradedRollout(Rollout("shared", (), "stop"), GradeResult(Outcome.GRADED, 1)),))
    fresh = FakeEngine((GradedRollout(Rollout("fresh", (), "stop"), GradeResult(Outcome.GRADED, 0)),))
    resource = GradingResource(shared, "test", fresh)
    ctx = Context(log=EventLog())
    ctx.resource(resource, resource.fingerprint)
    ctx.handle(GradeCandidate, partial(grade, notify=ctx.emit), uses=(resource,))
    candidate = event()
    finding = await claim_result(
        ctx, candidate.spec, AdversaryClaim("passes", candidate.candidate, RewardBand(Outcome.GRADED, 1, 1))
    )
    await ctx.drain()
    assert not finding.met and finding.grade is not None and finding.grade.reward == 0
    assert len(shared.rollout_ids) == len(fresh.rollout_ids) == 1


async def test_candidate_files_and_staged_roots_are_replaced_between_grades() -> None:
    script = b"""
from pathlib import Path
answer = Path('/app/answer.txt').read_text()
expected = answer == 'first'
clean = not Path('/custom/leftover').exists()
Path('/custom').mkdir(exist_ok=True)
Path('/custom/leftover').write_text('must not survive')
valid = Path('/workspace/custom/output').read_text() == answer
rootfile = Path('/workspace/rootfile')
print(int(clean and valid and rootfile.exists() == expected and (not expected or rootfile.stat().st_size == 210000)))
"""
    candidate = event(script)
    task = candidate.spec.task.model_copy(
        update={
            "environment_requirements": requirements(image=None),
            "output_paths": ("/workspace/custom/output", "/workspace/rootfile"),
        }
    )
    spec = candidate.spec.model_copy(update={"task": task, "task_machine": machine_runtime()})
    factory = CountedFactory()
    pool, resource = setup(factory)
    try:
        first = Candidate(
            "first", (inline_resource("custom/output", b"first"), inline_resource("rootfile", b"present" * 30000))
        )
        second = Candidate("second", (inline_resource("custom/output", b"second"),))
        assert (await resource.grade(GradeCandidate(spec, first))).reward == 1
        assert (await resource.grade(GradeCandidate(spec, second))).reward == 1
        assert len(factory.machines) == 3  # two independent task machines, one shared verifier
        assert sum(not machine.closed for machine in factory.machines) == 1
    finally:
        await pool.close()


async def test_backend_without_reset_is_recreated(monkeypatch: pytest.MonkeyPatch) -> None:
    factory = ShellSimMachineFactory()
    created: list[Machine] = []
    create = factory.create

    async def record(spec: MachineSpec) -> Machine:
        machine = await create(spec)
        created.append(machine)
        return machine

    monkeypatch.setattr(factory, "create", record)
    engine = rollout_engine(ShellboxContext((factory,)), command_timeout=1)
    holder = RoundVerifier(engine, 5)
    resource = GradingResource(holder.grades, "test")
    try:
        assert (await resource.grade(event())).reward == 1
        assert (await resource.grade(event())).reward == 1
        assert len(created) == 2
        with pytest.raises(RuntimeError):
            await created[0].run(Command(("true",)))
    finally:
        await holder.close()


async def test_dead_machine_during_reset_is_recreated(monkeypatch: pytest.MonkeyPatch) -> None:
    factory = CountedFactory()
    holder, resource = setup(factory)
    try:
        assert (await resource.grade(event())).reward == 1

        async def lost() -> None:
            raise MachineTerminated("lost before reset")

        monkeypatch.setattr(factory.machines[0], "reset", lost)
        assert (await resource.grade(event())).reward == 1
        assert len(factory.machines) == 2 and factory.machines[0].closed
    finally:
        await holder.close()


async def test_machine_pool_reuses_a_clean_workspace() -> None:
    factory = CountedFactory()
    request = machine_spec(requirements(image=None), machine_runtime())
    pool = MachinePool(factory, 1)
    try:
        first = await pool.create(request)
        assert (await first.run(Command(("touch", "/workspace/leftover")))).exit_code == 0
        await first.close()
        second = await pool.create(request)
        assert len(factory.machines) == 1
        assert (await second.run(Command(("test", "!", "-e", "/workspace/leftover")))).exit_code == 0
        await second.close()
    finally:
        await pool.close()
    assert all(machine.closed for machine in factory.machines)


async def test_daytona_pool_leases_once_and_retires_without_reset() -> None:
    class DaytonaFactory(CountedFactory):
        backend = Backend.DAYTONA

    factory = DaytonaFactory()
    context = ShellboxContext((MachinePool(factory, 1),))
    request = machine_spec(requirements(image=None), machine_runtime())
    async with context.allocate_machine(request) as first:
        assert len(factory.machines) == 1
        assert (await first.run(Command(("touch", "/workspace/leftover")))).exit_code == 0
    assert factory.machines[0].closed
    async with context.allocate_machine(request) as second:
        assert len(factory.machines) == 2
        assert (await second.run(Command(("test", "!", "-e", "/workspace/leftover")))).exit_code == 0
    assert factory.machines[1].closed


async def test_machine_pool_leases_a_fresh_guest_when_its_fingerprint_command_cannot_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_run = CountedMachine.run

    async def without_python(self: CountedMachine, command: Command) -> Result:
        if command.argv[:2] == ("python3", "-c"):
            return Result(127, b"", b"python3: not found", False, False, ExitReason.EXITED)
        return await original_run(self, command)

    monkeypatch.setattr(CountedMachine, "run", without_python)
    factory = CountedFactory()
    request = machine_spec(requirements(image=None), machine_runtime())
    pool = MachinePool(factory, 1)
    try:
        first = await pool.create(request)
        assert len(factory.machines) == 1
        assert (await first.run(Command(("touch", "/workspace/leftover")))).exit_code == 0
        await first.close()

        second = await pool.create(request)
        assert len(factory.machines) == 2
        assert factory.machines[0].closed
        assert (await second.run(Command(("test", "!", "-e", "/workspace/leftover")))).exit_code == 0
        await second.close()
    finally:
        await pool.close()


async def test_solver_machines_run_concurrently_before_shared_grading() -> None:
    factory = CountedFactory()
    pool, _ = setup(factory)
    candidate = event()
    task = candidate.spec.task.model_copy(update={"environment_requirements": requirements(image=None)})
    spec = lower(task, LoweringSettings(machine_runtime(), rollout_limits()), pool.engine.machines).model_copy(
        update={"trace": TraceMode.MESSAGES}
    )
    started = 0
    ready = asyncio.Event()

    async def model(request: ModelRequest) -> ModelTurn:
        nonlocal started
        started += 1
        if started == 3:
            ready.set()
        await asyncio.wait_for(ready.wait(), 5)
        return await twelve(request)

    try:
        async with asyncio.TaskGroup() as group:
            trials = [group.create_task(pool.rollouts.run_task(spec, model)) for _ in range(3)]
        assert all(trial.result().grade.reward == 1 for trial in trials)
        assert len(factory.machines) == 4
        assert sum(not machine.closed for machine in factory.machines) == 1
    finally:
        await pool.close()
    assert all(machine.closed for machine in factory.machines)


async def test_shared_verifier_cleanup_warns_and_releases_ownership(monkeypatch: pytest.MonkeyPatch) -> None:
    factory = CountedFactory()
    holder, resource = setup(factory)
    notes = []
    holder.notify = notes.append
    assert (await resource.grade(event())).reward == 1
    (machine,) = factory.machines
    close = machine.close

    async def failed_close() -> None:
        await close()
        raise RuntimeError("controller unavailable during close")

    monkeypatch.setattr(machine, "close", failed_close)
    await holder.close()
    assert len(notes) == 1
    try:
        assert (await resource.grade(event())).reward == 1
        assert len(factory.machines) == 2
    finally:
        await holder.close()
