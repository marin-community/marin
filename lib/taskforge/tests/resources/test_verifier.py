# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import asyncio
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Literal, override

import pytest
from rolloutengine.models import GradedRollout, ModelRequest, ModelTurn, Rollout, TraceMode
from rolloutengine.test_support import arithmetic_task, machine_runtime, rollout_limits
from shellbox.machine import (
    Backend,
    Command,
    ExecutionRequirements,
    Machine,
    MachineFactory,
    MachineSpec,
    MachineTerminated,
    Result,
)
from taskcompendium.grading_result import GradeResult, Outcome
from taskcompendium.models import ResourceGroups, ScriptGrader, StdoutReward
from taskcompendium.runtime.resources import inline_resource

from taskforge.effects.cache import MemoryCache
from taskforge.effects.context import Context
from taskforge.effects.issues import Restart
from taskforge.harness.tools.adversary import AdversaryClaim
from taskforge.lowering import (
    GRADING_MACHINE,
    LoweringSettings,
    lower,
    requirements,
    rollout_engine,
    shellsim_factory,
)
from taskforge.models import Candidate, Defect, DefectClaim, Observation, ObservedStatus
from taskforge.resources.grading import GradeCandidate, GradingResource, grade
from taskforge.resources.rollouts import GenerateRollout, RolloutResource
from taskforge.resources.verifier import RoundVerifier
from taskforge.stages.adversary import claim_result
from taskforge.test_support import FakeEngine, fixed_model

SCRIPT = b"""
from pathlib import Path
paths = [Path(root) / 'left-behind' for root in ['/app', '/workspace', '/tests', '/tmp']]
clean = all(not p.exists() for p in paths)
for p in paths:
    p.write_text('must not survive')
print(int(clean and Path('/app/answer.txt').read_text() == '12'))
"""


class _CountedMachine(Machine):
    def __init__(self, machine: Machine, die: bool) -> None:
        self.machine = machine
        self.die = die
        self.closed = False

    @override
    async def run(self, command: Command) -> Result:
        if self.die and command.argv == ("python3", "/tests/grade.py"):
            self.die = False
            raise MachineTerminated("killed during grader")
        return await self.machine.run(command)

    @override
    async def upload(self, source: Path, target: str) -> None:
        await self.machine.upload(source, target)

    @override
    async def download(self, source: str, target: Path) -> None:
        await self.machine.download(source, target)

    async def reset(self) -> None:
        await self.machine.run(
            Command(("sh", "-c", "rm -rf /app /workspace /tests /tmp; mkdir -p /app /workspace /tests /tmp"))
        )

    @override
    async def close(self) -> None:
        self.closed = True
        await self.machine.close()


class _CountedFactory(MachineFactory):
    backend = Backend.SHELLSIM

    def __init__(self, *, die: bool = False) -> None:
        self.factory = shellsim_factory()
        self.machines: list[_CountedMachine] = []
        self.die = die

    @override
    def check_environment(self, requirements: ExecutionRequirements, spec: MachineSpec) -> None:
        self.factory.check_environment(requirements, spec)

    @override
    async def create(self, spec: MachineSpec) -> Machine:
        machine = _CountedMachine(await self.factory.create(spec), self.die and not self.machines)
        self.machines.append(machine)
        return machine


def _setup(factory: _CountedFactory) -> tuple[RoundVerifier, GradingResource]:
    engine = rollout_engine({"shellsim": factory}, command_timeout=1)
    holder = RoundVerifier(engine, 5)
    return holder, GradingResource(holder.grades, "test", engine)


def _event(script: bytes = SCRIPT, *, grader_timeout: float = 5) -> GradeCandidate:
    grader = ScriptGrader(
        argv=("python3", "/tests/grade.py"),
        reward=StdoutReward(),
        environment=requirements(image=None),
        answer_path="/app/answer.txt",
        timeout=grader_timeout,
    )
    task = arithmetic_task(grader=grader, resources=ResourceGroups(verifier=(inline_resource("grade.py", script),)))
    spec = lower(
        task, LoweringSettings(GRADING_MACHINE, GRADING_MACHINE, rollout_limits()), {"shellsim": shellsim_factory()}
    )
    return GradeCandidate(spec.model_copy(update={"trace": TraceMode.MESSAGES}), Candidate("12"))


@pytest.fixture(scope="module", autouse=True)
def _warm_shellsim() -> None:
    async def warm() -> None:
        holder, resource = _setup(_CountedFactory())
        try:
            assert (await resource.grade(_event(grader_timeout=120))).reward == 1
        finally:
            await holder.close()

    asyncio.run(warm())


async def test_shared_verifier_reuses_resets_and_replaces_on_death_or_spec_change(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    factory = _CountedFactory(die=True)
    pool, resource = _setup(factory)
    try:
        with pytest.raises(Restart):
            await resource.grade(_event())
        assert factory.machines[0].closed
        assert (await resource.grade(_event())).reward == 1
        assert (await resource.grade(_event(SCRIPT.replace(b"== '12'", b"== '9'")))).reward == 0
        solver = RolloutResource(pool.rollouts, fixed_model, "test")
        res = await solver.generate(GenerateRollout(_event().spec, 0, 0))
        assert (
            res.grade is not None
            and res.grade.reward == 1
            and res.grade.diagnostics["verifier_lease"] == 4
            and len(factory.machines) == 2
        )

        candidate = _event()
        assert candidate.spec.verifier_machine is not None
        changed = candidate.spec.model_copy(
            update={"verifier_machine": candidate.spec.verifier_machine.model_copy(update={"memory_mb": 4096})}
        )
        assert (await resource.grade(replace(candidate, spec=changed))).reward == 1
        assert factory.machines[1].closed and len(factory.machines) == 3

        async def lost() -> None:
            raise MachineTerminated("lost before reset")

        monkeypatch.setattr(factory.machines[2], "reset", lost)
        assert (await resource.grade(replace(candidate, spec=changed))).reward == 1
        assert factory.machines[2].closed and len(factory.machines) == 4
    finally:
        await pool.close()
    assert all(m.closed for m in factory.machines)


async def test_fresh_confirmation_overrides_shared_and_replays() -> None:
    factory = _CountedFactory()
    pool, resource = _setup(factory)
    cache = MemoryCache()
    candidate = _event()
    claim = AdversaryClaim(
        "passes",
        candidate.candidate,
        DefectClaim(Defect.FALSE_ACCEPT, Observation(ObservedStatus.GRADED, 1.0), 0.0),
    )
    try:
        ctx = Context(cache=cache)
        ctx.handle(GradeCandidate, lambda ev, res: grade(ev, res, notify=ctx.notify), resource)
        first = await claim_result(ctx, candidate.spec, claim)
        await ctx.drain()
        assert first.met and first.grade is not None and first.grade.diagnostics["verifier_fresh"] is True
        assert len(factory.machines) == 2 and factory.machines[1].closed
        await pool.close()
        replay = Context(cache=cache)
        replay.handle(GradeCandidate, lambda ev, res: grade(ev, res, notify=replay.notify), resource)
        assert await claim_result(replay, candidate.spec, claim) == first
        await replay.drain()
    finally:
        await pool.close()

    shared = FakeEngine((GradedRollout(Rollout("shared", (), "stop"), GradeResult(Outcome.GRADED, 1)),))
    fresh = FakeEngine((GradedRollout(Rollout("fresh", (), "stop"), GradeResult(Outcome.GRADED, 0)),))
    res2 = GradingResource(shared, "test", fresh)
    ctx2 = Context(cache=MemoryCache())
    ctx2.handle(GradeCandidate, partial(grade, notify=ctx2.notify), res2)
    finding = await claim_result(ctx2, candidate.spec, claim)
    await ctx2.drain()
    assert not finding.met and finding.grade is not None and finding.grade.reward == 0


async def test_queued_grades_wait_outside_deadline_and_solvers_overlap(monkeypatch: pytest.MonkeyPatch) -> None:
    class _QueueLock(asyncio.Lock):
        def __init__(self, callers: int) -> None:
            super().__init__()
            self.callers = callers
            self.queued = asyncio.Event()

        @override
        async def acquire(self) -> Literal[True]:
            self.callers -= 1
            if self.callers == 0:
                self.queued.set()
            return await super().acquire()

    factory = _CountedFactory()
    pool, resource = _setup(factory)
    candidate = _event()
    limits = candidate.spec.limits.model_copy(update={"verifier_timeout": 30})
    candidate = replace(candidate, spec=candidate.spec.model_copy(update={"limits": limits}))
    lock = pool.lock = _QueueLock(callers=4)
    await lock.acquire()
    try:
        grades = [asyncio.create_task(resource.grade(candidate)) for _ in range(3)]
        await lock.queued.wait()
        loop = asyncio.get_running_loop()
        orig = loop.time
        monkeypatch.setattr(loop, "time", lambda: orig() + 60)
        lock.release()
        results = await asyncio.gather(*grades)
        assert [r.reward for r in results] == [1, 1, 1] and len(factory.machines) == 1
    finally:
        await pool.close()

    factory2 = _CountedFactory()
    pool2, _ = _setup(factory2)
    task = candidate.spec.task.model_copy(update={"environment_requirements": requirements(image=None)})
    spec = candidate.spec.model_copy(update={"task": task, "task_machine": machine_runtime(backend="shellsim")})
    started = 0
    ready = asyncio.Event()

    async def model(request: ModelRequest) -> ModelTurn:
        nonlocal started
        started += 1
        if started == 3:
            ready.set()
        await asyncio.wait_for(ready.wait(), 5)
        return await fixed_model(request)

    try:
        async with asyncio.TaskGroup() as group:
            trials = [group.create_task(pool2.rollouts.run_task(spec, model)) for _ in range(3)]
        assert all(t.result().grade.reward == 1 for t in trials) and len(factory2.machines) == 4
    finally:
        await pool2.close()
    assert all(m.closed for m in factory2.machines)
