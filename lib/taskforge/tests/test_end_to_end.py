# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import asyncio
import json
from argparse import Namespace
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path, PurePosixPath
from types import SimpleNamespace
from typing import override

import pytest
from rolloutengine.engine import RolloutEngine
from rolloutengine.models import GradedRollout, Model, Rollout, TaskRolloutSpec
from rolloutengine.test_support import arithmetic_task
from taskcompendium.grading_result import GradeResult, Outcome
from taskcompendium.models import EnvironmentRequirements

from taskforge import driver
from taskforge.config import TaskforgeConfig
from taskforge.coordinator import STAGE_REPLAY_ATTEMPTS, run_workpiece
from taskforge.effects.cache import MemoryCache, MemoryTraceSink, ObjectEffectCache
from taskforge.effects.issues import Restart, Transient
from taskforge.harness.protocol import Stopped, StopReason
from taskforge.models import (
    CONTROL,
    WORKPIECE,
    Abandon,
    Accept,
    BandRules,
    Budget,
    Completion,
    Conversation,
    Decided,
    FinishReason,
    Modify,
    Retry,
    Stage,
    Terminal,
    ToolCall,
    Workpiece,
)
from taskforge.policy import DEFAULT_POLICY
from taskforge.proposal import TaskProposal
from taskforge.resources.env import CommandResult, EnvFactory
from taskforge.resources.grading import GradingResource
from taskforge.resources.inference import InferenceRequest
from taskforge.resources.rollouts import Engine, RolloutResource
from taskforge.resources.runtime import Clock, Resources
from taskforge.resources.verifier import RoundVerifier
from taskforge.state import read_state
from taskforge.test_support import (
    DriverHarness,
    FakeCommand,
    FakeEngine,
    FakeEnv,
    FakeEnvFactory,
    FakeInference,
    FakeWeb,
    fixed_model,
    sample_controls,
)
from taskforge.wiring import build_config, install


def _call(name: str, arguments: Mapping[str, object], identity: str) -> Completion:
    return Completion("", (ToolCall(identity, name, json.dumps(arguments)),), FinishReason.TOOL_CALLS)


def _author_script() -> tuple[Completion, ...]:
    return (
        _call("shell", {"command": "inspect", "timeout": 5}, "inspect"),
        _call("shell", {"command": "write-draft", "timeout": 5}, "write"),
        _call("grade", {"reply": "12", "files": []}, "grade"),
        _call("submit", {"notes": "done"}, "submit"),
    )


def _draft_commands() -> dict[str, FakeCommand]:
    writes = {
        PurePosixPath("/workspace/task.json"): arithmetic_task().model_dump_json().encode(),
        PurePosixPath("/workspace/controls.json"): (
            json.dumps([CONTROL.dump_python(c, mode="json") for c in sample_controls()]).encode()
        ),
    }
    ok = CommandResult(0, "", "", 0, False)
    return {"inspect": FakeCommand(ok, {}), "write-draft": FakeCommand(ok, writes)}


def _envs(*, fail_on_second_cmd: bool = False) -> FakeEnvFactory:
    return FakeEnvFactory(
        _draft_commands(),
        on_run=(lambda _cmd, n: Restart("fake machine died") if fail_on_second_cmd and n == 2 else None),
    )


def _resources(envs: EnvFactory, responses: Sequence[Completion]) -> Resources:
    return Resources(
        envs,
        FakeInference(responses),
        RolloutResource(FakeEngine(barrier=2), fixed_model, "solver"),
        GradingResource(FakeEngine(), "grader"),
        Clock(lambda: 1.0),
        {},
        FakeWeb(),
    )


def _config() -> TaskforgeConfig:
    return build_config(
        DEFAULT_POLICY.overlaid(
            {"solver.k": 2, "solver.confirmation_k": 0, "adversary.roster": [], "budget.max_modify_rounds": 1}
        ),
        {},
    )


async def test_single_arm_accepts_and_crash_resumes_without_repeating_inference(
    proposal: TaskProposal, tmp_path: Path
) -> None:
    trace = MemoryTraceSink()
    wp = await run_workpiece(
        proposal, _config(), _resources(_envs(), _author_script()), cache=MemoryCache(), trace=trace, install=install
    )
    assert wp.terminal == Terminal.ACCEPTED
    assert [row.name for row in trace.rows if row.kind == "scope.exit" and row.name in Stage] == [
        Stage.AUTHOR,
        Stage.VALIDATE,
    ]

    cache = ObjectEffectCache(str(tmp_path / "root"))
    broken = _resources(_envs(fail_on_second_cmd=True), _author_script())
    assert (await run_workpiece(proposal, _config(), broken, cache=cache, install=install)).terminal == Terminal.HELD
    assert isinstance(broken.inference, FakeInference) and len(broken.inference.requests) == 2

    resumed = _resources(_envs(), _author_script()[2:])
    wp2 = await run_workpiece(proposal, _config(), resumed, cache=cache, install=install)
    assert (
        wp2.terminal == Terminal.ACCEPTED
        and isinstance(resumed.inference, FakeInference)
        and len(resumed.inference.requests) == 2
    )
    assert isinstance(resumed.envs, FakeEnvFactory) and resumed.envs.created[0].executed == ["inspect", "write-draft"]


async def test_modify_budget_and_validation_retries(proposal: TaskProposal) -> None:
    class _RoundPool(RoundVerifier):
        def __init__(self) -> None:
            super().__init__(RolloutEngine({}, {}), 5)
            self.closes = 0

        @override
        async def close(self) -> None:
            self.closes += 1
            await super().close()

    def needs_revision(workpiece: Workpiece, band: BandRules, budget: Budget) -> Decided:
        del band, budget
        return Decided(Modify((f"Revise {workpiece.evidence[-1].task_digest}",)))

    pool = _RoundPool()
    wp = await run_workpiece(
        proposal,
        replace(_config(), review=needs_revision),
        replace(_resources(_envs(), (*_author_script(), *_author_script())), verifiers=pool),
        cache=MemoryCache(),
        install=install,
    )
    assert pool.closes == 2 and wp.terminal == Terminal.ABANDONED and wp.round == 1
    assert isinstance(wp.decisions[-1], Abandon) and "budget.max_modify_rounds exhausted" in wp.decisions[-1].reasons[0]

    settings = _config()
    bundle = _resources(_envs(), _author_script())
    bundle = replace(
        bundle, rollouts=replace(bundle.rollouts, engine=FakeEngine(grade=GradeResult(Outcome.UNAVAILABLE, None)))
    )
    held = await run_workpiece(proposal, settings, bundle, cache=MemoryCache(), install=install)
    assert held.terminal == Terminal.HELD and len(held.decisions) == settings.budget.max_validation_retries + 1

    @dataclass(slots=True)
    class _OnceUnavailable(Engine):
        calls: int = 0

        @override
        async def run_task(self, spec: TaskRolloutSpec, model: Model, *, run_id: str | None = None) -> GradedRollout:
            self.calls += 1
            if self.calls == 1:
                return GradedRollout(Rollout(run_id or "grade", (), "stop"), GradeResult(Outcome.UNAVAILABLE, None))
            return await FakeEngine().run_task(spec, model, run_id=run_id)

    without_grade = tuple(c for c in _author_script() if c.tool_calls[0].name != "grade")
    bundle2 = replace(_resources(_envs(), without_grade), grading=GradingResource(_OnceUnavailable(), "grader"))
    wp2 = await run_workpiece(proposal, _config(), bundle2, cache=MemoryCache(), install=install)
    assert [type(d) for d in wp2.decisions] == [Retry, Accept] and wp2.terminal == Terminal.ACCEPTED


async def test_stage_restart_replays_recovers_and_bounds_attempts(proposal: TaskProposal) -> None:
    calls = 0

    class _Recovers(FakeEnvFactory):
        @override
        async def create(self, requirements: EnvironmentRequirements) -> FakeEnv:
            nonlocal calls
            calls += 1
            return await super().create(requirements)

    envs = _Recovers(
        _draft_commands(), on_run=lambda _c, n: Restart("fake machine died") if calls == 1 and n == 2 else None
    )
    assert (
        await run_workpiece(
            proposal, _config(), _resources(envs, _author_script()), cache=MemoryCache(), install=install
        )
    ).terminal == Terminal.ACCEPTED
    assert len(envs.created) == 2

    stuck = _envs(fail_on_second_cmd=True)
    trace = MemoryTraceSink()
    held = await run_workpiece(
        proposal, _config(), _resources(stuck, _author_script()), cache=MemoryCache(), trace=trace, install=install
    )
    assert held.terminal == Terminal.HELD and len(stuck.created) == STAGE_REPLAY_ATTEMPTS
    notes = [row.detail.split(":")[0] for row in trace.rows if row.kind == "effect.note" and row.detail]
    assert notes == [f"Stage author round 0 attempt {i} of 3" for i in (1, 2, 3)]


async def test_driver_bucket_split_eligibility_and_lifecycle(
    proposal: TaskProposal, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GLM_API_KEY", "fake")
    harness = DriverHarness(tmp_path, proposal, overlay={"proposals.environments": ["container"]})
    paths = [tmp_path / f"slot-{i}.proposal.json" for i in range(16)]
    for p in paths:
        p.write_bytes(harness.proposal_path.read_bytes())
    manifest = tmp_path / "manifest.txt"
    manifest.write_text("\n".join(map(str, paths)))
    launched: list[str] = []
    monkeypatch.setattr(
        driver.subprocess,
        "Popen",
        lambda cmd, **_kw: (launched.append(cmd[cmd.index("--proposals") + 1]), SimpleNamespace(wait=lambda: 0))[1],
    )
    await driver.run_batch(
        Namespace(
            proposals=str(manifest),
            policy=str(harness.policy_path),
            output=str(harness.output_dir),
            glm_base_url="http://fake/v1",
            glm_relay_job=None,
            controller_url=None,
            resume_held=False,
            concurrency=2,
            buckets=4096,
            bucket_range=(0, 4096),
            ranks=(),
        )
    )
    assert launched == list(map(str, paths))

    # Bug persists HELD in state.json, subsequent run skips HELD, --resume-held recovers to ACCEPTED.
    monkeypatch.setattr(driver, "runtime", harness.fake_runtime(lambda _p: (_config(), _resources(_envs(), ()))))
    with pytest.raises(RuntimeError, match="exhaust"):
        await driver.run_one(harness.args())
    saved = read_state(str(harness.published_dir))
    assert (
        saved is not None
        and saved.head.workpiece.terminal is Terminal.HELD
        and "bug:" in str(saved.head.workpiece.decisions[-1])
    )
    await driver.run_one(harness.args())

    monkeypatch.setattr(
        driver, "runtime", harness.fake_runtime(lambda _p: (_config(), _resources(_envs(), _author_script())))
    )
    await driver.run_one(harness.args(resume_held=True))
    resumed_state = read_state(str(harness.published_dir))
    assert resumed_state is not None and resumed_state.head.workpiece.terminal is Terminal.ACCEPTED

    # Interrupted run preserves paid inference in EffectCache and resumes cleanly without repeating calls.
    h2 = DriverHarness(tmp_path / "partial", proposal, overlay={"proposals.environments": ["container"]})

    class _InterruptedInference(FakeInference):
        @override
        async def complete(self, request: InferenceRequest) -> Completion:
            if len(self.requests) == 2:
                raise asyncio.CancelledError()
            return await super().complete(request)

    first = replace(_resources(_envs(), ()), inference=_InterruptedInference(_author_script()))
    second = _resources(_envs(), _author_script()[2:])
    attempts = iter((first, second))
    monkeypatch.setattr(driver, "runtime", h2.fake_runtime(lambda _p: (_config(), next(attempts))))
    with pytest.raises(asyncio.CancelledError):
        await driver.run_one(h2.args())
    await driver.run_one(h2.args())
    state2 = read_state(str(h2.published_dir))
    assert state2 is not None and state2.head.workpiece.terminal is Terminal.ACCEPTED
    assert isinstance(first.inference, FakeInference) and len(first.inference.requests) == 2
    assert isinstance(second.inference, FakeInference) and len(second.inference.requests) == len(_author_script()) - 2


@pytest.mark.parametrize("reason", tuple(StopReason))
def test_author_abandonment_serialization(proposal: TaskProposal, reason: StopReason) -> None:
    edge = _config().transitions[(Stage.AUTHOR, Stopped)]
    stopped = edge[1](Workpiece(proposal, decisions=(Modify(("prior",)),)), Stopped(reason, Conversation((), ())))
    assert (edge[0](stopped) if callable(edge[0]) else edge[0]) is None
    published = WORKPIECE.validate_json(WORKPIECE.dump_json(stopped))
    assert published.terminal is Terminal.ABANDONED and published.decisions[-1] == Abandon(
        (f"author stopped: {reason.value} after 0 turns",)
    )


async def test_startup_transient_retries_and_accepts(
    proposal: TaskProposal, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GLM_API_KEY", "fake")
    h = DriverHarness(tmp_path / "startup", proposal, overlay={"proposals.environments": ["container"]})
    created = 0

    class _FlakyStart(FakeEnvFactory):
        @override
        async def create(self, requirements: EnvironmentRequirements) -> FakeEnv:
            nonlocal created
            created += 1
            if created == 1:
                raise Transient("Environment startup did not resolve")
            return await super().create(requirements)

    monkeypatch.setattr(
        driver,
        "runtime",
        h.fake_runtime(lambda _p: (_config(), _resources(_FlakyStart(_draft_commands()), _author_script()))),
    )
    await driver.run_one(h.args())
    state = read_state(str(h.published_dir))
    assert created == 2 and state is not None and state.head.workpiece.terminal is Terminal.ACCEPTED
