# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import PurePosixPath
from typing import override

import pytest
from lib.taskforge.tests.stage_fakes import CandidateEngine, Environments, RecordingHarness, SolverEngine, solver_model
from rolloutengine.models import TOTAL_TURN_TIMEOUT_STOP_REASON, GradedRollout, Model, Rollout, TaskRolloutSpec
from rolloutengine.test_support import arithmetic_task
from shellbox.context import ShellboxContext
from shellbox.image import TaskResource
from taskcompendium.grading_result import GradeResult, Outcome
from taskcompendium.models import EnvironmentRequirements

from taskforge.config import TaskforgeConfig
from taskforge.coordinator import run_workpiece
from taskforge.effects.context import Context
from taskforge.effects.events import StageCompleted
from taskforge.effects.log import EventLog
from taskforge.harness.protocol import Stopped, StopReason
from taskforge.model.controls import CONTROLS, Candidate, Control, ControlKind, RewardBand
from taskforge.model.llm import Completion, FinishReason, ToolCall
from taskforge.model.proposal import TaskProposal
from taskforge.model.review import (
    ControlResult,
    Incomplete,
    Modify,
    Retry,
    ValidationResult,
)
from taskforge.model.workpiece import Conversation, Generated, Submission, Terminal, Workpiece
from taskforge.policy import load_policy
from taskforge.policy.defaults import DEFAULTS_DIR
from taskforge.resources.bundle import Resources
from taskforge.resources.clock import Clock
from taskforge.resources.env import EnvFactory, FakeEnv
from taskforge.resources.grading import GradingResource
from taskforge.resources.ids import Ids
from taskforge.resources.inference import FakeInference
from taskforge.resources.rollouts import Engine, RolloutResource
from taskforge.resources.web import FakeWeb
from taskforge.stages.rules import assess, default_review
from taskforge.stages.validate import validate
from taskforge.wiring import build_config, install


def _default_controls() -> tuple[Control, ...]:
    return (
        Control(Candidate("12"), RewardBand(Outcome.GRADED, 1, 1), ControlKind.POSITIVE),
        Control(Candidate("9"), RewardBand(Outcome.GRADED, 0, 0), ControlKind.NEGATIVE),
    )


class _WorkspaceEnvs(EnvFactory):
    def __init__(self, initial_files: Mapping[PurePosixPath, bytes] | None = None) -> None:
        self.initial_files = dict(initial_files or {})

    @override
    async def create(
        self, requirements: EnvironmentRequirements, resources: tuple[TaskResource, ...] = (), *, role: str
    ) -> FakeEnv:
        env = FakeEnv(role, {}, lambda _: None)
        env.files.update(self.initial_files)
        return env


@dataclass(slots=True)
class _CountingSolver(Engine):
    """Grades trials as passing (1/k) or failing (0/k) per validation wave, counting every call."""

    k: int
    passing_waves: frozenset[int]
    calls: int = 0
    waves: int = 0

    @override
    async def run_task(self, spec: TaskRolloutSpec, model: Model, *, rollout_id: str | None = None) -> GradedRollout:
        wave = self.calls // self.k
        trial = self.calls % self.k
        self.calls += 1
        self.waves = wave + 1
        solved = wave in self.passing_waves and trial == 0
        grade = GradeResult(Outcome.GRADED, 1.0 if solved else 0.0, None, passed=solved)
        return GradedRollout(Rollout(rollout_id or spec.task.id, (), "12" if solved else "9", {}, {}), grade)


def _call(name: str, arguments: Mapping[str, object], call_id: str) -> Completion:
    return Completion("", (ToolCall(call_id, name, json.dumps(arguments)),), FinishReason.TOOL_CALLS)


def _write_task(task_id: str, call_id: str) -> Completion:
    task = arithmetic_task(id=task_id)
    return _call("write_file", {"path": "/workspace/task.json", "content": task.model_dump_json()}, call_id)


def _write_controls(controls: tuple[Control, ...], call_id: str) -> Completion:
    payload = CONTROLS.dump_json(controls).decode()
    return _call("write_file", {"path": "/workspace/controls.json", "content": payload}, call_id)


def _arm_t_config(**overrides: object) -> TaskforgeConfig:
    policy = load_policy(DEFAULTS_DIR).overlaid(
        {"solver.k": 2, "adversary.roster": [], "budget.max_modify_rounds": 1, **overrides}
    )
    return build_config(policy, "T", ShellboxContext())


def _bundle(responses: Sequence[Completion], solver: Engine | None = None, grader: Engine | None = None) -> Resources:
    return Resources(
        _WorkspaceEnvs(),
        FakeInference(responses),
        RolloutResource(solver or SolverEngine(2), solver_model, "solver"),
        GradingResource(grader or CandidateEngine(), "grader"),
        Clock(lambda: 1),
        Ids(lambda: "workpiece"),
        ShellboxContext(),
        FakeWeb({}, {}),
    )


def _stages(log: EventLog) -> list[str]:
    return [str(record.event.stage) for record in log.records if isinstance(record.event, StageCompleted)]


async def test_validate_tool_deduplicates_same_digest_without_spending_budget(proposal: TaskProposal) -> None:
    solver = _CountingSolver(k=2, passing_waves=frozenset({0, 1}))
    responses = (
        _write_task("draft-a", "w-task-a"),
        _write_controls(_default_controls(), "w-ctrl"),
        _call("validate", {}, "val-a-1"),
        _call("validate", {}, "val-a-cached"),
        _write_task("draft-b", "w-task-b"),
        _call("validate", {}, "val-b-1"),
        _write_task("draft-c", "w-task-c"),
        _call("validate", {}, "val-c-refused"),
        _write_task("draft-b", "w-task-b-again"),
        _call("submit", {"notes": "done"}, "submit"),
    )
    bundle = _bundle(responses, solver=solver)
    log = EventLog()
    wp = await run_workpiece(
        Workpiece(proposal.header.id, Generated(proposal)),
        _arm_t_config(**{"budget.max_validate_calls": 2}),
        bundle,
        log,
        install=install,
    )
    assert wp.terminal is Terminal.ACCEPTED
    assert solver.calls == 4
    assert len(wp.evidence) == 2
    assert len(wp.tool_validations) == 2
    assert _stages(log) == ["author", "validate", "author", "validate", "author", "review"]
    assert wp.session is not None
    messages = wp.session.messages
    assert any(
        msg.tool_call_id == "val-a-cached" and "reusing previous validation" in msg.content.lower() for msg in messages
    )
    assert any(msg.tool_call_id == "val-c-refused" and "budget" in msg.content.lower() for msg in messages)


async def test_submit_reuses_earlier_complete_validation_after_revert(proposal: TaskProposal) -> None:
    solver = _CountingSolver(k=2, passing_waves=frozenset({0}))
    responses = (
        _write_task("draft-a", "w-task-a"),
        _write_controls(_default_controls(), "w-ctrl"),
        _call("validate", {}, "val-a"),
        _write_task("draft-b", "w-task-b"),
        _call("validate", {}, "val-b"),
        _write_task("draft-a", "revert-a"),
        _call("submit", {"notes": "revert to passing draft"}, "submit"),
    )
    log = EventLog()
    wp = await run_workpiece(
        Workpiece(proposal.header.id, Generated(proposal)),
        _arm_t_config(),
        _bundle(responses, solver=solver),
        log,
        install=install,
    )
    assert wp.terminal is Terminal.ACCEPTED
    assert solver.calls == 4
    assert _stages(log) == ["author", "validate", "author", "validate", "author", "review"]
    assert wp.submission is not None and wp.submission.task.id == "draft-a"


@pytest.mark.parametrize("change", ["task", "controls"])
async def test_changing_task_or_controls_triggers_fresh_validation(proposal: TaskProposal, change: str) -> None:
    solver = _CountingSolver(k=2, passing_waves=frozenset({0, 1}))
    alt_controls = (
        *_default_controls(),
        Control(Candidate("0"), RewardBand(Outcome.GRADED, 0, 0), ControlKind.NEGATIVE),
    )
    edit = _write_task("draft-b", "edit") if change == "task" else _write_controls(alt_controls, "edit")
    responses = (
        _write_task("draft-a", "w-task-a"),
        _write_controls(_default_controls(), "w-ctrl"),
        _call("validate", {}, "val-1"),
        edit,
        _call("validate", {}, "val-2"),
        _call("submit", {"notes": "done"}, "submit"),
    )
    log = EventLog()
    wp = await run_workpiece(
        Workpiece(proposal.header.id, Generated(proposal)),
        _arm_t_config(),
        _bundle(responses, solver=solver),
        log,
        install=install,
    )
    assert wp.terminal is Terminal.ACCEPTED
    assert solver.calls == 4
    assert len(wp.evidence) == 2
    assert _stages(log) == ["author", "validate", "author", "validate", "author", "review"]


async def test_incomplete_validation_is_not_reused_by_validate_tool(proposal: TaskProposal) -> None:
    class _TimeoutFirstWave(Engine):
        def __init__(self) -> None:
            self.calls = 0

        @override
        async def run_task(self, spec: TaskRolloutSpec, model: Model, *, rollout_id: str | None = None) -> GradedRollout:
            self.calls += 1
            if self.calls <= 2:
                return GradedRollout(
                    Rollout(rollout_id or spec.task.id, (), TOTAL_TURN_TIMEOUT_STOP_REASON),
                    GradeResult(Outcome.GRADED, 1.0, passed=True),
                )
            solved = self.calls == 3
            return GradedRollout(
                Rollout(rollout_id or spec.task.id, (), "12" if solved else "9", {}, {}),
                GradeResult(Outcome.GRADED, 1.0 if solved else 0.0, passed=solved),
            )

    solver = _TimeoutFirstWave()
    responses = (
        _write_task("draft-a", "w-task"),
        _write_controls(_default_controls(), "w-ctrl"),
        _call("validate", {}, "val-incomplete"),
        _call("validate", {}, "val-complete"),
        _call("submit", {"notes": "done"}, "submit"),
    )
    log = EventLog()
    wp = await run_workpiece(
        Workpiece(proposal.header.id, Generated(proposal)),
        _arm_t_config(),
        _bundle(responses, solver=solver),
        log,
        install=install,
    )
    assert wp.terminal is Terminal.ACCEPTED
    assert solver.calls == 4
    assert len(wp.evidence) == 2
    assert _stages(log) == ["author", "validate", "author", "validate", "author", "review"]


async def test_max_validate_calls_is_enforced_across_modify_rounds(proposal: TaskProposal) -> None:
    solver = _CountingSolver(k=2, passing_waves=frozenset({2}))
    responses = (
        # Round 0: spend call 1 of 2, submit unchanged -> Modify.
        _write_task("draft-0", "w-0"),
        _write_controls(_default_controls(), "w-ctrl"),
        _call("validate", {}, "r0-val"),
        _call("submit", {"notes": "r0"}, "r0-submit"),
        # Round 1: spend call 2 of 2 on a new draft, submit unchanged -> Modify.
        _write_task("draft-1", "w-1"),
        _call("validate", {}, "r1-val"),
        _call("submit", {"notes": "r1"}, "r1-submit"),
        # Round 2: budget is exhausted across the workpiece; validate is refused, submit still validates draft-2.
        _write_task("draft-2", "w-2"),
        _call("validate", {}, "r2-val-refused"),
        _call("submit", {"notes": "r2"}, "r2-submit"),
    )
    bundle = _bundle(responses, solver=solver)
    log = EventLog()
    wp = await run_workpiece(
        Workpiece(proposal.header.id, Generated(proposal)),
        _arm_t_config(**{"budget.max_modify_rounds": 2, "budget.max_validate_calls": 2}),
        bundle,
        log,
        install=install,
    )
    assert wp.terminal is Terminal.ACCEPTED
    assert wp.round == 2
    assert len(wp.tool_validations) == 2
    assert solver.calls == 6
    assert _stages(log) == [
        "author",
        "validate",
        "author",
        "review",
        "author",
        "validate",
        "author",
        "review",
        "author",
        "validate",
        "review",
    ]
    assert wp.session is not None
    assert any(msg.tool_call_id == "r2-val-refused" and "budget" in msg.content.lower() for msg in wp.session.messages)


@pytest.mark.parametrize(
    ("grade", "expected_decision"),
    [
        (GradeResult(Outcome.GRADED, 0.0, passed=False), Modify),
        (GradeResult(Outcome.UNAVAILABLE, None), Retry),
    ],
)
async def test_validate_short_circuits_on_failing_control_before_solver_and_adversary(
    proposal: TaskProposal, grade: GradeResult, expected_decision: type[Modify] | type[Retry]
) -> None:
    submission = Submission(arithmetic_task(), _default_controls(), "draft")
    workpiece = Workpiece(proposal.header.id, Generated(proposal), submission=submission)
    solver = _CountingSolver(k=2, passing_waves=frozenset({0}))
    envs = Environments()
    adversary = RecordingHarness(Stopped(StopReason.FINISHED, Conversation((), ())))
    base = _arm_t_config()
    cfg = replace(
        base,
        policy=base.policy.overlaid({"adversary.roster": ["finder"]}),
        adversaries={"finder": adversary},
        tools={**base.tools, "finder": {}},
    )
    bundle = Resources(
        envs,
        FakeInference(()),
        RolloutResource(solver, solver_model, "solver"),
        GradingResource(CandidateEngine(grade), "grader"),
        Clock(lambda: 1),
        Ids(lambda: "workpiece"),
        ShellboxContext(),
        FakeWeb({}, {}),
    )
    ctx = Context(log=EventLog())
    install(ctx, bundle)
    result = (await validate(ctx, workpiece, cfg, bundle)).result
    await ctx.drain()

    assert result.solver == ()
    assert result.adversary == ()
    assert len(result.controls) == 2
    assert solver.calls == 0
    assert envs.created == []
    assert adversary.session is None
    decision = default_review(workpiece.with_(evidence=(result,)), cfg.band, cfg.budget)
    assert isinstance(decision, expected_decision)


@pytest.mark.parametrize(
    "controls",
    [
        (),
        (ControlResult(0, GradeResult(Outcome.GRADED, 1.0, passed=True), True),),
    ],
)
def test_assess_returns_incomplete_when_solver_absent_without_control_failure(
    proposal: TaskProposal, controls: tuple[ControlResult, ...]
) -> None:
    cfg = _arm_t_config()
    result = ValidationResult("digest", (), controls, ())
    assert isinstance(assess(result, cfg.band, Generated(proposal)), Incomplete)
