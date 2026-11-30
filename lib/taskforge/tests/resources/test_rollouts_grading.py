# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import asyncio
import json
from functools import partial
from pathlib import Path, PurePosixPath

import pytest
from rolloutengine.engine import RolloutEngine
from rolloutengine.harness.shell import ShellHarness
from rolloutengine.models import (
    GradedRollout,
    Rollout,
    RolloutInterrupted,
    RolloutOperation,
    TaskRolloutSpec,
    TraceMode,
)
from rolloutengine.test_support import (
    arithmetic_task,
    machine_runtime,
    rollout_limits,
    rollout_spec,
    shell_call,
    tool_observations,
)
from shellbox.machine import (
    ExecSetupFailed,
    MachineCancelled,
    MachineOutputLimitExceeded,
    MachineTerminated,
    MachineUnavailable,
)
from taskcompendium.grading_result import GradeResult, GradingFailure, Outcome
from taskcompendium.models import (
    AssistantToolCalls,
    CommandSemantics,
    ConversationInput,
    ConversationToolCall,
    ConversationTrace,
    EnvironmentRequirements,
    ResourceGroups,
    ScriptGrader,
    StdoutReward,
    TextMessage,
    ToolResult,
)
from taskcompendium.runtime.resources import inline_resource

from taskforge.effects.context import Context
from taskforge.effects.events import Event, Retrying
from taskforge.effects.issues import OutputBudgetExhausted, Restart, Transient
from taskforge.effects.log import EventLog
from taskforge.harness.protocol import ToolResult as ToolReply
from taskforge.harness.tools.grade import GradeTool
from taskforge.lowering import (
    GRADING_MACHINE,
    TOOL_HARNESS,
    LoweringSettings,
    requirements,
    rollout_engine,
    shellsim_factory,
)
from taskforge.models import Candidate
from taskforge.resources.env import ShellboxEnvFactory, WriteFile
from taskforge.resources.grading import GradeCandidate, GradingResource, ScriptedModel, candidate_turns, grade
from taskforge.resources.rollouts import RolloutResource, SolverRollout, interruption, run_rollout
from taskforge.stages.author import install_env
from taskforge.test_support import FakeEngine, LocalIrisFactory, fixed_model


def test_candidate_file_calls_do_not_collide_with_conversation_history() -> None:
    history = (TextMessage(role="user", content="Solve"),)
    for call_id in ("file-0", "file-0-", "file-1"):
        history += (
            AssistantToolCalls(calls=(ConversationToolCall(call_id=call_id, name="shell", arguments={}),)),
            ToolResult(call_id=call_id, content="done"),
        )
    task = arithmetic_task(context=ConversationInput(events=history))
    turns = candidate_turns(
        Candidate("12", (inline_resource("a", b"a"), inline_resource("b", b"b"))), rollout_spec(task)
    )
    assert len(turns) == 3
    used = {"file-0", "file-0-", "file-1"}
    for turn in turns[:-1]:
        calls = turn["tool_calls"]
        assert isinstance(calls, list) and calls[0]["id"] not in used
        used.add(calls[0]["id"])
        event = AssistantToolCalls(calls=(ConversationToolCall(call_id=calls[0]["id"], name="shell", arguments={}),))
        history += (event, ToolResult(call_id=calls[0]["id"], content="done"))
    ConversationTrace(events=(*history, TextMessage(role="assistant", content="12")))


@pytest.mark.parametrize("operation", tuple(RolloutOperation))
async def test_rollout_interruptions_and_machine_failure_policy(operation: RolloutOperation) -> None:
    interrupted = RolloutInterrupted(Rollout("trial", (), "interrupted"), operation)
    cause = RuntimeError("sandbox startup failed")
    cause.__cause__ = RuntimeError("ImagePullBackOff: registry")
    interrupted.__cause__ = cause
    engine = FakeEngine((interrupted,))
    resource = RolloutResource(engine, fixed_model, "test-config")
    with pytest.raises(Transient if operation == RolloutOperation.START else Restart) as failure:
        await resource.run(SolverRollout(rollout_spec(arithmetic_task()), 4, 2))
    assert failure.value.__cause__ is interrupted and engine.run_ids == ["arithmetic:4:2"]

    for err in (MachineCancelled("cancelled"), MachineUnavailable("down"), MachineOutputLimitExceeded("limit")):
        wrapped = RolloutInterrupted(Rollout("f", (), "interrupted"), operation)
        wrapped.__cause__ = err
        expected = (
            (OutputBudgetExhausted if operation is RolloutOperation.ADVANCE else Restart)
            if isinstance(err, MachineOutputLimitExceeded)
            else Transient
        )
        assert type(interruption(wrapped)) is expected


async def test_grading_runs_real_engine_retries_timeouts_and_setup_failures() -> None:
    spec = rollout_spec(arithmetic_task(), trace=TraceMode.MESSAGES)
    engine = RolloutEngine({}, {"shell": ShellHarness(command_timeout=None)})
    grader = GradingResource(engine, "test-config")
    assert (await grader.grade(GradeCandidate(spec, Candidate("12")))).reward == 1
    assert (await grader.grade(GradeCandidate(spec, Candidate("9")))).reward == 0

    timeout = GradeResult(Outcome.INFRA_ERROR, None, "timeout", failure=GradingFailure.TIMEOUT)
    success = GradeResult(Outcome.GRADED, 1, "correct")
    rollout = Rollout("trial", (), "stop")
    retry_engine = FakeEngine((GradedRollout(rollout, timeout), GradedRollout(rollout, success)))
    assert await GradingResource(retry_engine, "cfg").grade(GradeCandidate(spec, Candidate("12"))) == success
    assert len(set(retry_engine.run_ids)) == 2

    setup_err = RolloutInterrupted(Rollout("trial", (), "interrupted"), RolloutOperation.GRADE)
    setup_err.__cause__ = ExecSetupFailed("handshake refused")
    events: list[Event[None]] = []
    assert (
        await grade(
            GradeCandidate(spec, Candidate("12")),
            GradingResource(FakeEngine((setup_err, GradedRollout(rollout, success))), "t"),
            notify=events.append,
        )
    ).reward == 1
    assert len(events) == 1 and isinstance(events[0], Retrying)
    with pytest.raises(Restart, match="exhausted its retry budget"):
        await grade(
            GradeCandidate(spec, Candidate("12")),
            GradingResource(FakeEngine((setup_err,) * 3), "t"),
            notify=events.append,
        )


@pytest.mark.parametrize("solver", [False, True])
async def test_early_grader_cut_is_not_cached_for_stage_replay(solver: bool) -> None:
    cut = RolloutInterrupted(Rollout("cut", (), "interrupted"), RolloutOperation.GRADE)
    cut.__cause__ = MachineTerminated("cut")
    engine = FakeEngine((cut, GradedRollout(Rollout("ok", (), "stop"), GradeResult(Outcome.GRADED, 1))))
    ctx = Context(log=EventLog())
    spec = rollout_spec(arithmetic_task())
    if solver:
        res = RolloutResource(engine, fixed_model, "cut-test")
        ctx.resource(res, res.fingerprint)
        ctx.handle(SolverRollout, partial(run_rollout, notify=ctx.emit), uses=(res,))
        event: Event[object] = SolverRollout(spec, 0, 0)
    else:
        res_g = GradingResource(engine, "cut-test")
        ctx.resource(res_g, res_g.fingerprint)
        ctx.handle(GradeCandidate, partial(grade, notify=ctx.emit), uses=(res_g,))
        event = GradeCandidate(spec, Candidate("12"))
    with pytest.raises(Restart):
        await ctx.emit(event)
    await ctx.emit(event)
    await ctx.emit(event)
    await ctx.drain()
    assert len(engine.run_ids) == 2


@pytest.mark.parametrize("path", ["answer.py", "/workspace/answer.py", "/elsewhere/answer.py"])
async def test_grade_tool_stages_candidate_file_at_workspace_path(path: str) -> None:
    script = b"from pathlib import Path\nprint(int(Path('/workspace/answer.py').read_text() == 'print(12)'))\n"
    grader = ScriptGrader(
        argv=("python3", "/tests/grade.py"),
        reward=StdoutReward(),
        environment=requirements(image=None),
        answer_path="/app/answer.txt",
        timeout=120,
    )
    task = arithmetic_task(
        grader=grader,
        resources=ResourceGroups(verifier=(inline_resource("grade.py", script),)),
        environment_requirements=requirements(image=None),
        output_paths=("/workspace/answer.py",),
    )
    resource = GradingResource(rollout_engine({"shellsim": shellsim_factory()}, command_timeout=None), "test")
    ctx = Context(log=EventLog())
    env = await ShellboxEnvFactory(shellsim_factory(), machine_runtime(backend="shellsim"), 5, ctx.emit).create(
        requirements(image=None)
    )
    try:
        install_env(ctx, env)
        ctx.resource(resource, resource.fingerprint)
        ctx.handle(GradeCandidate, partial(grade, notify=ctx.emit), uses=(resource,))
        await ctx.emit(WriteFile(PurePosixPath("/workspace/task.json"), task.model_dump_json().encode()))
        await ctx.emit(WriteFile(PurePosixPath("/workspace/answer.py"), b"print(12)"))
        await ctx.emit(WriteFile(PurePosixPath("/elsewhere/answer.py"), b"print(12)"))
        tool = GradeTool(
            "/workspace/task.json",
            {"shellsim": shellsim_factory()},
            LoweringSettings(GRADING_MACHINE, GRADING_MACHINE, rollout_limits()),
        )
        result = await tool(ctx, json.dumps({"reply": "12", "files": [path]}))
        await ctx.drain()
    finally:
        await env.close()
    assert isinstance(result, ToolReply)
    assert (
        ("pass a path relative to /workspace" in result.content)
        if path.startswith("/elsewhere")
        else (json.loads(result.content)["reward"] == 1)
    )


async def test_solver_command_timeout_on_iris_continues_on_same_machine(tmp_path: Path) -> None:
    shell_task = arithmetic_task(
        environment_requirements=EnvironmentRequirements(
            command_semantics=CommandSemantics.LINUX_PROCESS,
            docker_image="fixture@sha256:" + "0" * 64,
            capabilities=("shell",),
        )
    )
    spec: TaskRolloutSpec = rollout_spec(
        shell_task, harness=TOOL_HARNESS, machine=machine_runtime(backend="iris"), trace=TraceMode.MESSAGES
    )
    factory = LocalIrisFactory(tmp_path)
    turns = (
        shell_call("sleep 30", call_id="slow"),
        shell_call("printf 12 > answer"),
        {"role": "assistant", "content": "12"},
    )
    resource = RolloutResource(rollout_engine({"iris": factory}, command_timeout=0.3), ScriptedModel(turns, 0), "config")
    events: list[Event[None]] = []
    async with asyncio.TaskGroup() as group:
        trials = [
            group.create_task(run_rollout(SolverRollout(spec, i, 0), resource, notify=events.append)) for i in range(3)
        ]
    for trial in trials:
        graded = trial.result()
        assert (graded.grade.status, graded.grade.reward) == (Outcome.GRADED, 1)
        slow, after = tool_observations(graded)
        assert (slow["reason"], after["reason"], after["exit_code"]) == ("timed_out", "exited", 0)
    assert [(root / "workspace" / "answer").read_text() for root in factory.created] == ["12"] * 3 and not events
