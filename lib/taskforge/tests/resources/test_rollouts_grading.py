# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
import stat
from functools import partial
from pathlib import Path, PurePosixPath
from typing import override

import pytest
from lib.taskforge.tests.resources.iris_fakes import LocalController, local_iris_machine
from lib.taskforge.tests.resources.rollout_fakes import FakeEngine, twelve
from lib.taskforge.tests.resources.test_env import MemoryMachine
from rolloutengine.engine import RolloutEngine, WorkspaceHooks
from rolloutengine.harness.shell import ShellHarness
from rolloutengine.machines import MachineSetupError
from rolloutengine.models import (
    GradedRollout,
    Model,
    ModelRequest,
    ModelTurn,
    Rollout,
    RolloutInterrupted,
    RolloutOperation,
    TaskRolloutSpec,
    TraceMode,
)
from rolloutengine.test_support import arithmetic_task, machine_runtime, rollout_limits, rollout_spec
from shellbox.backends.iris.machine import IrisMachine, IrisMachineFactory
from shellbox.backends.shellsim.machine import ShellSimMachineFactory
from shellbox.context import ShellboxContext
from shellbox.machine import (
    Command,
    ExecSetupFailed,
    ExitReason,
    MachineCancelled,
    MachineOutputLimitExceeded,
    MachineSpec,
    MachineTerminated,
    MachineUnavailable,
    Result,
)
from taskcompendium.grader import verifyit_package
from taskcompendium.grading_result import GradeResult, GradingFailure, Outcome
from taskcompendium.models import (
    AssistantToolCalls,
    ConversationInput,
    ConversationToolCall,
    ConversationTrace,
    EnvironmentRequirements,
    GraderMachine,
    ResourceGroups,
    ScriptGrader,
    StdoutReward,
    TextMessage,
    ToolResult,
)
from taskcompendium.runtime.resources import inline_resource
from verifyit.spec import NumericSpec

from taskforge.effects.context import Context
from taskforge.effects.events import Event, Retrying
from taskforge.effects.issues import EnvironmentSetupFailed, OutputBudgetExhausted, Restart, Transient
from taskforge.effects.log import EventLog
from taskforge.harness.protocol import ToolResult as ToolReply
from taskforge.harness.tools.grade import GradeTool
from taskforge.lowering import LoweringSettings, lower, requirements, rollout_engine
from taskforge.model.controls import CANDIDATE_REPLAY_HARNESS, Candidate
from taskforge.resources import workspace_guest
from taskforge.resources.env import ShellboxEnvFactory, WriteFile
from taskforge.resources.grading import GradeCandidate, GradingResource, WorkspaceControl, candidate_turns, grade
from taskforge.resources.rollouts import Engine, RolloutResource, SolverRollout, interruption, run_rollout
from taskforge.stages.author import install_env


async def test_exact_chat_grades_candidate_without_claim_metadata() -> None:
    machines = ShellboxContext()
    engine = rollout_engine(machines, command_timeout=None)
    context = ConversationInput(
        events=(
            TextMessage(role="user", content="Start with the number 7."),
            TextMessage(role="assistant", content="I have 7."),
            TextMessage(role="user", content="What do you get when you add 5?"),
        )
    )
    oracle = inline_resource("solution/answer.txt", b"12")
    task = arithmetic_task(context=context, resources=ResourceGroups(oracle=(oracle,)))
    spec = lower(task, LoweringSettings(machine_runtime(), rollout_limits()), machines)
    assert spec.task.resources.oracle == ()
    assert task.resources.oracle == (oracle,)
    claim = '{"defect":"false_accept","deserved_reward":0,"why":"candidate violates the required sum"}'

    async def probe(request: ModelRequest) -> ModelTurn:
        assert request.messages[0]["content"] == "Start with the number 7."
        assert "ordinary candidate" in request.messages[-1]["content"]
        return ModelTurn({"role": "assistant", "content": "12\nADVERSARY_CLAIM " + claim}, (), (), None, "stop")

    resource = RolloutResource(engine, twelve, "claim-test", adversary_model=probe)
    result = await resource.run(
        SolverRollout(spec.model_copy(update={"trace": TraceMode.MESSAGES}), 0, 0, "Submit an ordinary candidate.")
    )

    assert result.grade.reward == 1
    turn = result.rollout.conversations[0].steps[-1].turn
    assert turn.message["content"] == "12"
    assert turn.metadata["adversary_claim"] == claim


def test_workspace_archive_restores_task_state_and_changes_outside_workdir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tmp_path = tmp_path.resolve()
    filesystem = tmp_path / "filesystem"
    task_root = filesystem / "work"
    task_root.mkdir(parents=True)
    original = task_root / "old-answer"
    original.write_text("setup file")
    outside = filesystem / "submission-state"
    outside.write_text("setup state")

    monkeypatch.setattr(workspace_guest, "inventory", partial(workspace_guest.inventory, filesystem))
    monkeypatch.setattr(workspace_guest, "process_start_ticks", dict)
    monkeypatch.setattr(workspace_guest, "excluded_paths", set)
    staging = tmp_path / "archive"
    staging.mkdir()
    (staging / "baseline.json").write_text(json.dumps({"paths": workspace_guest.inventory(), "processes": {}}))

    original.unlink()
    answer = task_root / "answer"
    answer.write_text("12")
    answer.chmod(0o750)
    link = task_root / "latest"
    link.symlink_to(answer.name)
    outside.write_text("finished state")
    roots = (str(task_root),)
    workspace_guest.capture(staging, roots, 1_000_000)

    answer.unlink()
    link.unlink()
    original.write_text("setup file")
    outside.write_text("setup state")
    workspace_guest.restore(staging, roots)

    assert not original.exists()
    assert answer.read_text() == "12"
    assert stat.S_IMODE(answer.stat().st_mode) == 0o750
    assert link.readlink() == Path("answer")
    assert outside.read_text() == "finished state"


def test_candidate_file_calls_do_not_collide_with_conversation_history() -> None:
    history = (TextMessage(role="user", content="Solve"),)
    for call_id in ("file-0", "file-0-", "file-1"):
        history += (
            AssistantToolCalls(calls=(ConversationToolCall(call_id=call_id, name="shell", arguments={}),)),
            ToolResult(call_id=call_id, content="done"),
        )
    task = arithmetic_task(context=ConversationInput(events=history))
    candidate = Candidate("12", (inline_resource("a", b"a"), inline_resource("b", b"b")))
    turns = candidate_turns(candidate, rollout_spec(task))
    assert len(turns) == 3
    used_ids = {"file-0", "file-0-", "file-1"}
    for turn in turns[:-1]:
        calls = turn["tool_calls"]
        assert isinstance(calls, list)
        call = calls[0]
        assert call["id"] not in used_ids
        used_ids.add(call["id"])
        event = AssistantToolCalls(calls=(ConversationToolCall(call_id=call["id"], name="shell", arguments={}),))
        ConversationTrace(events=(*history, event))
        history += (event, ToolResult(call_id=call["id"], content="done"))
    ConversationTrace(events=(*history, TextMessage(role="assistant", content="12")))


@pytest.mark.parametrize("operation", tuple(RolloutOperation))
async def test_rollout_interruptions_select_retry_or_restart(operation: RolloutOperation) -> None:
    interrupted = RolloutInterrupted(Rollout("trial", (), "interrupted"), operation)
    cause = RuntimeError("sandbox startup failed")
    cause.__cause__ = RuntimeError("ImagePullBackOff: registry.example.com/" + "a" * 400)
    interrupted.__cause__ = cause
    engine = FakeEngine((interrupted,))
    resource = RolloutResource(engine, twelve, "test-config")
    decision = Transient if operation == RolloutOperation.START else Restart
    with pytest.raises(decision) as failure:
        await resource.run(SolverRollout(rollout_spec(arithmetic_task()), 4, 2))
    assert failure.value.__cause__ is interrupted
    detail = (f"RuntimeError: {cause} <- RuntimeError: {cause.__cause__}")[:300]
    assert str(failure.value) == f"Rollout interrupted during {operation}: {detail}"
    assert "ImagePullBackOff" in str(failure.value)
    assert engine.rollout_ids == ["arithmetic:4:2"]


async def test_grading_runs_real_engine_without_inference() -> None:
    spec = rollout_spec(arithmetic_task(), trace=TraceMode.MESSAGES)
    engine = RolloutEngine(ShellboxContext(), {"shell": ShellHarness(command_timeout=None)})
    grader = GradingResource(engine, "test-config")
    correct = await grader.grade(GradeCandidate(spec, Candidate("12")))
    incorrect = await grader.grade(GradeCandidate(spec, Candidate("9")))
    assert correct.status == Outcome.GRADED and correct.reward == 1
    assert incorrect.status == Outcome.GRADED and incorrect.reward == 0
    authored = arithmetic_task(
        id="new-task", grader=verifyit_package(NumericSpec("9", tolerance_abs=0, tolerance_rel=0)).grader
    )
    new_grade = await grader.grade(GradeCandidate(rollout_spec(authored), Candidate("9")))
    assert new_grade.status == Outcome.GRADED and new_grade.reward == 1


async def test_grading_timeout_replays_candidate_on_new_attempt_once() -> None:
    timeout = GradeResult(
        Outcome.INFRA_ERROR,
        None,
        "timeout",
        failure=GradingFailure.TIMEOUT,
    )
    success = GradeResult(Outcome.GRADED, 1, "correct")
    rollout = Rollout("trial", (), "stop")
    engine = FakeEngine((GradedRollout(rollout, timeout), GradedRollout(rollout, success)))
    grader = GradingResource(engine, "config")
    assert await grader.grade(GradeCandidate(rollout_spec(arithmetic_task()), Candidate("12"))) == success
    assert engine.replies == ["12", "12"]
    assert len(set(engine.rollout_ids)) == 2


async def test_grading_repeated_timeout_returns_the_second_grade() -> None:
    timeout = GradeResult(
        Outcome.INFRA_ERROR,
        None,
        "timeout",
        failure=GradingFailure.TIMEOUT,
    )
    rollout = Rollout("trial", (), "stop")
    engine = FakeEngine((GradedRollout(rollout, timeout), GradedRollout(rollout, timeout)))
    grader = GradingResource(engine, "config")
    assert await grader.grade(GradeCandidate(rollout_spec(arithmetic_task()), Candidate("12"))) == timeout
    assert len(engine.rollout_ids) == 2


@pytest.mark.parametrize("failures", [1, 3])
async def test_grading_retries_pre_command_websocket_setup_failures(failures: int) -> None:
    interrupted = RolloutInterrupted(Rollout("trial", (), "interrupted"), RolloutOperation.GRADE)
    interrupted.__cause__ = ExecSetupFailed("handshake refused")
    success = GradedRollout(Rollout("trial", (), "stop"), GradeResult(Outcome.GRADED, 1, "ok"))
    engine = FakeEngine((*([interrupted] * failures), success))
    events: list[Event[None]] = []
    event = GradeCandidate(rollout_spec(arithmetic_task()), Candidate("12"))
    resource = GradingResource(engine, "test")
    if failures == 3:
        with pytest.raises(Restart, match="exhausted its retry budget"):
            await grade(event, resource, notify=events.append)
    else:
        assert (await grade(event, resource, notify=events.append)).reward == 1
    assert len(engine.rollout_ids) == min(failures + 1, 3)
    assert len(events) == min(failures, 2)
    assert all(isinstance(record, Retrying) for record in events)


@pytest.mark.parametrize("solver", [False, True])
async def test_early_grader_cut_is_not_cached_for_stage_replay(solver: bool) -> None:
    cut = RolloutInterrupted(Rollout("cut", (), "interrupted"), RolloutOperation.GRADE)
    cut.__cause__ = MachineTerminated("Iris command cut after 63s before 600s budget")
    success = GradeResult(Outcome.GRADED, 1)
    engine = FakeEngine((cut, GradedRollout(Rollout("ok", (), "stop"), success)))
    ctx = Context(log=EventLog())
    spec = rollout_spec(arithmetic_task())
    if solver:
        resource = RolloutResource(engine, twelve, "cut-test")
        ctx.resource(resource, resource.fingerprint)
        ctx.handle(SolverRollout, partial(run_rollout, notify=ctx.emit), uses=(resource,))
        event = SolverRollout(spec, 0, 0)
    else:
        resource = GradingResource(engine, "cut-test")
        ctx.resource(resource, resource.fingerprint)
        ctx.handle(GradeCandidate, partial(grade, notify=ctx.emit), uses=(resource,))
        event = GradeCandidate(spec, Candidate("12"))
    with pytest.raises(Restart):
        await ctx.emit(event)
    await ctx.emit(event)
    await ctx.emit(event)
    await ctx.drain()
    assert len(engine.rollout_ids) == 2


@pytest.mark.parametrize("operation", list(RolloutOperation))
@pytest.mark.parametrize(
    "failure",
    [
        MachineCancelled("parent job terminated"),
        MachineUnavailable("controller unavailable"),
        MachineOutputLimitExceeded("output budget exhausted"),
    ],
)
def test_machine_failure_policy(operation: RolloutOperation, failure: RuntimeError | ConnectionError) -> None:
    error = RolloutInterrupted(Rollout("failure", (), "interrupted"), operation)
    error.__cause__ = failure
    expected = (
        (OutputBudgetExhausted if operation is RolloutOperation.ADVANCE else Restart)
        if isinstance(failure, MachineOutputLimitExceeded)
        else Transient
    )
    decision = interruption(error)
    assert type(decision) is expected and str(failure) in str(decision)


def test_a_failing_setup_command_is_the_tasks_evidence_not_a_retry() -> None:
    error = RolloutInterrupted(Rollout("setup", (), "interrupted"), RolloutOperation.START)
    error.__cause__ = MachineSetupError(
        "git clone", Result(128, b"", b"fatal: could not read from remote", False, False, ExitReason.EXITED)
    )
    decision = interruption(error)
    assert type(decision) is EnvironmentSetupFailed and "git clone" in str(decision)


@pytest.mark.parametrize("path", ["answer.py", "/workspace/answer.py", "/elsewhere/answer.py"])
async def test_grade_tool_stages_candidate_file_at_its_workspace_path(path: str) -> None:
    script = b"""
from pathlib import Path
staged = Path('/workspace/answer.py')
print(int(staged.exists() and staged.read_text() == 'print(12)' and not Path('/workspace/workspace').exists()))
"""
    grader = ScriptGrader(
        argv=("python3", "/tests/grade.py"),
        reward=StdoutReward(),
        placement=GraderMachine(environment=requirements(image=None)),
        answer_path="/app/answer.txt",
        timeout=120,
    )
    task = arithmetic_task(
        grader=grader,
        resources=ResourceGroups(verifier=(inline_resource("grade.py", script),)),
        environment_requirements=requirements(image=None),
        output_paths=("/workspace/answer.py",),
    )
    resource = GradingResource(
        rollout_engine(ShellboxContext((ShellSimMachineFactory(),)), command_timeout=None), "test"
    )
    ctx = Context(log=EventLog())
    env = await ShellboxEnvFactory(ShellboxContext((ShellSimMachineFactory(),)), machine_runtime(), 5, ctx.emit).create(
        requirements(image=None)
    )
    try:
        install_env(ctx, env)
        ctx.resource(resource, resource.fingerprint)
        ctx.handle(GradeCandidate, partial(grade, notify=ctx.emit), uses=(resource,))
        await ctx.emit(WriteFile(PurePosixPath("/workspace/task.json"), task.model_dump_json().encode()))
        await ctx.emit(WriteFile(PurePosixPath("/workspace/answer.py"), b"print(12)"))
        await ctx.emit(WriteFile(PurePosixPath("/elsewhere/answer.py"), b"print(12)"))
        settings = LoweringSettings(machine_runtime(), rollout_limits())
        tool = GradeTool("/workspace/task.json", ShellboxContext((ShellSimMachineFactory(),)), settings)
        result = await tool(ctx, {"reply": "12", "files": [path]})
        await ctx.drain()
    finally:
        await env.close()
    assert isinstance(result, ToolReply)
    if path.startswith("/elsewhere"):
        assert "pass a path relative to /workspace" in result.content
    else:
        assert json.loads(result.content)["reward"] == 1


async def test_solver_rollout_continues_after_iris_command_timeout(tmp_path: Path) -> None:
    image = f"fixture@sha256:{'0' * 64}"

    class LocalIrisFactory(IrisMachineFactory):
        async def create(self, spec: MachineSpec) -> IrisMachine:
            del spec
            return local_iris_machine(tmp_path, LocalController())

    requests: list[ModelRequest] = []
    replies = [
        ModelTurn(
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call-timeout",
                        "type": "function",
                        "function": {"name": "shell", "arguments": json.dumps({"command": "printf partial; sleep 30"})},
                    }
                ],
            },
            (),
            (),
            None,
            "tool_calls",
        ),
        ModelTurn(
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call-after",
                        "type": "function",
                        "function": {"name": "shell", "arguments": json.dumps({"command": "printf 12"})},
                    }
                ],
            },
            (),
            (),
            None,
            "tool_calls",
        ),
        ModelTurn({"role": "assistant", "content": "12"}, (), (), None, "stop"),
    ]

    async def model(request: ModelRequest) -> ModelTurn:
        requests.append(request)
        return replies[len(requests) - 1]

    task = arithmetic_task(
        environment_requirements=requirements(image=image, workdir=str(tmp_path)),
    )
    spec = rollout_spec(
        task,
        harness=CANDIDATE_REPLAY_HARNESS,
        machine=machine_runtime(),
        tool_turn_timeout=5,
        trace=TraceMode.MESSAGES,
    )
    engine = rollout_engine(
        ShellboxContext((LocalIrisFactory(controller_url="http://controller"),)), command_timeout=0.15
    )
    record = await engine.run_task(spec, model)

    assert record.rollout.failure is None
    assert (record.grade.status, record.grade.reward) == (Outcome.GRADED, 1.0)
    first_observation = json.loads(requests[1].messages[-1]["content"])
    second_observation = json.loads(requests[2].messages[-1]["content"])
    assert (first_observation["exit_code"], first_observation["reason"], first_observation["stdout"]) == (
        None,
        "timed_out",
        "partial",
    )
    assert (second_observation["exit_code"], second_observation["reason"], second_observation["stdout"]) == (
        0,
        "exited",
        "12",
    )


class _WorkspaceControlWorker(MemoryMachine):
    def __init__(self, status: int) -> None:
        super().__init__()
        self.status = status
        self.files["/workspace/input.txt"] = b"seed"

    @override
    async def run(self, command: Command) -> Result:
        if command.argv[0] == "mktemp":
            return Result(0, b"/tmp/.shellbox-workspace-test", b"", False, False, ExitReason.EXITED)
        if command.argv[0] == "rm":
            return Result(0, b"", b"", False, False, ExitReason.EXITED)
        assert command.argv[0] == "sh"
        assert command.cwd == "/workspace"
        assert self.files["/workspace/input.txt"] == b"seed"
        assert self.files[command.argv[1]] == b"cp input.txt output.txt"
        self.files["/workspace/output.txt"] = self.files["/workspace/input.txt"]
        return Result(self.status, b"", b"", False, False, ExitReason.EXITED)


class _WorkspaceControlEngine(Engine):
    def __init__(self, worker_status: int) -> None:
        self.worker_status = worker_status
        self.workers: list[_WorkspaceControlWorker] = []

    @override
    async def run_task(
        self,
        spec: TaskRolloutSpec,
        model: Model,
        *,
        rollout_id: str | None = None,
        workspace: WorkspaceHooks | None = None,
    ) -> GradedRollout:
        assert rollout_id is not None
        machine = _WorkspaceControlWorker(self.worker_status)
        self.workers.append(machine)
        if workspace is not None:
            await workspace.prepared(machine)
            await workspace.finished(machine)
        reward = float(machine.files.get("/workspace/output.txt") == b"seed")
        return GradedRollout(Rollout(rollout_id, (), "stop"), GradeResult(Outcome.GRADED, reward))


@pytest.mark.parametrize("oracle_exit_code", [0, 1])
async def test_workspace_controls_grade_a_fresh_reference_run_and_an_untouched_workspace(oracle_exit_code: int) -> None:
    task = arithmetic_task(
        environment_requirements=EnvironmentRequirements(working_directory="/workspace"),
        resources=ResourceGroups(
            worker=(inline_resource("workspace/input.txt", b"seed"),),
            oracle=(inline_resource("solution/oracle.sh", b"cp input.txt output.txt"),),
        ),
    )
    spec = rollout_spec(task, machine=machine_runtime())
    fresh = _WorkspaceControlEngine(oracle_exit_code)
    resource = GradingResource(FakeEngine(()), "config", fresh_engine=fresh)
    empty = Candidate("")
    oracle = await resource.grade(
        GradeCandidate(spec, empty, fresh_verifier=True, workspace_control=WorkspaceControl.ORACLE)
    )
    noop = await resource.grade(
        GradeCandidate(spec, empty, fresh_verifier=True, workspace_control=WorkspaceControl.NOOP)
    )
    assert len(fresh.workers) == 2
    assert noop.status is Outcome.GRADED and noop.reward == 0
    if oracle_exit_code:
        assert oracle.status is Outcome.INVALID_TASK
    else:
        assert oracle.status is Outcome.GRADED and oracle.reward == 1
        assert oracle.diagnostics["workspace_control"] == "workspace_oracle"
