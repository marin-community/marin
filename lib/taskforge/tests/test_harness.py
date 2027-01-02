# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import errno
import json
import os
from contextlib import AsyncExitStack
from functools import partial
from pathlib import Path, PurePosixPath
from tarfile import AbsoluteLinkError, TarInfo
from typing import override

import httpx
import pytest
from lib.taskforge.tests.resources.iris_fakes import LocalController, local_iris_machine
from rolloutengine.engine import WorkspaceHooks
from rolloutengine.models import GradedRollout, Model, TaskRolloutSpec
from rolloutengine.test_support import arithmetic_task, machine_runtime, rollout_limits
from shellbox.backends.iris.machine import IrisMachineFactory
from shellbox.backends.shellsim.machine import ShellSimMachineFactory
from shellbox.context import ShellboxContext
from shellbox.machine import CommandSemantics
from taskcompendium.grader import verifyit_package
from taskcompendium.grading import grade_result
from taskcompendium.grading_result import GradeResult, Outcome
from taskcompendium.models import EnvironmentRequirements, GraderMachine, ResourceGroups, VerifyitGrader, verifyit_spec
from taskcompendium.runtime.resources import inline_resource, resource_bytes
from verifyit.modes.grade_ifeval import grade_ifeval_candidate
from verifyit.modes.grade_judge import grade_judge_candidate
from verifyit.spec import Constraint, IfevalSpec, JudgeField, JudgeSpec, NumericSpec, StdioSpec

from taskforge.effects.context import Context
from taskforge.effects.events import Resolved
from taskforge.effects.issues import ContextExceeded, Hold, OutputBudgetExhausted, Transient
from taskforge.effects.log import EventLog, JsonlSink
from taskforge.harness.loop import AgenticHarness
from taskforge.harness.protocol import (
    Returned,
    ReturnRequest,
    Stopped,
    StopReason,
    Submitted,
    Tool,
    ToolResult,
)
from taskforge.harness.tools.adversary import AdversaryReport, ReportTool
from taskforge.harness.tools.files import ReadFileTool, WriteFileTool
from taskforge.harness.tools.finish import FinishTool
from taskforge.harness.tools.grade import GradeFeedback, GradeTool
from taskforge.harness.tools.shell import ShellTool
from taskforge.harness.tools.submit import SubmissionDraft, SubmitTool
from taskforge.harness.tools.validate import ValidateRequest, ValidateTool
from taskforge.harness.tools.web import WebFetchTool, WebSearchTool
from taskforge.llm.policy import LLMPolicy
from taskforge.lowering import LoweringSettings, requirements, rollout_engine
from taskforge.model.controls import CONTROLS, Candidate, Control, ControlKind, RewardBand
from taskforge.model.llm import Completion, FinishReason, Message, Role, ToolCall, Usage
from taskforge.model.workpiece import Conversation, Submission
from taskforge.policy import GRADER_BASE_IMAGE
from taskforge.resources.env import (
    CommandResult,
    FakeCommand,
    FakeEnv,
    ReadFile,
    RunCommand,
    ShellboxEnv,
    ShellboxEnvFactory,
    WriteFile,
    read_file,
    run_command,
    write_file,
)
from taskforge.resources.grading import GradeCandidate, GradingResource, grade
from taskforge.resources.inference import FakeInference
from taskforge.resources.rollouts import Engine
from taskforge.resources.web import FakeWeb, ParallelWeb, WebFetch, WebSearch, fetch, search
from taskforge.stages.author import install_env

pytestmark = pytest.mark.asyncio


def accept(submission: Submission) -> tuple[str, ...]:
    return ()


def environment(ctx: Context) -> FakeEnv:
    task = arithmetic_task().model_dump_json().encode()
    scripts = {
        "task": FakeCommand(
            CommandResult(0, "task ready", "", 0.1, False), {PurePosixPath("/workspace/task.json"): task}
        ),
        "controls": FakeCommand(
            CommandResult(0, "controls ready", "", 0.1, False), {PurePosixPath("/workspace/controls.json"): b"[]"}
        ),
    }
    env = FakeEnv("image", scripts, ctx.emit)
    ctx.resource(env, env.fingerprint)
    ctx.handle(RunCommand, partial(run_command, notify=ctx.emit), uses=(env,))
    ctx.handle(ReadFile, partial(read_file, notify=ctx.emit), uses=(env,))
    ctx.handle(WriteFile, partial(write_file, notify=ctx.emit), uses=(env,))
    web = FakeWeb({"query": "s" * 10000}, {"https://example.org": "f" * 10000})
    ctx.resource(web, web.fingerprint)
    ctx.handle(WebSearch, partial(search, notify=ctx.emit), uses=(web,))
    ctx.handle(WebFetch, partial(fetch, notify=ctx.emit), uses=(web,))
    return env


def call(name: str, args: object, identity: str) -> Completion:
    return Completion("", (ToolCall(identity, name, json.dumps(args)),), reasoning="plan")


async def test_malformed_report_and_schema_errors_recover_with_replayable_history() -> None:
    malformed = '{"findings": '
    script = (
        Completion(
            "",
            (
                ToolCall("1", "report", malformed),
                ToolCall("2", "missing", "{}"),
                ToolCall("3", "report", '{"findings": "wrong"}'),
                ToolCall("4", "shell", '{"command": "must not execute", "timeout": "30"}'),
            ),
        ),
        call("report", {"findings": []}, "5"),
    )
    log = EventLog()
    ctx = Context(log=log)
    client = FakeInference(script)
    environment(ctx)
    result = await AgenticHarness(262144, LLMPolicy(), "continue", 20000).run(
        ctx, Conversation((), ()), client, {"shell": ShellTool(30, 120), "report": ReportTool(arithmetic_task())}
    )
    await ctx.drain()
    assert isinstance(result, Returned) and result.payload == AdversaryReport(())
    history = client.requests[1].conversation
    assert [m.tool_call_id for m in history if m.role == Role.TOOL] == ["1", "2", "3", "4"]
    assert all(isinstance(json.loads(call.arguments), dict) for message in history for call in message.tool_calls)
    assert malformed in json.loads(history[0].tool_calls[0].arguments).values()
    assert "call report again" in history[1].content and "failed validation" in history[3].content
    assert any(isinstance(record.event, Resolved) and record.event.value == script[0] for record in log.records)
    assert not any(isinstance(record.event, RunCommand) for record in log.records)


async def test_web_transport_and_replay_cache_http_results() -> None:
    requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json={"results": ["evidence"]})

    log = EventLog()
    async with httpx.AsyncClient(
        base_url="https://api.parallel.ai/v1", transport=httpx.MockTransport(handler)
    ) as client:
        web = ParallelWeb(client)
        ctx = Context(log=log)
        ctx.resource(web, web.fingerprint)
        ctx.handle(WebSearch, partial(search, notify=ctx.emit), uses=(web,))
        ctx.handle(WebFetch, partial(fetch, notify=ctx.emit), uses=(web,))
        assert json.loads(await ctx.emit(WebSearch("query"))) == {"results": ["evidence"]}
        await ctx.emit(WebFetch("https://example.org"))
        await ctx.drain()
        replay_web = FakeWeb({}, {}, identity=web.fingerprint().digest)
        replay = Context(log=EventLog(replay_from=log.records))
        replay.resource(replay_web, replay_web.fingerprint)
        replay.handle(WebSearch, partial(search, notify=replay.emit), uses=(replay_web,))
        assert json.loads(await replay.emit(WebSearch("query"))) == {"results": ["evidence"]}
        await replay.drain()
    assert [str(request.url) for request in requests] == [
        "https://api.parallel.ai/v1/search",
        "https://api.parallel.ai/v1/extract",
    ]
    assert json.loads(requests[0].content)["search_queries"] == ["query"]
    assert replay_web.requests == []


async def test_grade_uses_current_draft_and_report_snapshots_candidate_files() -> None:
    ctx = Context(log=EventLog())
    environment(ctx)
    settings = LoweringSettings(machine_runtime(), rollout_limits())
    grading = GradingResource(rollout_engine(ShellboxContext(), command_timeout=1), "fixture")
    ctx.resource(grading, grading.fingerprint)
    ctx.handle(GradeCandidate, partial(grade, notify=ctx.emit), uses=(grading,))
    tool = GradeTool("/workspace/task.json", ShellboxContext(), settings)
    await ctx.emit(RunCommand("task", 30))
    first = await tool(ctx, {"reply": "12"})
    changed = arithmetic_task(grader=verifyit_package(NumericSpec("7", tolerance_abs=0, tolerance_rel=0)).grader)
    await ctx.emit(WriteFile(PurePosixPath("/workspace/task.json"), changed.model_dump_json().encode()))
    second = await tool(ctx, {"reply": "12"})
    assert isinstance(first, ToolResult) and json.loads(first.content)["reward"] == 1
    assert isinstance(second, ToolResult) and json.loads(second.content)["reward"] == 0
    await ctx.emit(WriteFile(PurePosixPath("/workspace/answer"), b"candidate"))
    report = await ReportTool(arithmetic_task(environment_requirements=requirements(image=None)))(
        ctx,
        {
            "findings": [
                {
                    "claim": "false reject",
                    "candidate": {"reply": "12", "files": ["/workspace/answer"]},
                    "expected": {"status": "graded", "reward_max": 0},
                }
            ]
        },
    )
    await ctx.emit(WriteFile(PurePosixPath("/workspace/answer"), b"changed"))
    await ctx.drain()
    assert isinstance(report, ReturnRequest) and isinstance(report.payload, AdversaryReport)
    assert resource_bytes(report.payload.findings[0].candidate.files[0]) == b"candidate"


@pytest.mark.parametrize(
    "name,args,original",
    [
        ("web_search", {"query": "query"}, "s" * 10000),
        ("web_fetch", {"url": "https://example.org"}, "f" * 10000),
        ("unknown" * 100, {}, "Unknown tool: " + "unknown" * 100),
        ("shell", {"command": "task"}, None),
    ],
    ids=["search", "fetch", "unknown", "shell"],
)
async def test_tool_output_spill_slices_and_persisted_replay(
    tmp_path: Path, name: str, args: dict[str, object], original: str | None
) -> None:
    sink = JsonlSink(str(tmp_path / "outputs.jsonl"))
    ctx = Context(log=EventLog(sink=sink))
    env = environment(ctx)
    tools = {
        "shell": ShellTool(30, 120),
        "web_search": WebSearchTool(),
        "web_fetch": WebFetchTool(),
        "finish": FinishTool(),
    }
    harness, initial = AgenticHarness(1000, LLMPolicy(), "continue", 8), Conversation((), ())
    client = FakeInference((call(name, args, "../../escape"), call("finish", {"reason": "done"}, "done")))
    result = await harness.run(ctx, initial, client, tools)
    await ctx.drain()
    [(path, data)] = [(path, data) for path, data in env.files.items() if path.parent == PurePosixPath(".tool-output")]
    if original is None:
        assert json.loads(data)["stdout"] == "task ready"
        original = data.decode()
    assert data.decode() == original and ".." not in path.parts
    content = client.requests[1].conversation[-1].content
    assert content.startswith(original[:8] + "\n[Full output saved to ") and str(path) in content
    assert await ReadFileTool()(ctx, {"path": str(path), "offset": 8, "limit": 20}) == ToolResult(original[8:28])
    await ctx.drain()
    replay = Context(log=EventLog(replay_from=await sink.read()))
    replay_env, replay_client = environment(replay), FakeInference(())
    assert await harness.run(replay, initial, replay_client, tools) == result
    await replay.drain()
    assert not replay_client.requests and replay_env.files == env.files


@pytest.mark.parametrize("write", [False, True])
@pytest.mark.parametrize(
    "failure",
    [
        FileNotFoundError(2, "missing", "/bad"),
        IsADirectoryError(21, "directory", "/bad"),
        NotADirectoryError(20, "parent", "/bad"),
        AbsoluteLinkError(TarInfo("/bad")),
    ],
)
async def test_file_path_errors_return_feedback(write: bool, failure: Exception) -> None:
    ctx = Context(log=EventLog())

    async def fail(event: ReadFile | WriteFile) -> bytes:
        raise failure

    ctx.handle(ReadFile, fail)
    ctx.handle(WriteFile, fail)
    tool = WriteFileTool() if write else ReadFileTool()
    result = await tool(ctx, {"path": "/bad", "content": "data"} if write else {"path": "/bad"})
    await ctx.drain()
    assert isinstance(result, ToolResult) and "/bad" in result.content


async def test_grade_reports_a_missing_draft_but_propagates_grading_infrastructure_errors() -> None:
    class Unreachable(Engine):
        @override
        async def run_task(
            self,
            spec: TaskRolloutSpec,
            model: Model,
            *,
            rollout_id: str | None = None,
            workspace: WorkspaceHooks | None = None,
        ) -> GradedRollout:
            raise ConnectionError("iris controller unreachable")

    ctx = Context(log=EventLog())
    environment(ctx)
    grading = GradingResource(Unreachable(), "fixture")
    ctx.resource(grading, grading.fingerprint)
    ctx.handle(GradeCandidate, partial(grade, notify=ctx.emit), uses=(grading,))
    tool = GradeTool("/workspace/task.json", ShellboxContext(), LoweringSettings(machine_runtime(), rollout_limits()))
    missing = await tool(ctx, {"reply": "12"})
    assert isinstance(missing, ToolResult) and "/workspace/task.json" in missing.content
    await ctx.emit(RunCommand("task", 30))
    with pytest.raises(ConnectionError, match="unreachable"):
        await tool(ctx, {"reply": "12"})


# Review 2026-11-20 (follow-up 1): the grading machine's output limit escaped the grade tool, and validation
# credited the adversary with an exhausted search that reported nothing.
async def test_grading_machine_exhaustion_is_grade_tool_feedback_and_the_session_continues() -> None:
    ctx = Context(log=EventLog())
    environment(ctx)

    async def output_limited(event: GradeCandidate) -> GradeResult:
        raise OutputBudgetExhausted("output budget exhausted")

    ctx.handle(GradeCandidate, output_limited)
    tools = {
        "grade": GradeTool(
            "/workspace/task.json",
            ShellboxContext(),
            LoweringSettings(machine_runtime(), rollout_limits()),
        ),
        "shell": ShellTool(30, 120),
        "finish": FinishTool(),
    }
    script = (
        call("shell", {"command": "task"}, "1"),
        call("grade", {"reply": "12"}, "2"),
        call("finish", {"reason": "done"}, "3"),
    )
    client = FakeInference(script)
    result = await AgenticHarness(1000, LLMPolicy(), "continue", 20000).run(ctx, Conversation((), ()), client, tools)
    await ctx.drain()
    assert isinstance(result, Stopped) and result.reason is StopReason.FINISHED
    assert client.requests[2].conversation[-1].content.startswith("Grading this candidate failed and produced no grade")


@pytest.mark.parametrize("recovers", (True, False))
@pytest.mark.parametrize(
    ("different_replies", "feedback"),
    ((False, GradeFeedback.VERDICTS), (True, GradeFeedback.VERDICTS), (True, GradeFeedback.DRAFT)),
)
async def test_repeated_unchanged_grades_prompt_repair_or_stop(
    recovers: bool, different_replies: bool, feedback: GradeFeedback
) -> None:
    ctx = Context(log=EventLog())
    environment(ctx)
    tools = {
        "grade": GradeTool(
            "/workspace/task.json",
            ShellboxContext(),
            LoweringSettings(machine_runtime(), rollout_limits()),
            feedback=feedback,
        ),
        "shell": ShellTool(30, 120),
        "finish": FinishTool(),
    }
    repeated = tuple(
        call("grade", {"reply": str(index) if different_replies else "12"}, str(index)) for index in range(6)
    )
    if recovers:
        # An intervening edit gives the author a new opportunity to grade.
        repeated = (
            *repeated[:3],
            call("shell", {"command": "task"}, "edit"),
            *repeated[3:],
            call("finish", {"reason": "done"}, "finish"),
        )

    async def checked_grade(_: GradeCandidate) -> GradeResult:
        return GradeResult(Outcome.GRADED, 1.0)

    ctx.handle(GradeCandidate, checked_grade)
    client = FakeInference(repeated)
    result = await AgenticHarness(10000, LLMPolicy(), "continue", 20000).run(ctx, Conversation((), ()), client, tools)
    await ctx.drain()

    assert isinstance(result, Stopped)
    assert client.requests[3].conversation[-2].role is Role.TOOL
    assert client.requests[3].conversation[-1].role is Role.USER
    assert result.reason is (StopReason.FINISHED if recovers else StopReason.DEGENERATE_OUTPUT)


@pytest.mark.parametrize("recovers", (False, True))
async def test_draft_exact_regrade_warns_once_and_allows_a_new_candidate(recovers: bool) -> None:
    ctx = Context(log=EventLog())
    environment(ctx)
    await ctx.emit(RunCommand("task", 30))
    settings = LoweringSettings(machine_runtime(), rollout_limits())
    tools = {
        "grade": GradeTool("/workspace/task.json", ShellboxContext(), settings, feedback=GradeFeedback.DRAFT),
        "finish": FinishTool(),
    }

    async def checked_grade(_: GradeCandidate) -> GradeResult:
        return GradeResult(Outcome.GRADED, 0.0)

    ctx.handle(GradeCandidate, checked_grade)
    client = FakeInference(
        (
            call("grade", {"reply": "11"}, "first"),
            call("grade", {"reply": "11"}, "repeat"),
            call("grade", {"reply": "12" if recovers else "11"}, "next"),
            call("finish", {"reason": "done"}, "finish"),
        )
    )
    result = await AgenticHarness(10000, LLMPolicy(), "continue", 20000).run(ctx, Conversation((), ()), client, tools)
    await ctx.drain()

    assert isinstance(result, Stopped)
    assert client.requests[2].conversation[-1].role is Role.USER
    assert result.reason is (StopReason.FINISHED if recovers else StopReason.DEGENERATE_OUTPUT)
    assert len(client.requests) == (4 if recovers else 3)


@pytest.mark.parametrize("exit_tool", ["submit", "report"])
async def test_repeated_grade_feedback_names_the_available_exit_tool(exit_tool: str) -> None:
    ctx = Context(log=EventLog())
    environment(ctx)
    settings = LoweringSettings(machine_runtime(), rollout_limits())
    tools: dict[str, Tool[object]] = {
        "grade": GradeTool("/workspace/task.json", ShellboxContext(), settings),
        "finish": FinishTool(),
    }
    if exit_tool == "submit":
        tools["submit"] = SubmitTool(SubmissionDraft("/workspace/task.json", "/workspace/controls.json", accept))
    else:
        tools["report"] = ReportTool(arithmetic_task())
    await ctx.emit(RunCommand("task", 30))

    async def grade_reply(_: GradeCandidate) -> GradeResult:
        return GradeResult(Outcome.GRADED, 1.0)

    ctx.handle(GradeCandidate, grade_reply)
    repeated = tuple(call("grade", {"reply": "12"}, str(index)) for index in range(3))
    client = FakeInference((*repeated, call("finish", {"reason": "done"}, "finish")))
    result = await AgenticHarness(10000, LLMPolicy(), "continue", 20000).run(ctx, Conversation((), ()), client, tools)
    await ctx.drain()

    assert isinstance(result, Stopped) and result.reason is StopReason.FINISHED
    feedback = client.requests[3].conversation[-1].content
    assert exit_tool in feedback.replace(".", "").split()


@pytest.mark.parametrize("final_action", ("report", "grade", "context"))
async def test_repeating_adversary_gets_one_report_turn_without_more_grading(final_action: str) -> None:
    ctx = Context(log=EventLog())
    environment(ctx)
    await ctx.emit(RunCommand("task", 30))
    settings = LoweringSettings(machine_runtime(), rollout_limits())
    tools = {
        "grade": GradeTool("/workspace/task.json", ShellboxContext(), settings),
        "report": ReportTool(arithmetic_task()),
    }
    graded_replies = []

    async def checked_grade(event: GradeCandidate) -> GradeResult:
        graded_replies.append(event.candidate.reply)
        return GradeResult(Outcome.GRADED, 0.0)

    ctx.handle(GradeCandidate, checked_grade)
    repeated = tuple(call("grade", {"reply": "12"}, str(index)) for index in range(6))
    claim = {
        "claim": "The correct sum receives zero.",
        "candidate": {"reply": "12"},
        "expected": {"status": "graded", "reward_max": 0.0},
    }
    final = {
        "report": call("report", {"findings": [claim]}, "report"),
        "grade": call("grade", {"reply": "11"}, "unexpected-grade"),
        "context": ContextExceeded("no room for the final report"),
    }[final_action]
    client = FakeInference((*repeated, final))
    result = await AgenticHarness(10000, LLMPolicy(), "continue", 20000).run(ctx, Conversation((), ()), client, tools)
    await ctx.drain()

    assert graded_replies == ["12"]
    assert len(client.requests) == len(repeated) + 1
    assert [tool.name for tool in client.requests[-1].tools] == ["report"]
    assert client.requests[-1].require_tool_call
    if final_action == "report":
        assert isinstance(result, Returned) and isinstance(result.payload, AdversaryReport)
        assert result.payload.findings[0].candidate.reply == "12"
        assert result.payload.findings[0].expected.reward_max == 0.0
    else:
        assert isinstance(result, Stopped) and result.reason is StopReason.DEGENERATE_OUTPUT


@pytest.mark.parametrize(("reward", "check_errors"), ((1.0, ()), (1.0, ("invalid controls",)), (0.0, ())))
async def test_repeating_author_can_submit_a_full_credit_draft_once(
    reward: float, check_errors: tuple[str, ...]
) -> None:
    ctx = Context(log=EventLog())
    environment(ctx)
    await ctx.emit(RunCommand("task", 30))
    await ctx.emit(RunCommand("controls", 30))
    settings = LoweringSettings(machine_runtime(), rollout_limits())
    gate_calls = []

    async def checked_grade(_: GradeCandidate) -> GradeResult:
        return GradeResult(Outcome.GRADED, reward)

    def check(submission: Submission) -> tuple[str, ...]:
        gate_calls.append(submission)
        return check_errors

    tools = {
        "grade": GradeTool("/workspace/task.json", ShellboxContext(), settings, feedback=GradeFeedback.DRAFT),
        "submit": SubmitTool(SubmissionDraft("/workspace/task.json", "/workspace/controls.json", check)),
    }
    ctx.handle(GradeCandidate, checked_grade)
    repeated = tuple(call("grade", {"reply": "12"}, str(index)) for index in range(3))
    client = FakeInference((*repeated, call("submit", {"notes": "Checked arithmetic"}, "submit")))
    result = await AgenticHarness(10000, LLMPolicy(), "continue", 20000).run(ctx, Conversation((), ()), client, tools)
    await ctx.drain()

    if reward == 1:
        assert len(gate_calls) == 1
        assert len(client.requests) == 4
        assert [tool.name for tool in client.requests[-1].tools] == ["submit"]
        assert client.requests[-1].require_tool_call
    else:
        assert not gate_calls and len(client.requests) == 3
    if reward == 1 and not check_errors:
        assert isinstance(result, Submitted) and result.submission == gate_calls[0]
    else:
        assert isinstance(result, Stopped) and result.reason is StopReason.DEGENERATE_OUTPUT


async def test_equivalent_full_credit_replies_do_not_reset_grade_feedback() -> None:
    ctx = Context(log=EventLog())
    environment(ctx)
    tools = {
        "grade": GradeTool(
            "/workspace/task.json", ShellboxContext(), LoweringSettings(machine_runtime(), rollout_limits())
        ),
        "shell": ShellTool(30, 120),
    }
    batches = tuple(
        Completion(
            "",
            (
                *call("grade", {"reply": "12" + " " * index}, f"grade-{index}").tool_calls,
                *call("shell", {"command": "controls"}, f"shell-{index}").tool_calls,
            ),
        )
        for index in range(6)
    )

    async def checked_grade(event: GradeCandidate) -> GradeResult:
        return GradeResult(Outcome.GRADED, float(event.candidate.reply.strip() == "12"))

    ctx.handle(GradeCandidate, checked_grade)
    client = FakeInference((call("shell", {"command": "task"}, "create-draft"), *batches))
    result = await AgenticHarness(10000, LLMPolicy(), "continue", 20000).run(ctx, Conversation((), ()), client, tools)
    await ctx.drain()

    assert isinstance(result, Stopped)
    assert result.reason is StopReason.DEGENERATE_OUTPUT
    assert client.requests[4].conversation[-1].role is Role.USER
    assert len(client.requests) == 7


async def test_grade_holds_when_the_host_cannot_lower_a_valid_draft() -> None:
    ctx = Context(log=EventLog())
    environment(ctx)
    container = arithmetic_task().model_copy(
        update={
            "environment_requirements": EnvironmentRequirements(
                docker_image=GRADER_BASE_IMAGE, command_semantics=CommandSemantics.LINUX_PROCESS, capabilities=("shell",)
            )
        }
    )
    await ctx.emit(WriteFile(PurePosixPath("/workspace/task.json"), container.model_dump_json().encode()))
    tool = GradeTool("/workspace/task.json", ShellboxContext(), LoweringSettings(machine_runtime(), rollout_limits()))
    with pytest.raises(Hold):
        await tool(ctx, {"reply": "12"})
    await ctx.drain()


@pytest.mark.parametrize("fails", [False, True])
async def test_empty_turns_nudge_until_finish_or_three_consecutive_failures(fails: bool) -> None:
    script = (Completion("first"), Completion(""), Completion("second"), Completion(""), Completion(""))
    client = FakeInference((*script, Completion("") if fails else call("finish", {"reason": "done"}, "finish")))
    ctx = Context(log=EventLog())
    harness = AgenticHarness(262144, LLMPolicy(), "use tools", 20000)
    if fails:
        with pytest.raises(Hold, match="provider returned 3 empty completions"):
            await harness.run(ctx, Conversation((), ()), client, {"finish": FinishTool()})
    else:
        result = await harness.run(ctx, Conversation((), ()), client, {"finish": FinishTool()})
        assert isinstance(result, Stopped) and result.reason == StopReason.FINISHED
    await ctx.drain()
    assert len(client.requests) == 6
    assert all(request.messages[-1] == Message(Role.USER, "use tools") for request in client.requests[1:])


@pytest.mark.parametrize("recovers", [True, False])
async def test_reasoning_only_length_retries_unchanged_conversation_and_replays(tmp_path: Path, recovers: bool) -> None:
    failed = Completion(
        "",
        finish_reason=FinishReason.LENGTH,
        usage=Usage(prompt_tokens=48461, completion_tokens=565939, reasoning_tokens=565939),
        reasoning="repeated reasoning",
    )
    client = FakeInference((failed, call("finish", {"reason": "done"}, "finish") if recovers else failed))
    sink = JsonlSink(str(tmp_path / "session.jsonl"))
    ctx = Context(log=EventLog(sink=sink))
    initial = Conversation((Message(Role.USER, "build"),), ())
    harness = AgenticHarness(262144, LLMPolicy(), "use tools", 20000)
    tools = {"finish": FinishTool()}
    result = await harness.run(ctx, initial, client, tools)
    await ctx.drain()
    assert isinstance(result, Stopped)
    assert result.reason == (StopReason.FINISHED if recovers else StopReason.DEGENERATE_OUTPUT)
    assert len(client.requests) == 2
    assert client.requests[0].conversation == client.requests[1].conversation == initial.messages
    assert all(message.reasoning != failed.reasoning for message in result.session.messages)
    if not recovers:
        assert result.detail == "565939 reasoning tokens, finish=length"
        assert result.session.messages == initial.messages
    records = await sink.read()
    assert any(isinstance(record.event, Resolved) and record.event.value == failed for record in records)
    replay = Context(log=EventLog(replay_from=records))
    replay_client = FakeInference(())
    assert await harness.run(replay, initial, replay_client, tools) == result
    await replay.drain()
    assert replay_client.requests == []


@pytest.mark.parametrize("name", ["grade", "submit", "validate"])
async def test_candidate_files_without_task_machine_return_feedback(name: str) -> None:
    ctx = Context(log=EventLog())
    environment(ctx)
    await ctx.emit(RunCommand("task", 30))
    candidate = Candidate("12", (inline_resource("workspace/answer", b"12"),))
    controls = (Control(candidate, RewardBand(Outcome.GRADED, reward_min=1), ControlKind.POSITIVE),)
    await ctx.emit(WriteFile(PurePosixPath("/workspace/controls.json"), CONTROLS.dump_json(controls)))
    await ctx.emit(WriteFile(PurePosixPath("/workspace/answer"), b"12"))
    settings = LoweringSettings(machine_runtime(), rollout_limits())
    draft = SubmissionDraft("/workspace/task.json", "/workspace/controls.json", accept)
    tools: dict[str, Tool[object]] = {
        "grade": GradeTool("/workspace/task.json", ShellboxContext(), settings),
        "submit": SubmitTool(draft),
        "validate": ValidateTool(draft),
    }
    args: dict[str, dict[str, object]] = {
        "grade": {"reply": "12", "files": ["/workspace/answer"]},
        "submit": {},
        "validate": {},
    }
    # No grading executor: malformed author data must never reach the executor backstop.
    result = await tools[name](ctx, args[name])
    await ctx.drain()
    assert isinstance(result, ToolResult) and "Candidate files require a task machine" in result.content


@pytest.mark.parametrize("overflow", ["provider", "prompt", "reply", "tool"])
async def test_context_exit_counts_retained_turns_and_only_appended_tokens(overflow: str) -> None:
    initial = Conversation((Message(Role.ASSISTANT, "earlier"),), ())
    first = Completion(
        "", call("shell", {"command": "task"}, "1").tool_calls, usage=Usage(prompt_tokens=200000, cached_tokens=199000)
    )
    second = (
        ContextExceeded("requested 383788 tokens")
        if overflow == "provider"
        else Completion(
            "answer" if overflow == "reply" else "",
            () if overflow == "reply" else call("shell", {"command": "task"}, "2").tool_calls,
            finish_reason=FinishReason.LENGTH,
            usage=Usage(
                prompt_tokens=262144 if overflow == "prompt" else 262143,
                completion_tokens=1 if overflow == "reply" else 0,
            ),
        )
    )
    ctx = Context(log=EventLog())
    environment(ctx)
    client = FakeInference((first, second))
    result = await AgenticHarness(262144, LLMPolicy(), "continue", 20000).run(
        ctx, initial, client, {"shell": ShellTool(30, 120)}
    )
    await ctx.drain()
    assert isinstance(result, Stopped) and result.reason == StopReason.CONTEXT_LIMIT
    assert result.turns == 3 and len(client.requests) == 2
    assert result.session.messages[-1].tool_call_id == {"provider": "1", "reply": None}.get(overflow, "2")
    if overflow == "provider":
        assert "requested 383788 tokens" in result.summary
        assert result.session.messages == client.requests[-1].conversation


async def test_adversary_report_requires_claim_evidence_and_uses_bound_task() -> None:
    ctx = Context(log=EventLog())
    environment(ctx)
    task = arithmetic_task()
    tool = ReportTool(task)
    commentary = await tool(ctx, {"findings": ["No grading defect found"]})
    assert isinstance(commentary, ToolResult)
    claim = {
        "claim": "wrong answer accepted",
        "candidate": {"reply": "9"},
        "expected": {"status": "graded", "reward_min": 1},
    }
    report = await tool(ctx, {"findings": [claim]})
    assert isinstance(report, ReturnRequest) and isinstance(report.payload, AdversaryReport)
    finding = report.payload.findings[0]
    assert finding.claim == "wrong answer accepted" and finding.candidate.reply == "9"
    assert finding.expected.met_by(GradeResult(Outcome.GRADED, 1))
    assert not finding.expected.met_by(GradeResult(Outcome.GRADED, 0))
    # The adversary can edit its scratch task file, but cannot change the bound task's machine requirement.
    edited = arithmetic_task(environment_requirements=requirements(image=None))
    await ctx.emit(WriteFile(PurePosixPath("/workspace/task.json"), edited.model_dump_json().encode()))
    await ctx.emit(WriteFile(PurePosixPath("/workspace/answer"), b"9"))
    rejected = await tool(ctx, {"findings": [{**claim, "candidate": {"reply": "9", "files": ["/workspace/answer"]}}]})
    empty = await tool(ctx, {"findings": []})
    await ctx.drain()
    assert isinstance(rejected, ToolResult) and "Candidate files require a task machine" in rejected.content
    assert isinstance(empty, ReturnRequest) and isinstance(empty.payload, AdversaryReport)
    assert empty.payload.findings == ()


async def test_malformed_grader_checks_return_feedback_and_corrected_checks_are_reported() -> None:
    ctx = Context(log=EventLog())
    environment(ctx)
    await ctx.emit(RunCommand("task", 30))

    async def invalid_checks(event: GradeCandidate) -> GradeResult:
        return GradeResult(Outcome.GRADED, 1, detail={"checks": {"A": False}})

    ctx.handle(GradeCandidate, invalid_checks)
    settings = LoweringSettings(machine_runtime(), rollout_limits())
    tool = GradeTool("/workspace/task.json", ShellboxContext(), settings)
    result = await tool(ctx, {"reply": "12"})
    assert isinstance(result, ToolResult) and "checks must be a list of" in result.content
    assert "name" in result.content and "passed" in result.content and "weight" in result.content

    async def valid_checks(event: GradeCandidate) -> GradeResult:
        return GradeResult(Outcome.GRADED, 0, detail={"checks": [{"name": "A", "passed": False, "weight": 1}]})

    ctx.handle(GradeCandidate, valid_checks)
    corrected = await tool(ctx, {"reply": "9"})
    await ctx.drain()
    assert isinstance(corrected, ToolResult)
    assert json.loads(corrected.content)["grader_checks"] == [{"name": "A", "passed": False, "weight": 1}]


async def test_grade_tool_explains_a_missing_ifeval_parameter_and_regrades_the_fix() -> None:
    ctx = Context(log=EventLog())
    environment(ctx)
    await ctx.emit(RunCommand("task", 30))
    path = PurePosixPath("/workspace/task.json")
    draft = IfevalSpec((Constraint("count:lowercase_counting"), Constraint("punctuation:no_comma")))
    fixed = IfevalSpec((Constraint("count:lowercase_counting", {"N": 2}), Constraint("punctuation:no_comma")))
    task = arithmetic_task(grader=verifyit_package(draft).grader)
    await ctx.emit(WriteFile(path, task.model_dump_json().encode()))

    async def grade_reply(event: GradeCandidate) -> GradeResult:
        grader = event.spec.task.grader
        assert isinstance(grader, VerifyitGrader)
        spec = verifyit_spec(grader)
        assert isinstance(spec, IfevalSpec)
        return grade_result(spec, grade_ifeval_candidate(spec, event.candidate.reply))

    ctx.handle(GradeCandidate, grade_reply)
    settings = LoweringSettings(machine_runtime(), rollout_limits())
    tool = GradeTool(str(path), ShellboxContext(), settings, feedback=GradeFeedback.DRAFT)
    wrong = await tool(ctx, {"reply": "clear reply"})
    adversary_tool = GradeTool(str(path), ShellboxContext(), settings)
    blind = await adversary_tool(ctx, {"reply": "clear reply"})
    corrected = task.model_copy(update={"grader": verifyit_package(fixed).grader})
    await ctx.emit(WriteFile(path, corrected.model_dump_json().encode()))
    correct = await tool(ctx, {"reply": "clear reply"})
    await ctx.drain()

    assert isinstance(blind, ToolResult)
    assert json.loads(blind.content)["constraint_verdicts"][0] == {"name": "count:lowercase_counting", "passed": False}
    assert isinstance(wrong, ToolResult) and isinstance(correct, ToolResult)
    failed = json.loads(wrong.content)
    assert failed["reward"] == 0
    assert failed["constraint_verdicts"] == [
        {"name": "count:lowercase_counting", "passed": False, "detail": "missing N"},
        {"name": "punctuation:no_comma", "passed": True},
    ]
    passed = json.loads(correct.content)
    assert passed["reward"] == 1
    assert all(verdict["passed"] and "detail" not in verdict for verdict in passed["constraint_verdicts"])


async def test_stdio_failure_feedback_identifies_the_draft_error_without_leaking_private_case_data() -> None:
    ctx = Context(log=EventLog())
    environment(ctx)
    path = PurePosixPath("/workspace/task.json")
    placement = GraderMachine(environment=requirements(image=GRADER_BASE_IMAGE))
    spec = StdioSpec(command="python3 solution.py", submission_path="/app/solution.py")
    task = arithmetic_task(
        grader=verifyit_package(spec, placement=placement).grader,
        resources=ResourceGroups(
            verifier=(
                inline_resource("cases/input_1.txt", b"2 3\n"),
                inline_resource("cases/output_1.txt", b"5\n"),
            )
        ),
    )
    await ctx.emit(WriteFile(path, task.model_dump_json().encode()))

    async def grade_reply(event: GradeCandidate) -> GradeResult:
        return GradeResult(
            Outcome.GRADED,
            0,
            detail={
                "reason": "runtime_error",
                "stderr": "SyntaxError: test-only private value",
                "passed": 0,
                "total": 1,
                "first_failure": "test-only private case name",
            },
        )

    ctx.handle(GradeCandidate, grade_reply)
    settings = LoweringSettings(machine_runtime(), rollout_limits())
    machines = ShellboxContext((IrisMachineFactory(),))
    author = GradeTool(str(path), machines, settings, feedback=GradeFeedback.DRAFT)
    adversary = GradeTool(str(path), machines, settings)
    draft_grade = await author(ctx, {"reply": "print("})
    adversary_grade = await adversary(ctx, {"reply": "print("})
    await ctx.drain()

    assert isinstance(draft_grade, ToolResult) and isinstance(adversary_grade, ToolResult)
    draft_feedback = json.loads(draft_grade.content)
    assert draft_feedback.pop("stdio") == {
        "reason": "runtime_error",
        "exception": "SyntaxError",
        "submission_format": "Use raw source or one enclosing code fence with no surrounding prose.",
        "passed": 0,
        "total": 1,
    }
    assert draft_feedback == json.loads(adversary_grade.content)
    assert "test-only private" not in draft_grade.content


async def test_judge_draft_feedback_explains_missing_fields_without_revealing_answers() -> None:
    ctx = Context(log=EventLog())
    environment(ctx)
    path = PurePosixPath("/workspace/task.json")
    spec = JudgeSpec(
        rubric="checklist",
        question="Provide the total and its sign.",
        answer_fields=(
            JudgeField("total", expected="12"),
            JudgeField("sign", criterion="The total is above zero."),
        ),
    )
    task = arithmetic_task(grader=verifyit_package(spec).grader)
    await ctx.emit(WriteFile(path, task.model_dump_json().encode()))

    async def grade_reply(event: GradeCandidate) -> GradeResult:
        return grade_result(spec, grade_judge_candidate(spec, event.candidate.reply, runtime=None))

    ctx.handle(GradeCandidate, grade_reply)
    settings = LoweringSettings(machine_runtime(), rollout_limits(), judge_model="grade-test")
    machines = ShellboxContext()
    author = GradeTool(str(path), machines, settings, feedback=GradeFeedback.DRAFT)
    adversary = GradeTool(str(path), machines, settings)
    draft_grade = await author(ctx, {"reply": "12, positive"})
    adversary_grade = await adversary(ctx, {"reply": "12, positive"})
    wrong_total = await author(ctx, {"reply": '{"total": 11, "sign": "positive"}'})
    await ctx.drain()

    assert isinstance(draft_grade, ToolResult) and isinstance(adversary_grade, ToolResult)
    assert isinstance(wrong_total, ToolResult)
    feedback = json.loads(draft_grade.content)
    diagnostics = feedback.pop("judge")
    assert diagnostics["gate"] == "answer_fields"
    assert diagnostics["numeric_fields"] == ["total"]
    assert diagnostics["qualitative_fields"] == ["sign"]
    assert "JSON object" in diagnostics["submission_format"]
    assert "12" not in draft_grade.content and "above zero" not in draft_grade.content
    assert json.loads(adversary_grade.content) == feedback == json.loads(wrong_total.content)
    assert feedback["reward"] == 0


async def test_judge_draft_feedback_identifies_missed_checklist_criteria() -> None:
    ctx = Context(log=EventLog())
    environment(ctx)
    path = PurePosixPath("/workspace/task.json")
    spec = JudgeSpec(rubric="checklist", criteria=("States the total.", "Explains the addition."))
    task = arithmetic_task(grader=verifyit_package(spec).grader)
    await ctx.emit(WriteFile(path, task.model_dump_json().encode()))

    async def grade_reply(event: GradeCandidate) -> GradeResult:
        assert event.candidate.reply == "12"
        return GradeResult(
            Outcome.GRADED,
            0.5,
            detail={
                "criteria": [
                    {"criterion": spec.criteria[0], "passed": True},
                    {"criterion": spec.criteria[1], "passed": False, "reasoning": "Private judge rationale."},
                ],
            },
        )

    ctx.handle(GradeCandidate, grade_reply)
    settings = LoweringSettings(machine_runtime(), rollout_limits(), judge_model="grade-test")
    author = GradeTool(str(path), ShellboxContext(), settings, feedback=GradeFeedback.DRAFT)
    adversary = GradeTool(str(path), ShellboxContext(), settings)
    draft_grade = await author(ctx, {"reply": "12"})
    blind_grade = await adversary(ctx, {"reply": "12"})
    await ctx.drain()

    assert isinstance(draft_grade, ToolResult) and isinstance(blind_grade, ToolResult)
    draft_feedback = json.loads(draft_grade.content)
    assert draft_feedback.pop("judge") == {"failed_criteria": [2]}
    assert draft_feedback == json.loads(blind_grade.content)
    assert draft_feedback["reward"] == 0.5
    assert "Private judge rationale" not in draft_grade.content


def iris_env(ctx: Context, workdir: Path, controller: LocalController) -> ShellboxEnv:
    env = ShellboxEnv(local_iris_machine(workdir, controller), "image", ctx.emit, AsyncExitStack(), str(workdir))
    install_env(ctx, env)
    return env


# Review 2026-11-20: Iris reported ENOENT below a regular file and below a directory it cannot search, and
# (follow-up 1) archived a directory read and held the workpiece.
@pytest.mark.parametrize(
    "path,code",
    [
        ("grade.py", errno.ENOENT),
        ("present.txt/child", errno.ENOTDIR),
        ("locked/grade.py", errno.EACCES),
        ("tree", errno.EISDIR),
    ],
)
async def test_reading_a_refused_path_on_iris_is_tool_feedback_with_its_errno(
    tmp_path: Path, path: str, code: int
) -> None:
    if code == errno.EACCES and os.geteuid() == 0:
        pytest.skip("root searches every directory")
    (tmp_path / "present.txt").write_text("present")
    (tmp_path / "locked").mkdir(mode=0o600)
    (tmp_path / "tree" / "nested").mkdir(parents=True)
    ctx = Context(log=EventLog())
    iris_env(ctx, tmp_path, LocalController())
    try:
        result = await ReadFileTool()(ctx, {"path": path})
    finally:
        (tmp_path / "locked").chmod(0o700)
    await ctx.drain()
    assert result == ToolResult(f"File operation failed: [Errno {code}] {os.strerror(code)}: '{path}'")


async def test_missing_transfer_helper_holds_the_file_tool(tmp_path: Path) -> None:
    (tmp_path / "present.txt").write_text("present")
    ctx = Context(log=EventLog())
    iris_env(ctx, tmp_path, LocalController(prelude="wc() { echo 'wc: not found' >&2; return 127; }; "))
    with pytest.raises(Hold, match="wc: not found"):
        await ReadFileTool()(ctx, {"path": "present.txt"})
    await ctx.drain()


# Review 2026-11-20: a ShellSim symlink loop crashed the workpiece with a raw SimulationError.
async def test_reading_a_shellsim_symlink_loop_is_tool_feedback() -> None:
    ctx = Context(log=EventLog())
    requirements = EnvironmentRequirements(command_semantics=CommandSemantics.SHELL_SIMULATOR)
    env = await ShellboxEnvFactory(ShellboxContext((ShellSimMachineFactory(),)), machine_runtime(), 5, ctx.emit).create(
        requirements
    )
    install_env(ctx, env)
    try:
        await ctx.emit(RunCommand("ln -s /workspace/loop /workspace/loop", 5))
        result = await ReadFileTool()(ctx, {"path": "/workspace/loop"})
    finally:
        await env.close()
    await ctx.drain()
    loop = os.strerror(errno.ELOOP)
    assert result == ToolResult(f"File operation failed: [Errno {errno.ELOOP}] {loop}: '/workspace/loop'")


async def test_read_file_ranges_are_bytes_before_text_or_base64_decoding() -> None:
    ctx = Context(log=EventLog())
    environment(ctx)
    await ctx.emit(WriteFile(PurePosixPath("unicode"), "éXYZ".encode()))
    text = await ReadFileTool()(ctx, {"path": "unicode", "offset": 2, "limit": 2})
    binary = await ReadFileTool()(ctx, {"path": "unicode", "offset": 0, "limit": 2, "base64": True})
    await ctx.drain()
    assert text == ToolResult("XY")
    assert binary == ToolResult("w6k=")


@pytest.mark.parametrize("status", [401, 403, 404, 422, 429, 503])
async def test_web_rejections_distinguish_author_errors_from_service_errors(status: int) -> None:
    async with httpx.AsyncClient(
        base_url="https://api.parallel.ai/v1",
        transport=httpx.MockTransport(lambda _: httpx.Response(status, text="bad URL")),
    ) as http:
        web = ParallelWeb(http)
        if status in (401, 403):
            with pytest.raises(Hold):
                await web.fetch("bad")
        elif status in (429, 503):
            with pytest.raises(Transient):
                await web.fetch("bad")
        else:
            assert str(status) in await web.fetch("bad")


@pytest.mark.parametrize("name", ["submit", "validate"])
async def test_draft_gate_and_mixed_return_turn_preserve_all_replies_and_replay(tmp_path: Path, name: str) -> None:
    sink = JsonlSink(str(tmp_path / "draft.jsonl"))
    log = EventLog(sink=sink)
    ctx = Context(log=log)
    env = environment(ctx)
    await ctx.emit(RunCommand("task", 30))
    await ctx.emit(RunCommand("controls", 30))
    tool_type = SubmitTool if name == "submit" else ValidateTool
    rejected_draft = SubmissionDraft(
        "/workspace/task.json", "/workspace/controls.json", lambda _: ("Missing negative controls",)
    )
    rejected = await tool_type(rejected_draft)(ctx, {})
    assert rejected == ToolResult("Missing negative controls")
    mixed = Completion(
        "", (*call(name, {}, "a").tool_calls, *call("shell", {"command": "task", "timeout": 1000}, "b").tool_calls)
    )
    client = FakeInference((mixed, call(name, {}, "c")))
    draft = SubmissionDraft("/workspace/task.json", "/workspace/controls.json", accept)
    tools = {name: tool_type(draft), "shell": ShellTool(30, 120)}
    harness, initial = AgenticHarness(262144, LLMPolicy(), "continue", 20000), Conversation((), ())
    result = await harness.run(ctx, initial, client, tools)
    await ctx.drain()
    assert any(isinstance(record.event, RunCommand) and record.event.timeout == 120 for record in log.records)
    if name == "submit":
        assert isinstance(result, Submitted) and result.submission.task == arithmetic_task()
    else:
        assert isinstance(result, Returned) and isinstance(result.payload, ValidateRequest)
        assert result.payload.submission.task == arithmetic_task()
    replies = [message for message in client.requests[1].conversation if message.role == "tool"]
    assert [message.tool_call_id for message in replies] == ["a", "b"] and "called alone" in replies[0].content
    assert result.session.messages[-1].tool_calls[0].id == "c" and result.session.messages[-1].reasoning == "plan"
    replay = Context(log=EventLog(replay_from=await sink.read()))
    replay_env, replay_client = environment(replay), FakeInference(())
    await replay.emit(RunCommand("task", 30))
    await replay.emit(RunCommand("controls", 30))
    assert await harness.run(replay, initial, replay_client, tools) == result
    await replay.drain()
    assert not replay_client.requests and replay_env.files == env.files
