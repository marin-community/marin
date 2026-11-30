# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
from functools import partial
from pathlib import Path, PurePosixPath
from tarfile import AbsoluteLinkError, TarInfo

import httpx
import pytest
from rolloutengine.test_support import arithmetic_task, rollout_limits
from taskcompendium.grader import verifyit_package
from taskcompendium.grading_result import GradeResult, Outcome
from taskcompendium.models import CommandSemantics, EnvironmentRequirements
from taskcompendium.runtime.resources import inline_resource, resource_bytes
from verifyit.spec import NumericSpec

from taskforge.effects.context import Context
from taskforge.effects.issues import ContextExceeded, Hold, OutputBudgetExhausted, Transient
from taskforge.effects.log import EventLog, JsonlSink
from taskforge.harness.loop import AgenticHarness
from taskforge.harness.protocol import Returned, ReturnRequest, Stopped, StopReason, Submitted, Tool, ToolResult
from taskforge.harness.tools.adversary import AdversaryReport, ReportTool
from taskforge.harness.tools.grade import GradeTool
from taskforge.harness.tools.standard import (
    FinishTool,
    ReadFileTool,
    ShellTool,
    WebFetchTool,
    WebSearchTool,
    WriteFileTool,
)
from taskforge.harness.tools.submit import SubmitTool
from taskforge.llm.policy import LLMPolicy
from taskforge.lowering import GRADING_MACHINE, LoweringSettings, requirements, rollout_engine
from taskforge.models import (
    CONTROLS,
    Candidate,
    Completion,
    Control,
    ControlKind,
    Conversation,
    FinishReason,
    Message,
    RewardBand,
    Role,
    Submission,
    ToolCall,
    Usage,
)
from taskforge.policy import GRADER_BASE_IMAGE
from taskforge.resources.env import CommandResult, ReadFile, RunCommand, WriteFile, read_file, run_command, write_file
from taskforge.resources.grading import GradeCandidate, GradingResource, grade
from taskforge.resources.web import ParallelWeb, WebFetch, WebSearch, fetch, search
from taskforge.test_support import FakeCommand, FakeEnv, FakeInference, FakeWeb


def _accept(_submission: Submission) -> tuple[str, ...]:
    return ()


def _setup_env(ctx: Context) -> FakeEnv:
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


def _call(name: str, args: object, identity: str) -> Completion:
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
        _call("report", {"findings": []}, "5"),
    )
    log = EventLog()
    ctx = Context(log=log)
    client = FakeInference(script)
    _setup_env(ctx)
    result = await AgenticHarness(262144, LLMPolicy(), "continue", 20000).run(
        ctx, Conversation((), ()), client, {"shell": ShellTool(30, 120), "report": ReportTool(arithmetic_task())}
    )
    await ctx.drain()
    assert isinstance(result, Returned) and result.payload == AdversaryReport(())
    history = client.requests[1].conversation
    assert [m.tool_call_id for m in history if m.role == Role.TOOL] == ["1", "2", "3", "4"]
    assert all(isinstance(json.loads(c.arguments), dict) for m in history for c in m.tool_calls)
    assert malformed in json.loads(history[0].tool_calls[0].arguments).values()
    assert "call report again" in history[1].content and "failed validation" in history[3].content
    assert not any(isinstance(r.event, RunCommand) for r in log.records)


async def test_web_transport_caches_results_and_classifies_http_errors() -> None:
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
        replay_web = FakeWeb(identity=web.fingerprint().digest)
        replay = Context(log=EventLog(replay_from=log.records))
        replay.resource(replay_web, replay_web.fingerprint)
        replay.handle(WebSearch, partial(search, notify=replay.emit), uses=(replay_web,))
        assert json.loads(await replay.emit(WebSearch("query"))) == {"results": ["evidence"]}
        await replay.drain()
    assert [str(r.url) for r in requests] == ["https://api.parallel.ai/v1/search", "https://api.parallel.ai/v1/extract"]
    assert replay_web.requests == []

    for status, expected in ((401, Hold), (429, Transient), (503, Transient), (404, None)):
        async with httpx.AsyncClient(
            base_url="https://api.parallel.ai/v1",
            transport=httpx.MockTransport(lambda _r, s=status: httpx.Response(s, text="bad URL")),
        ) as http:
            web = ParallelWeb(http)
            if expected is not None:
                with pytest.raises(expected):
                    await web.fetch("bad")
            else:
                assert "404" in await web.fetch("bad")


async def test_grade_and_report_tools_snapshot_files_and_handle_errors() -> None:
    ctx = Context(log=EventLog())
    _setup_env(ctx)
    settings = LoweringSettings(GRADING_MACHINE, GRADING_MACHINE, rollout_limits())
    grading = GradingResource(rollout_engine({}, command_timeout=1), "fixture")
    ctx.resource(grading, grading.fingerprint)
    ctx.handle(GradeCandidate, partial(grade, notify=ctx.emit), uses=(grading,))
    tool = GradeTool("/workspace/task.json", {}, settings)
    missing = await tool(ctx, json.dumps({"reply": "12"}))
    assert isinstance(missing, ToolResult) and "/workspace/task.json" in missing.content
    await ctx.emit(RunCommand("task", 30))
    first = await tool(ctx, json.dumps({"reply": "12"}))
    changed = arithmetic_task(grader=verifyit_package(NumericSpec("7", tolerance_abs=0, tolerance_rel=0)).grader)
    await ctx.emit(WriteFile(PurePosixPath("/workspace/task.json"), changed.model_dump_json().encode()))
    second = await tool(ctx, json.dumps({"reply": "12"}))
    assert isinstance(first, ToolResult) and json.loads(first.content)["reward"] == 1
    assert isinstance(second, ToolResult) and json.loads(second.content)["reward"] == 0

    await ctx.emit(WriteFile(PurePosixPath("/workspace/answer"), b"candidate"))
    claim = {
        "claim": "false reject",
        "candidate": {"reply": "12", "files": ["/workspace/answer"]},
        "expected": {"status": "graded", "reward_max": 0},
    }
    report = await ReportTool(arithmetic_task(environment_requirements=requirements(image=None)))(
        ctx, json.dumps({"findings": [claim]})
    )
    await ctx.emit(WriteFile(PurePosixPath("/workspace/answer"), b"changed"))
    assert isinstance(report, ReturnRequest) and isinstance(report.payload, AdversaryReport)
    assert resource_bytes(report.payload.findings[0].candidate.files[0]) == b"candidate"

    # Output budget exhaustion, invalid checks, and un-lowerable drafts.
    async def output_limited(_event: GradeCandidate) -> GradeResult:
        raise OutputBudgetExhausted("output budget exhausted")

    ctx.handle(GradeCandidate, output_limited)
    out = await tool(ctx, json.dumps({"reply": "12"}))
    assert isinstance(out, ToolResult) and out.content.startswith("Grading this candidate failed")

    async def bad_checks(_event: GradeCandidate) -> GradeResult:
        return GradeResult(Outcome.GRADED, 1, detail={"checks": {"A": False}})

    ctx.handle(GradeCandidate, bad_checks)
    bad = await tool(ctx, json.dumps({"reply": "12"}))
    assert isinstance(bad, ToolResult) and "checks must be a list of" in bad.content

    container = arithmetic_task().model_copy(
        update={
            "environment_requirements": EnvironmentRequirements(
                docker_image=GRADER_BASE_IMAGE, command_semantics=CommandSemantics.LINUX_PROCESS, capabilities=("shell",)
            )
        }
    )
    await ctx.emit(WriteFile(PurePosixPath("/workspace/task.json"), container.model_dump_json().encode()))
    with pytest.raises(Hold, match="Unknown Shellbox factory"):
        await tool(ctx, json.dumps({"reply": "12"}))
    await ctx.drain()


@pytest.mark.parametrize(
    "name,args,original",
    [
        ("web_search", {"query": "query"}, "s" * 10000),
        ("unknown" * 100, {}, "Unknown tool: " + "unknown" * 100),
        ("shell", {"command": "task"}, None),
    ],
)
async def test_tool_output_spill_slices_and_persisted_replay(
    tmp_path: Path, name: str, args: dict[str, object], original: str | None
) -> None:
    sink = JsonlSink(str(tmp_path / "outputs.jsonl"))
    ctx = Context(log=EventLog(sink=sink))
    env = _setup_env(ctx)
    tools: dict[str, Tool[object]] = {
        "shell": ShellTool(30, 120),
        "web_search": WebSearchTool(),
        "web_fetch": WebFetchTool(),
        "finish": FinishTool(),
    }
    harness = AgenticHarness(1000, LLMPolicy(), "continue", 8)
    initial = Conversation((), ())
    client = FakeInference((_call(name, args, "../../escape"), _call("finish", {"reason": "done"}, "done")))
    result = await harness.run(ctx, initial, client, tools)
    await ctx.drain()
    [(path, data)] = [(p, d) for p, d in env.files.items() if p.parent == PurePosixPath(".tool-output")]
    original = data.decode() if original is None else original
    assert data.decode() == original and ".." not in path.parts
    assert await ReadFileTool()(ctx, json.dumps({"path": str(path), "offset": 8, "limit": 20})) == ToolResult(
        original[8:28]
    )
    await ctx.drain()
    replay = Context(log=EventLog(replay_from=await sink.read()))
    replay_env = _setup_env(replay)
    replay_client = FakeInference(())
    assert await harness.run(replay, initial, replay_client, tools) == result
    await replay.drain()
    assert not replay_client.requests and replay_env.files == env.files


async def test_file_tools_handle_byte_ranges_and_path_errors() -> None:
    ctx = Context(log=EventLog())
    _setup_env(ctx)
    await ctx.emit(WriteFile(PurePosixPath("unicode"), "éXYZ".encode()))
    assert await ReadFileTool()(ctx, json.dumps({"path": "unicode", "offset": 2, "limit": 2})) == ToolResult("XY")
    assert await ReadFileTool()(
        ctx, json.dumps({"path": "unicode", "offset": 0, "limit": 2, "base64": True})
    ) == ToolResult("w6k=")
    await ctx.drain()
    for failure in (FileNotFoundError(2, "missing", "/bad"), AbsoluteLinkError(TarInfo("/bad"))):
        err_ctx = Context(log=EventLog())

        async def fail(_event: ReadFile | WriteFile, err: Exception = failure) -> bytes:
            raise err

        err_ctx.handle(ReadFile, fail)
        err_ctx.handle(WriteFile, fail)
        res_r = await ReadFileTool()(err_ctx, json.dumps({"path": "/bad"}))
        res_w = await WriteFileTool()(err_ctx, json.dumps({"path": "/bad", "content": "data"}))
        await err_ctx.drain()
        assert isinstance(res_r, ToolResult) and "/bad" in res_r.content
        assert isinstance(res_w, ToolResult) and "/bad" in res_w.content


@pytest.mark.parametrize("fails", [False, True])
async def test_empty_turns_nudge_until_finish_or_hold(fails: bool) -> None:
    script = (Completion("first"), Completion(""), Completion("second"), Completion(""), Completion(""))
    client = FakeInference((*script, Completion("") if fails else _call("finish", {"reason": "done"}, "finish")))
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


@pytest.mark.parametrize("recovers", [True, False])
async def test_reasoning_only_length_retries_and_replays(tmp_path: Path, recovers: bool) -> None:
    failed = Completion(
        "",
        finish_reason=FinishReason.LENGTH,
        usage=Usage(prompt_tokens=48461, completion_tokens=565939, reasoning_tokens=565939),
        reasoning="loop",
    )
    client = FakeInference((failed, _call("finish", {"reason": "done"}, "finish") if recovers else failed))
    sink = JsonlSink(str(tmp_path / "session.jsonl"))
    ctx = Context(log=EventLog(sink=sink))
    initial = Conversation((Message(Role.USER, "build"),), ())
    harness = AgenticHarness(262144, LLMPolicy(), "use tools", 20000)
    tools: dict[str, Tool[object]] = {"finish": FinishTool()}
    result = await harness.run(ctx, initial, client, tools)
    await ctx.drain()
    assert isinstance(result, Stopped) and result.reason == (
        StopReason.FINISHED if recovers else StopReason.DEGENERATE_OUTPUT
    )
    assert client.requests[0].conversation == client.requests[1].conversation == initial.messages
    replay = Context(log=EventLog(replay_from=await sink.read()))
    replay_client = FakeInference(())
    assert await harness.run(replay, initial, replay_client, tools) == result
    await replay.drain()
    assert replay_client.requests == []


@pytest.mark.parametrize("overflow", ["provider", "prompt", "reply", "tool"])
async def test_context_exit_counts_retained_turns_and_appended_tokens(overflow: str) -> None:
    initial = Conversation((Message(Role.ASSISTANT, "earlier"),), ())
    first = Completion(
        "", _call("shell", {"command": "task"}, "1").tool_calls, usage=Usage(prompt_tokens=200000, cached_tokens=199000)
    )
    second = (
        ContextExceeded("requested 383788 tokens")
        if overflow == "provider"
        else Completion(
            "answer" if overflow == "reply" else "",
            () if overflow == "reply" else _call("shell", {"command": "task"}, "2").tool_calls,
            finish_reason=FinishReason.LENGTH,
            usage=Usage(
                prompt_tokens=262144 if overflow == "prompt" else 262143,
                completion_tokens=1 if overflow == "reply" else 0,
            ),
        )
    )
    ctx = Context(log=EventLog())
    _setup_env(ctx)
    result = await AgenticHarness(262144, LLMPolicy(), "continue", 20000).run(
        ctx, initial, FakeInference((first, second)), {"shell": ShellTool(30, 120)}
    )
    await ctx.drain()
    assert isinstance(result, Stopped) and result.reason == StopReason.CONTEXT_LIMIT and result.turns == 3


async def test_submit_gate_candidate_checks_and_mixed_return_turn(tmp_path: Path) -> None:
    # Check candidate-file rejection without a task machine in a separate context.
    check_ctx = Context(log=EventLog())
    _setup_env(check_ctx)
    await check_ctx.emit(RunCommand("task", 30))
    bad_controls = (
        Control(
            Candidate("12", (inline_resource("workspace/answer", b"12"),)),
            RewardBand(Outcome.GRADED, 1),
            ControlKind.POSITIVE,
        ),
    )
    await check_ctx.emit(WriteFile(PurePosixPath("/workspace/controls.json"), CONTROLS.dump_json(bad_controls)))
    await check_ctx.emit(WriteFile(PurePosixPath("/workspace/answer"), b"12"))
    settings = LoweringSettings(GRADING_MACHINE, GRADING_MACHINE, rollout_limits())
    for tool, args in (
        (GradeTool("/workspace/task.json", {}, settings), {"reply": "12", "files": ["/workspace/answer"]}),
        (SubmitTool(_accept, "/workspace/task.json", "/workspace/controls.json"), {}),
        (
            ReportTool(arithmetic_task()),
            {
                "findings": [
                    {
                        "claim": "bad",
                        "candidate": {"reply": "9", "files": ["/workspace/answer"]},
                        "expected": {"status": "graded", "reward_min": 1},
                    }
                ]
            },
        ),
    ):
        res = await tool(check_ctx, json.dumps(args))
        assert isinstance(res, ToolResult) and "Candidate files require a task machine" in res.content
    await check_ctx.drain()

    sink = JsonlSink(str(tmp_path / "draft.jsonl"))
    ctx = Context(log=EventLog(sink=sink))
    env = _setup_env(ctx)
    await ctx.emit(RunCommand("task", 30))
    await ctx.emit(RunCommand("controls", 30))
    assert await SubmitTool(
        lambda _: ("Missing negative controls",), "/workspace/task.json", "/workspace/controls.json"
    )(ctx, "{}") == ToolResult("Missing negative controls")
    mixed = Completion(
        "", (*_call("submit", {}, "a").tool_calls, *_call("shell", {"command": "task", "timeout": 1000}, "b").tool_calls)
    )
    client = FakeInference((mixed, _call("submit", {}, "c")))
    tools: dict[str, Tool[object]] = {
        "submit": SubmitTool(_accept, "/workspace/task.json", "/workspace/controls.json"),
        "shell": ShellTool(30, 120),
    }
    harness = AgenticHarness(262144, LLMPolicy(), "continue", 20000)
    initial = Conversation((), ())
    result = await harness.run(ctx, initial, client, tools)
    await ctx.drain()
    assert isinstance(result, Submitted) and result.submission.task == arithmetic_task()
    replies = [m for m in client.requests[1].conversation if m.role == Role.TOOL]
    assert [m.tool_call_id for m in replies] == ["a", "b"] and "called alone" in replies[0].content
    replay = Context(log=EventLog(replay_from=await sink.read()))
    replay_env = _setup_env(replay)
    replay_client = FakeInference(())
    await replay.emit(RunCommand("task", 30))
    await replay.emit(RunCommand("controls", 30))
    assert await harness.run(replay, initial, replay_client, tools) == result
    await replay.drain()
    assert not replay_client.requests and replay_env.files == env.files
