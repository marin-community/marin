# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import asyncio
import io
import json
import socket
import uuid

import pytest
import zstandard
from fray.local_backend import LocalClient
from taskcompendium.evaluation.corpus import evaluation_cases
from taskcompendium.grading import grade_answer, grade_remote_judge_answer
from taskcompendium.grading_result import Outcome
from taskcompendium.models import (
    AssistantToolCalls,
    ConversationToolCall,
    ConversationTrace,
    GradingAttempt,
    TaskSpec,
    TextMessage,
)
from zephyr.context import ZephyrContext

from experiments.post_training.pivotrl import pipeline
from experiments.post_training.pivotrl.candidates import COMPONENTS, Family
from experiments.post_training.pivotrl.pipeline import SUMMARY_FILE, Targets, prepare, publish

GREP = {
    "type": "function",
    "name": "grep",
    "description": "Search files.",
    "parameters": {"type": "object", "properties": {"pattern": {"type": "string"}}, "required": ["pattern"]},
}
TERMINUS_REPLY = json.dumps(
    {"analysis": "a", "plan": "p", "commands": [{"keystrokes": "ls -la\n", "duration": 0.1}], "task_complete": False}
)


def function_call_row(prompt: str, *, items=None, action=None, parallel=True, **settings) -> dict:
    return {
        "responses_create_params": {
            "input": items or [{"role": "user", "content": prompt}],
            "tools": [GREP],
            "parallel_tool_calls": parallel,
            **settings,
        },
        "expected_action": action or {"type": "function_call", "name": "grep", "arguments": '{"pattern": "bug"}'},
        # Reconstruction candidate ids differ across components, so they never identify a repeated candidate.
        "pivot_reconstruction": {"candidate_id": uuid.uuid4().hex},
    }


def terminal_row(prompt: str, reply: str = TERMINUS_REPLY) -> dict:
    return {
        "responses_create_params": {"input": [{"role": "user", "content": prompt}]},
        "expected_answer": reply,
        "pivot_reconstruction": {"candidate_id": uuid.uuid4().hex},
    }


def write_component(root, path: str, rows: list[dict]) -> None:
    directory = root / path
    directory.mkdir(parents=True)
    with open(directory / "candidates-00000.jsonl.zst", "wb") as handle:
        with io.TextIOWrapper(zstandard.ZstdCompressor().stream_writer(handle), encoding="utf-8") as stream:
            stream.writelines(json.dumps(row) + "\n" for row in rows)


def component(family: Family) -> str:
    return next(item.path for item in COMPONENTS if item.family is family)


def published_tasks(root: str) -> dict[str | None, TaskSpec]:
    """Published tasks by the text of their first message."""
    return {case.task.context.events[0].content: case.task for case in evaluation_cases(root)}


TEACHER_REPLY = "I can help with that. Which file should I search?"


@pytest.fixture
def source(tmp_path):
    source = tmp_path / "source"
    write_component(source, component(Family.SWE), [function_call_row("swe-1"), function_call_row("shared")])
    # The Ultra copy of an SWE history is the same candidate, whatever teacher sampling it records; only the first
    # copy is kept.
    write_component(source, "ultra_blends/swe_pivot_len40k", [function_call_row("shared", temperature=0.6, top_p=0.95)])
    write_component(
        source,
        component(Family.TOOLCALL),
        [
            function_call_row(
                "tool-1",
                items=[
                    {"role": "system", "content": ""},
                    {"role": "user", "content": "Find the bug."},
                    {"type": "reasoning", "summary": []},
                    {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": ""}]},
                    {"type": "function_call", "call_id": "c1", "name": "grep", "arguments": '{"pattern": "a"}'},
                    {"type": "function_call_output", "call_id": "c1", "output": "no match"},
                ],
            )
        ],
    )
    write_component(
        source,
        component(Family.CONVERSATIONAL),
        [
            function_call_row("talk-1", parallel=False),
            function_call_row("talk-2", action={"type": "message", "content": TEACHER_REPLY}),
        ],
    )
    write_component(source, component(Family.TERMINAL), [terminal_row("term-1"), terminal_row("term-2", "not json")])
    return source


@pytest.fixture
def prepared(source, tmp_path):
    output = tmp_path / "prepared"
    return prepare(str(source), str(output), Targets.DETERMINISTIC), output


def publish_parts(prepared: str, output: str, families, judge_model: str | None = None) -> dict[Family, str]:
    client = LocalClient()
    try:
        with ZephyrContext(client=client, max_workers=1, chunk_storage_prefix=f"{output}/chunks") as context:
            return {family: publish(prepared, output, family, 0, 2, context, judge_model) for family in families}
    finally:
        client.shutdown()


def test_prepare_keeps_one_copy_of_each_gradable_candidate_and_counts_exclusions(prepared):
    summary, output = prepared
    assert summary.kept == {"swe_pivot": 2, "terminal_pivot": 1, "toolcall_pivot": 1, "conversational_pivot": 1}
    assert summary.duplicates["ultra_blends/swe_pivot_len40k"] == 1
    assert summary.message_targets[component(Family.CONVERSATIONAL)] == 1
    assert sum(summary.rejected[component(Family.TERMINAL)].values()) == 1
    assert json.loads((output / SUMMARY_FILE).read_text())["kept"] == summary.kept


def test_published_candidates_grade_the_teacher_action(prepared, tmp_path):
    _summary, output = prepared
    deterministic = (Family.SWE, Family.TERMINAL, Family.TOOLCALL, Family.CONVERSATIONAL)
    roots = publish_parts(str(output), str(tmp_path / "corpus"), deterministic)

    def grade(task: TaskSpec, reply) -> tuple[Outcome, float | None]:
        result = grade_answer(task, GradingAttempt(ConversationTrace(events=(*task.context.events, reply))))
        return result.status, result.reward

    grep = AssistantToolCalls(calls=(ConversationToolCall(call_id="x", name="grep", arguments={"pattern": "bug"}),))
    other = AssistantToolCalls(calls=(ConversationToolCall(call_id="x", name="grep", arguments={"pattern": "a b"}),))
    swe_tasks = published_tasks(roots[Family.SWE])
    assert swe_tasks.keys() == {"swe-1", "shared"}
    swe = swe_tasks["swe-1"]
    assert grade(swe, grep) == (Outcome.GRADED, 1.0)
    # A different argument value fails the SWE grader's primary NeMo argument match.
    assert grade(swe, other) == (Outcome.GRADED, 0.0)
    [tool] = published_tasks(roots[Family.TOOLCALL]).values()
    assert [type(event).__name__ for event in tool.context.events] == ["TextMessage", "AssistantToolCalls", "ToolResult"]
    assert grade(tool, grep) == (Outcome.GRADED, 1.0)
    [conversation] = published_tasks(roots[Family.CONVERSATIONAL]).values()
    assert conversation.answer_format.max_calls == 1
    [terminal] = published_tasks(roots[Family.TERMINAL]).values()
    assert grade(terminal, TextMessage(role="assistant", content=TERMINUS_REPLY)) == (Outcome.GRADED, 1.0)
    assert grade(terminal, TextMessage(role="assistant", content="ls -la")) == (Outcome.GRADED, 0.0)


def test_message_targets_are_judged_against_the_teacher_reply(source, tmp_path):
    output = tmp_path / "messages"
    summary = prepare(str(source), str(output), Targets.MESSAGES)
    assert summary.kept == {"toolcall_message": 0, "conversational_message": 1}
    roots = publish_parts(str(output), str(tmp_path / "corpus"), (Family.CONVERSATIONAL_MESSAGE,), "judge-model")
    [task] = published_tasks(roots[Family.CONVERSATIONAL_MESSAGE]).values()
    assert [function.name for function in task.final_tools] == ["grep"]

    def grade(reply) -> tuple[Outcome, float | None]:
        attempt = GradingAttempt(ConversationTrace(events=(*task.context.events, reply)))
        result = grade_remote_judge_answer(task, attempt, connection=None)
        return result.status, result.reward

    # The exact gate scores the teacher's own reply without a judge call; an empty reply never reaches the judge.
    assert grade(TextMessage(role="assistant", content=TEACHER_REPLY)) == (Outcome.GRADED, 1.0)
    assert grade(TextMessage(role="assistant", content="")) == (Outcome.GRADED, 0.0)


def test_a_pass_stops_when_a_server_stops_answering(monkeypatch):
    monkeypatch.setattr(pipeline, "SERVER_CHECK_INTERVAL", 0.01)
    monkeypatch.setattr(pipeline, "_answers", lambda url, key: url == "http://up")
    cancelled = asyncio.Event()

    async def endless_pass() -> None:
        try:
            await asyncio.sleep(3600)
        except asyncio.CancelledError:
            cancelled.set()
            raise

    async def finished_pass() -> None:
        await asyncio.sleep(0.05)

    servers = [("http://up", "k"), ("http://lost", "k")]
    assert asyncio.run(pipeline._run_while_answering(endless_pass(), servers)) is False
    assert cancelled.is_set()
    assert asyncio.run(pipeline._run_while_answering(finished_pass(), [("http://up", "k")])) is True


def test_a_slow_server_counts_as_answering_and_a_refused_one_does_not():
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        silent = f"http://127.0.0.1:{listener.getsockname()[1]}/v1"
        with socket.socket() as closed:
            closed.bind(("127.0.0.1", 0))
            refused = f"http://127.0.0.1:{closed.getsockname()[1]}/v1"
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(pipeline, "SERVER_CHECK_TIMEOUT", 0.2)
            assert pipeline._answers(silent, "k")
            assert not pipeline._answers(refused, "k")
