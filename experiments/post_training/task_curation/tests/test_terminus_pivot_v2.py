# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from shellbox.machine import CommandSemantics
from taskcompendium.models import (
    AnswerType,
    ConversationInput,
    EnvironmentRequirements,
    FinalAction,
    NoGrader,
    PlainText,
    ResourceGroups,
    Source,
    TaskSpec,
    TextMessage,
    format_conversation,
    judge_spec,
)
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import ImportFailureKind, ImportRejection, NormalizedTask, RawRow
from taskcompendium.runtime.resources import inline_resource, resource_bytes
from taskcompendium.submission import render_instruction
from verifyit.grade import GradingInfraError, Status
from verifyit.judge_contract import validated_judge_spec
from verifyit.modes.grade_judge import JudgeConnection, grade_judge_candidate

from experiments.post_training.task_curation.datasets import terminus_pivot_v2 as v2
from experiments.post_training.task_curation.datasets.terminus_action_judge import (
    HISTORY_CHAR_LIMIT,
    HISTORY_RESOURCE,
    TRUNCATION_MARKER,
    terminal_history,
)

CONTEXT = ConversionContext(
    inputs={},
    grader_environment=EnvironmentRequirements(
        command_semantics=CommandSemantics.LINUX_PROCESS,
        packages_lock="tests://fixtures/terminus-judge-packages.lock",
    ),
)
HISTORY = "New Terminal Output:\n\n$ cat /app/report.log\nline 1: ok\nline 2: FAILED checksum\n$ "
REFERENCE = {
    "analysis": "The checksum failed for record 2.",
    "plan": "Rerun the report.",
    "commands": [{"keystrokes": "python3 report.py\n", "duration": 1.0}],
    "task_complete": False,
}
ACTION_JSON = json.dumps(REFERENCE)
TOOL_REPLY = json.dumps({"type": "function_call", "name": "next_action", "arguments": ACTION_JSON})
PROSE_REPLY = "The report format looks correct."
JUDGE_HOST = "127.0.0.1"


def source_row(*history: TextMessage, reference=REFERENCE) -> RawRow:
    task = TaskSpec(
        id="terminal-pivot-fixture",
        source=Source(
            dataset="fixture/terminal-pivot", revision="fixture", row="tasks.parquet:0", importer_revision="fixture"
        ),
        context=ConversationInput(
            events=(TextMessage(role="user", content="Read /app/report.log and fix the pipeline."), *history)
        ),
        environment_requirements=EnvironmentRequirements(),
        answer_type=AnswerType.TEXT,
        answer_format=PlainText(),
        grader=NoGrader(reason="The fixture records the oracle action only."),
        resources=ResourceGroups(oracle=(inline_resource("solution/reference.json", json.dumps(reference).encode()),)),
    )
    serialized = task.model_dump_json()
    return RawRow(
        id=task.id,
        source=task.source,
        data={"task_spec": serialized, "task_sha256": hashlib.sha256(serialized.encode()).hexdigest()},
    )


@pytest.fixture
def converted_task() -> TaskSpec:
    result = v2.convert(source_row(TextMessage(role="user", content=HISTORY)), CONTEXT)
    assert isinstance(result, NormalizedTask), result
    return result.task


def test_conversion_advertises_one_final_action_contract(converted_task):
    assert converted_task.answer_type == AnswerType.NATIVE_ACTION
    assert converted_task.answer_format == FinalAction(require_call=False, max_calls=1)
    (tool,) = converted_task.final_tools
    assert tool.name == "next_action"
    assert tool.parameters["properties"]["commands"]["type"] == "array"
    assert render_instruction(converted_task) == format_conversation(converted_task.context.events)


def test_conversion_carries_reference_and_version_into_the_judge_task(converted_task):
    spec = judge_spec(converted_task.grader)
    assert spec is not None
    assert spec.label_scores == {"PASS": 1.0, "FAIL": 0.0}
    assert json.loads(spec.references[0]) == REFERENCE
    assert converted_task.labels["grader_version"] == "terminus-action-judge-v2"
    assert "terminus-action-judge-v2" in converted_task.tags


@contextmanager
def _judge_endpoint(reply: str) -> Iterator[JudgeConnection]:
    """A chat-completions endpoint that answers every request with ``reply``."""

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            body = json.dumps(
                {
                    "id": "chatcmpl-fake",
                    "object": "chat.completion",
                    "created": 0,
                    "model": request["model"],
                    "choices": [
                        {"index": 0, "message": {"role": "assistant", "content": reply}, "finish_reason": "stop"}
                    ],
                }
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            pass

    server = ThreadingHTTPServer((JUDGE_HOST, 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield JudgeConnection(
            base_url=f"http://{JUDGE_HOST}:{server.server_port}/v1", api_key="test-key", default_model="fake/judge"
        )
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def _grade_with_reply(converted_task, reply: str):
    spec = judge_spec(converted_task.grader)
    assert spec is not None
    with _judge_endpoint(reply) as connection:
        return grade_judge_candidate(spec, ACTION_JSON, connection=connection, runtime=None)


@pytest.mark.parametrize(
    ("reply", "status", "reward"),
    [
        pytest.param("Check 1: meets format. Check 2: meets progress.\nPASS", Status.SCORED, 1.0, id="pass"),
        pytest.param("Check 1: meets format. Check 2: violates progress.\nFAIL", Status.SCORED, 0.0, id="fail"),
    ],
)
def test_a_completed_verdict_line_decides_the_score(converted_task, reply, status, reward):
    result = _grade_with_reply(converted_task, reply)
    assert (result.status, result.reward) == (status, reward)


def test_a_hedging_reply_earns_no_verdict(converted_task):
    """The judge's last PASS/FAIL word is not a verdict when the reply ends without one."""
    with pytest.raises(GradingInfraError):
        _grade_with_reply(converted_task, "I cannot decide between FAIL and PASS.")


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        pytest.param(f"<|start_think|>Check the report.\n{ACTION_JSON}", ACTION_JSON, id="unclosed-reasoning"),
        pytest.param(
            '<|start_think|>Example format: {"analysis": "example"}<|end_think|>\n' + ACTION_JSON + "<|eot_id|>",
            ACTION_JSON,
            id="closed-reasoning",
        ),
        pytest.param(TOOL_REPLY, TOOL_REPLY, id="tool-envelope"),
        pytest.param(PROSE_REPLY, PROSE_REPLY, id="prose"),
    ],
)
def test_candidate_text_sent_to_judge(converted_task, reply, expected):
    spec = judge_spec(converted_task.grader)
    assert spec is not None
    for step in validated_judge_spec(spec).candidate_steps:
        reply = step(reply)
    assert reply == expected


def test_wait_reference_rows_are_filtered():
    wait_reference = {"analysis": "Still running.", "plan": "Wait.", "commands": [], "task_complete": False}
    row = source_row(TextMessage(role="user", content=HISTORY), reference=wait_reference)
    result = v2.convert(row, CONTEXT)
    assert isinstance(result, ImportRejection)
    assert result.kind == ImportFailureKind.UNSUPPORTED
    assert result.reason == "filtered_wait_reference"


def test_leaked_prefix_rows_are_filtered():
    row = source_row(
        TextMessage(role="assistant", content='{"commands": [], "task_complete": true}'),
        TextMessage(role="user", content=HISTORY),
    )
    result = v2.convert(row, CONTEXT)
    assert isinstance(result, ImportRejection)
    assert result.reason == "filtered_leak_prefix"


def test_unterminated_final_state_is_filtered_and_unexecuted_echo_is_kept():
    stuck = source_row(TextMessage(role="user", content='New Terminal Output:\n\npython3 -c "\n\n'))
    rejected = v2.convert(stuck, CONTEXT)
    assert isinstance(rejected, ImportRejection)
    assert rejected.reason == "filtered_degenerate_final_state"

    pending = source_row(TextMessage(role="user", content="New Terminal Output:\n\ngrep -r key /opt/ 2>/dev/null\n\n"))
    assert isinstance(v2.convert(pending, CONTEXT), NormalizedTask)


def test_history_begins_after_the_task_instruction():
    events = (
        TextMessage(role="system", content="You are a terminal agent."),
        TextMessage(role="user", content="Read /app/report.log and fix the pipeline."),
        TextMessage(role="assistant", content='{"analysis": "the checksum failed"}'),
        TextMessage(role="user", content=HISTORY),
    )
    assert terminal_history(events) == ('assistant: {"analysis": "the checksum failed"}\n\nuser: ' + HISTORY)


def test_over_budget_history_keeps_the_latest_output():
    echoed = "".join(f"early-line-{index}\n" for index in range(20_000))
    result = v2.convert(
        source_row(TextMessage(role="user", content="New Terminal Output:\n\n" + echoed + "late-marker: done\n$ ")),
        CONTEXT,
    )
    assert isinstance(result, NormalizedTask), result
    history = next(
        resource_bytes(resource) for resource in result.task.resources.verifier if resource.path == HISTORY_RESOURCE
    ).decode()
    assert len(history) == HISTORY_CHAR_LIMIT
    assert history.startswith(TRUNCATION_MARKER)
    assert history.endswith("late-marker: done\n$ ")
    assert "early-line-0\n" not in history


def test_row_hash_is_verified_before_conversion():
    source = source_row(TextMessage(role="user", content=HISTORY))
    row = RawRow(id=source.id, source=source.source, data={**source.data, "task_sha256": "0" * 64})
    result = v2.convert(row, CONTEXT)
    assert isinstance(result, ImportRejection)
    assert result.kind == ImportFailureKind.SOURCE_DEFECT
    assert result.reason == "row_hash_mismatch"


def test_controls_submit_the_reference_and_a_wait(converted_task):
    golden = v2.golden_reply(converted_task)
    negative = v2.negative_reply(converted_task)
    assert json.loads(golden.event.content) == REFERENCE
    assert json.loads(negative.event.content)["commands"] == []
