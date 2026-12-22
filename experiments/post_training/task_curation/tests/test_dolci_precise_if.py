# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Preserve Dolci's private SFT provenance and released reply-judge protocol."""

import json
from pathlib import Path

import httpx
import pytest
from taskcompendium.convert.answers import source_evidence
from taskcompendium.grading import grade_remote_judge_answer
from taskcompendium.grading_result import Outcome
from taskcompendium.models import ConversationTrace, GradingAttempt, Source, TaskSpec, TextMessage, VerifyitGrader
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import RawRow
from taskcompendium.runtime.resources import resource_bytes
from verifyit.modes.grade_judge import JudgeConnection

from experiments.post_training.task_curation.datasets import dolci_precise_if
from experiments.post_training.task_curation.tests.review_server import JudgeReply

PROMPT = "Write exactly two words. Include NEBULA."
SFT_REPLY = "PRIVATE_SFT_REPLY"
SUBSTITUTE_MODEL = "zai-org/GLM-5.3-Flash"


@pytest.fixture
def precise_if_task():
    native = {
        "id": "precise-if-fixture",
        "source": "Dolci Think Precise IF",
        "messages": [{"role": "user", "content": PROMPT}, {"role": "assistant", "content": SFT_REPLY}],
    }
    row = RawRow(
        id="dolci-fixture",
        source=Source(dataset="dolci-fixture", revision="pinned", row="0", importer_revision="fixture"),
        data=native,
    )
    task = dolci_precise_if.convert_precise_if(row, ConversionContext({}, None))
    assert isinstance(task, TaskSpec)
    return task


def test_converter_keeps_sft_reply_out_of_solver_and_judge_context(precise_if_task):
    task = precise_if_task
    assert [(event.role, event.content) for event in task.context.events] == [("user", PROMPT)]
    files = {resource.path: resource_bytes(resource) for resource in task.resources.verifier}
    evidence = source_evidence(task)
    assert evidence["source_row"]["messages"][1]["content"] == SFT_REPLY
    assert json.loads(files["conversation.json"]) == [{"type": "message", "role": "user", "content": PROMPT}]
    assert not task.resources.worker and not task.resources.oracle
    identity = evidence["judge_substitution"]
    assert identity["original_model"] == "MiniMaxAI/MiniMax-M3-MXFP8"
    assert identity["substitute_model"] == SUBSTITUTE_MODEL
    assert identity["identity"] == task.labels["judge_identity"]


@pytest.mark.parametrize(
    "status,reply,expected",
    [
        (200, "SCORE: 1", (Outcome.GRADED, 1.0)),
        (200, "SCORE: 0", (Outcome.GRADED, 0.0)),
        (200, "no conclusive verdict", (Outcome.INFRA_ERROR, None)),
        (401, "unauthorized", (Outcome.INFRA_ERROR, None)),
    ],
)
def test_port_preserves_released_judge_wire_contract_and_fail_closed_results(precise_if_task, status, reply, expected):
    # The released MEDIUM contract predates candidate_steps and sampling. Its
    # source is 645f5781a5 and retained release 3705ff47972eef44df33e4c160e7329b72af6021.
    table = json.loads((Path(__file__).parent / "fixtures/dolci_precise_if_judge.json").read_text())
    table["model"] = SUBSTITUTE_MODEL
    mode = table.pop("mode")
    released = precise_if_task.model_copy(update={"grader": VerifyitGrader(mode=mode, parameters=table)})
    requests = []

    def respond(request):
        requests.append(json.loads(request.content))
        if status != 200:
            return httpx.Response(status, json={"error": {"message": reply, "type": "authentication_error"}})
        return httpx.Response(
            200,
            json={
                "id": "judge-fixture",
                "object": "chat.completion",
                "created": 0,
                "model": SUBSTITUTE_MODEL,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": reply}, "finish_reason": "stop"}],
            },
        )

    connection = JudgeConnection("https://judge.test/v1", "fixture", transport=httpx.MockTransport(respond))
    for task in (released, precise_if_task):
        attempt = GradingAttempt(
            ConversationTrace(
                events=(
                    *task.context.events,
                    TextMessage(role="assistant", content="<think>PRIVATE_REASONING</think>CANDIDATE_ONLY"),
                )
            )
        )
        result = grade_remote_judge_answer(task, attempt, connection)
        assert (result.status, result.reward) == expected
    assert len(requests) >= 2
    assert requests[0]["model"] == requests[-1]["model"] == SUBSTITUTE_MODEL
    assert requests[-1]["temperature"] == 0.7 and requests[-1]["max_completion_tokens"] == 4096
    assert requests[-1]["chat_template_kwargs"] == {"thinking_mode": "adaptive"}
    prompt = requests[-1]["messages"][-1]["content"]
    assert PROMPT in prompt and "CANDIDATE_ONLY" in prompt
    assert SFT_REPLY not in prompt and "PRIVATE_REASONING" not in prompt


def test_truncated_judge_reasoning_retries_at_larger_budget_and_fails_closed(precise_if_task):
    budgets: list[int] = []

    def respond_then_succeed(request):
        body = json.loads(request.content)
        budgets.append(body["max_completion_tokens"])
        if len(budgets) == 1:
            return httpx.Response(
                200,
                json={
                    "id": "judge-trunc",
                    "object": "chat.completion",
                    "created": 0,
                    "model": SUBSTITUTE_MODEL,
                    "choices": [
                        {"index": 0, "message": {"role": "assistant", "content": ""}, "finish_reason": "length"}
                    ],
                },
            )
        return httpx.Response(
            200,
            json={
                "id": "judge-ok",
                "object": "chat.completion",
                "created": 0,
                "model": SUBSTITUTE_MODEL,
                "choices": [
                    {"index": 0, "message": {"role": "assistant", "content": "SCORE: 1"}, "finish_reason": "stop"}
                ],
            },
        )

    attempt = GradingAttempt(
        ConversationTrace(events=(*precise_if_task.context.events, TextMessage(role="assistant", content="CANDIDATE")))
    )
    ok = grade_remote_judge_answer(
        precise_if_task,
        attempt,
        JudgeConnection("https://judge.test/v1", "fixture", transport=httpx.MockTransport(respond_then_succeed)),
    )
    assert (ok.status, ok.reward) == (Outcome.GRADED, 1.0)
    assert budgets == [4096, 8192]

    def always_truncate(_request):
        return httpx.Response(
            200,
            json={
                "id": "judge-trunc",
                "object": "chat.completion",
                "created": 0,
                "model": SUBSTITUTE_MODEL,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": ""}, "finish_reason": "length"}],
            },
        )

    failed = grade_remote_judge_answer(
        precise_if_task,
        attempt,
        JudgeConnection("https://judge.test/v1", "fixture", transport=httpx.MockTransport(always_truncate)),
    )
    assert (failed.status, failed.reward) == (Outcome.INFRA_ERROR, None)


def test_inline_score_retries_format_and_empty_or_truncated_candidate_scores_zero(precise_if_task):
    calls = 0

    def respond_inline_then_valid(_request):
        nonlocal calls
        calls += 1
        reply = "The answer is correct. SCORE: 1" if calls == 1 else "All constraints met.\nSCORE: 1"
        return httpx.Response(
            200,
            json={
                "id": f"judge-{calls}",
                "object": "chat.completion",
                "created": 0,
                "model": SUBSTITUTE_MODEL,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": reply}, "finish_reason": "stop"}],
            },
        )

    attempt = GradingAttempt(
        ConversationTrace(events=(*precise_if_task.context.events, TextMessage(role="assistant", content="CANDIDATE")))
    )
    retried = grade_remote_judge_answer(
        precise_if_task,
        attempt,
        JudgeConnection("https://judge.test/v1", "fixture", transport=httpx.MockTransport(respond_inline_then_valid)),
    )
    assert (retried.status, retried.reward) == (Outcome.GRADED, 1.0)
    assert calls == 2

    # Empty or unclosed-think truncated candidate answers fail closed to score 0 without calling the judge.
    judge_called = False

    def fail_if_called(_request):
        nonlocal judge_called
        judge_called = True
        raise AssertionError("judge must not be called for empty or truncated-reasoning candidates")

    conn = JudgeConnection("https://judge.test/v1", "fixture", transport=httpx.MockTransport(fail_if_called))
    for bad_reply, expected_outcome in (
        ("", Outcome.SUBMISSION_FAILURE),
        ("   ", Outcome.SUBMISSION_FAILURE),
        ("<think>unclosed reasoning truncated at length cap", Outcome.GRADED),
    ):
        res = grade_remote_judge_answer(
            precise_if_task,
            GradingAttempt(
                ConversationTrace(
                    events=(*precise_if_task.context.events, TextMessage(role="assistant", content=bad_reply))
                )
            ),
            conn,
        )
        assert (res.status, res.reward) == (expected_outcome, 0.0)
    assert not judge_called


def test_matching_sft_reply_still_requires_a_judge_verdict(precise_if_task, review_server):
    review_server.judge_replies.append(JudgeReply("SCORE: 0"))
    result = grade_remote_judge_answer(
        precise_if_task,
        GradingAttempt(
            ConversationTrace(events=(*precise_if_task.context.events, TextMessage(role="assistant", content=SFT_REPLY)))
        ),
        JudgeConnection(f"http://127.0.0.1:{review_server.server_port}/v1", "fixture"),
    )
    assert (result.status, result.reward) == (Outcome.GRADED, 0.0)
    assert SFT_REPLY in review_server.requests[0]["messages"][-1]["content"]
