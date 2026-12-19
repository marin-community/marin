# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Preserve Dolci's private SFT provenance and its qualified reply-judge protocol."""

import json

import httpx
import pytest
from taskcompendium.convert.answers import source_evidence
from taskcompendium.grading import grade_remote_judge_answer
from taskcompendium.grading_result import Outcome
from taskcompendium.models import ConversationTrace, GradingAttempt, Source, TaskSpec, TextMessage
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
def test_qualified_judge_returns_a_verdict_or_fails_closed(precise_if_task, status, reply, expected):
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
    attempt = GradingAttempt(
        ConversationTrace(
            events=(
                *precise_if_task.context.events,
                TextMessage(role="assistant", content="<think>PRIVATE_REASONING</think>CANDIDATE_ONLY"),
            )
        )
    )
    result = grade_remote_judge_answer(precise_if_task, attempt, connection)
    assert (result.status, result.reward) == expected
    # GLM cannot disable reasoning, so the judge declares the bounded effort that met the score format
    # and a completion budget with a truncated-reply retry (#13485).
    assert requests[0]["model"] == SUBSTITUTE_MODEL
    assert requests[0]["temperature"] == 0.7 and requests[0]["max_completion_tokens"] == 8192
    assert requests[0]["reasoning_effort"] == "high"
    assert requests[0]["chat_template_kwargs"] == {"thinking_mode": "adaptive"}
    prompt = requests[0]["messages"][-1]["content"]
    assert PROMPT in prompt and "CANDIDATE_ONLY" in prompt
    assert SFT_REPLY not in prompt and "PRIVATE_REASONING" not in prompt


def test_inline_score_recovers_through_the_format_correction(precise_if_task, review_server):
    # #13485: GLM sometimes ends "… all constraints met. SCORE: 1". The judge asks once for the
    # score line alone before the grade fails closed.
    inline = JudgeReply("The candidate meets every constraint. SCORE: 1")
    review_server.judge_replies.extend([inline, inline, JudgeReply("SCORE: 1")])
    result = grade_remote_judge_answer(
        precise_if_task,
        GradingAttempt(
            ConversationTrace(events=(*precise_if_task.context.events, TextMessage(role="assistant", content=SFT_REPLY)))
        ),
        JudgeConnection(f"http://127.0.0.1:{review_server.server_port}/v1", "fixture"),
    )
    assert (result.status, result.reward) == (Outcome.GRADED, 1.0)
    assert len(review_server.requests) == 3
    correction = review_server.requests[-1]["messages"][-1]["content"]
    assert correction.startswith(review_server.requests[0]["messages"][-1]["content"])
    assert correction.endswith("Reply with exactly one line and no other text: SCORE: <0|1>")
    assert result.detail["criteria"][0]["strict_format_retry"] is True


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
