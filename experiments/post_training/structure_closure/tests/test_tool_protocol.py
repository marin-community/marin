# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json

import httpx
import pytest
from taskcompendium.grading_result import Outcome
from taskcompendium.models import (
    AssistantToolCalls,
    ConversationInput,
    ConversationToolCall,
    ConversationTrace,
    FunctionDefinition,
    GradingAttempt,
    Source,
    TextMessage,
)
from taskcompendium.runtime.task_grading import grade_task
from taskcompendium.submission import chat_request
from verifyit.modes.grade_judge import JudgeConnection

from experiments.post_training.glm import GLM_MODEL
from experiments.post_training.structure_closure.tool_protocol import NextAction, next_action_task


@pytest.mark.parametrize(
    "action,response,accepted",
    [
        (NextAction.CALL, TextMessage(role="assistant", content='<tool_call>{"name":"read"}</tool_call>'), False),
        (NextAction.CALL, TextMessage(role="assistant", content="I will read it."), False),
        (
            NextAction.CALL,
            AssistantToolCalls(calls=(ConversationToolCall(call_id="1", name="read", arguments={}),)),
            False,
        ),
        (
            NextAction.CALL,
            AssistantToolCalls(calls=(ConversationToolCall(call_id="1", name="read", arguments={"path": 3}),)),
            False,
        ),
        (
            NextAction.CALL,
            AssistantToolCalls(
                calls=(ConversationToolCall(call_id="1", name="unadvertised", arguments={"path": "fixture.py"}),)
            ),
            False,
        ),
        (
            NextAction.CALL,
            AssistantToolCalls(
                calls=(ConversationToolCall(call_id="1", name="read", arguments={"path": "fixture.py"}),)
            ),
            True,
        ),
        (
            NextAction.TEXT,
            AssistantToolCalls(
                calls=(ConversationToolCall(call_id="1", name="read", arguments={"path": "fixture.py"}),)
            ),
            False,
        ),
        (NextAction.TEXT, TextMessage(role="assistant", content="Please provide the file name."), True),
    ],
)
def test_protocol_requires_the_expected_typed_action_before_remote_semantic_credit(action, response, accepted):
    content = "Read fixture.py." if action == NextAction.CALL else "Read the file after I provide its name."
    task = next_action_task(
        identity="protocol-fixture",
        context=ConversationInput(events=(TextMessage(role="user", content=content),)),
        tools=(
            FunctionDefinition(
                name="read",
                parameters={
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                    "required": ["path"],
                    "additionalProperties": False,
                },
            ),
        ),
        source=Source(dataset="fixture", revision="1", row="1", importer_revision="1"),
        action=action,
        repository_group="fixture__repo",
    )
    requests = []

    def endpoint(request):
        requests.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "id": "fixture",
                "object": "chat.completion",
                "created": 0,
                "model": GLM_MODEL,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "PASS"}, "finish_reason": "stop"}],
            },
        )

    result = grade_task(
        task,
        GradingAttempt(ConversationTrace(events=(*task.context.events, response))),
        judge_connection=JudgeConnection(
            "https://judge-fixture.invalid/v1",
            "fixture",
            default_model="must-not-override-pinned-model",
            transport=httpx.MockTransport(endpoint),
        ),
    )
    assert (result.status, result.reward) == (Outcome.GRADED, float(accepted))
    assert len(requests) == int(accepted)
    if accepted:
        assert requests[0]["model"] == GLM_MODEL
    request = chat_request(task)
    assert request.get("tool_choice", "auto") == "auto"
    assert request["messages"] == [{"role": "user", "content": content}]


def test_protocol_judge_error_is_unscored_and_cannot_fall_back_to_positive_credit():
    task = next_action_task(
        identity="protocol-fixture",
        context=ConversationInput(events=(TextMessage(role="user", content="Read fixture.py."),)),
        tools=(FunctionDefinition(name="read", parameters={"type": "object"}),),
        source=Source(dataset="fixture", revision="1", row="1", importer_revision="1"),
        action=NextAction.CALL,
        repository_group="fixture__repo",
    )
    response = AssistantToolCalls(
        calls=(ConversationToolCall(call_id="1", name="read", arguments={"path": "fixture.py"}),)
    )
    result = grade_task(
        task,
        GradingAttempt(ConversationTrace(events=(*task.context.events, response))),
        judge_connection=JudgeConnection(
            "https://judge-fixture.invalid/v1",
            "fixture",
            transport=httpx.MockTransport(
                lambda request: httpx.Response(503, json={"error": {"message": "Unavailable"}})
            ),
        ),
    )
    assert result.status == Outcome.INFRA_ERROR
    assert result.reward is None
