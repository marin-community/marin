# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Execute placed graders and agent actions with real Shellbox machines and runtime grading."""

import asyncio
import json
from dataclasses import replace
from typing import Any

import httpx
import openai
import pytest
from shellbox.backends.shellsim.machine import ShellSimMachineFactory
from shellbox.context import ShellboxContext
from shellbox.machine import CommandSemantics, PackageSpec
from taskcompendium.grader import verifyit_package
from taskcompendium.models import AgentMachine, EnvironmentRequirements, GraderMachine, ScriptGrader
from verifyit.modes.grade_judge import JudgeConnection
from verifyit.spec import RUBRIC_LABELS, JudgeSpec

from experiments.post_training.difficulty_v2.run_trials import RuntimeExecutor


def mock_chat_client(
    responses: list[dict[str, Any] | httpx.Response],
) -> tuple[openai.AsyncOpenAI, list[dict[str, Any]]]:
    items = iter(responses)
    requests: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content))
        item = next(items)
        if isinstance(item, httpx.Response):
            return item
        return httpx.Response(
            200,
            json={
                "id": f"resp-{len(requests)}",
                "object": "chat.completion",
                "created": 0,
                "model": "fixture-model",
                "choices": [{"index": 0, "message": item, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
            },
        )

    client = openai.AsyncOpenAI(
        base_url="https://fixture/v1",
        api_key="fixture-secret",
        default_headers={"x-priority": "bulk"},
        max_retries=0,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )
    return client, requests


@pytest.mark.parametrize("placement", ["grader", "agent"])
@pytest.mark.parametrize("answer,reward", [("B", 1.0), ("A", 0.0)])
def test_placed_grader_uses_real_submission_and_keeps_agent_state(tasks, solver, placement, answer, reward):
    environment = EnvironmentRequirements(
        command_semantics=CommandSemantics.SHELL_SIMULATOR,
        working_directory="/workspace",
        package_spec=PackageSpec(),
        capabilities=("shell", "filesystem"),
    )
    grader = ScriptGrader(
        argv=("sh", "-c", 'if [ "$(cat /workspace/answer)" = B ]; then echo 1; else echo 0; fi'),
        answer_path="/workspace/answer",
        placement=AgentMachine() if placement == "agent" else GraderMachine(environment=environment),
    )
    # A separate grader consumes the model answer. An agent grader can additionally read live workspace state.
    task = tasks[0].model_copy(
        update={
            "grader": grader,
            "environment_requirements": environment if placement == "agent" else EnvironmentRequirements(),
        }
    )
    messages = [{"role": "assistant", "content": answer}]
    if placement == "agent":
        grader = grader.model_copy(
            update={
                "argv": (
                    "sh",
                    "-c",
                    'test "$(cat /workspace/marker)" = retained || exit 2; '
                    'if [ "$(cat /workspace/answer)" = B ]; then echo 1; else echo 0; fi',
                )
            }
        )
        task = task.model_copy(update={"grader": grader})
        messages.insert(
            0,
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "tool-1",
                        "type": "function",
                        "function": {
                            "name": "shell",
                            "arguments": json.dumps({"command": "echo retained > /workspace/marker"}),
                        },
                    }
                ],
            },
        )
    client, requests = mock_chat_client(messages)

    async def run():
        async with client, ShellboxContext((ShellSimMachineFactory(),)) as machines:
            return await RuntimeExecutor(machines, client, solver)(task)

    outcome = asyncio.run(run())
    assert outcome.status.value == "scored", outcome.evidence
    assert outcome.reward == reward and outcome.gap is None
    assert outcome.completion_tokens == 2 * len(messages)
    assert outcome.evidence["grade"]["status"] == "graded"
    assert len(requests) == len(messages)
    if placement == "agent":
        history = outcome.evidence["rollout"]["conversations"][0]["messages"]
        assert any(message["role"] == "tool" for message in history)


@pytest.mark.parametrize("context", ["", "missing-context"])
def test_remote_judge_checks_context_and_uses_the_pinned_route(tasks, solver, context):
    requests = []

    def judge(request):
        requests.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "id": "judge-1",
                "object": "chat.completion",
                "created": 0,
                "model": "fixture-judge",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "PASS"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 8, "completion_tokens": 1, "total_tokens": 9},
            },
        )

    task = tasks[0].model_copy(
        update={
            "grader": (
                verifyit_package(
                    JudgeSpec(
                        references=("a reference answer",),
                        rubric=RUBRIC_LABELS,
                        system_prompt="Grade the response.",
                        prompt_template="Reference: {reference}\nCandidate: {candidate}",
                        label_scores={"PASS": 1.0, "FAIL": 0.0},
                        model="fixture-judge",
                        context=context,
                    )
                ).grader
            )
        }
    )
    configured = replace(solver, runtime=solver.runtime.model_copy(update={"judge_base_url": "https://fixture/v1"}))
    connection = JudgeConnection("https://fixture/v1", "fixture-secret", transport=httpx.MockTransport(judge))

    client, _ = mock_chat_client([{"role": "assistant", "content": "a distinct answer"}])

    async def run():
        async with client, ShellboxContext() as machines:
            return await RuntimeExecutor(machines, client, configured, connection)(task)

    outcome = asyncio.run(run())
    if context:
        assert outcome.status.value == "invalid_task" and outcome.reward is None
        assert outcome.gap is not None and outcome.gap.name == "NO_QUALIFIED_MEASUREMENT_RECORDED"
        assert requests == []
        return
    assert outcome.reward == 1.0 and outcome.status.value == "scored"
    assert requests[0]["model"] == "fixture-judge"
    assert "a distinct answer" in json.dumps(requests[0]["messages"])


def test_unsupported_machine_spec_records_terminal_gap(tasks, solver):
    environment = EnvironmentRequirements(
        command_semantics=CommandSemantics.SHELL_SIMULATOR,
        working_directory="/workspace",
        package_spec=PackageSpec(),
        capabilities=("shell", "filesystem"),
    )
    task = tasks[0].model_copy(
        update={
            "grader": ScriptGrader(
                argv=("sh", "-c", "echo 1"),
                answer_path="/workspace/answer",
                placement=GraderMachine(environment=environment),
            ),
        }
    )
    client, _ = mock_chat_client([{"role": "assistant", "content": "ok"}])

    async def run():
        async with client, ShellboxContext() as machines:
            return await RuntimeExecutor(machines, client, solver)(task)

    outcome = asyncio.run(run())
    assert outcome.status.value == "invalid_task"
    assert outcome.reward is None
    assert outcome.gap is not None and outcome.gap.name == "SHARED_EXECUTOR_REQUIRED"
    assert outcome.evidence["error"]["type"] == "UnsupportedMachineSpec"


def test_context_length_rejection_records_terminal_budget_gap(tasks, solver):
    error_response = httpx.Response(
        400,
        json={
            "error": {
                "message": "This model's maximum context length is 8192 tokens.",
                "code": "context_length_exceeded",
            }
        },
    )
    client, _ = mock_chat_client([error_response])

    async def run():
        async with client, ShellboxContext() as machines:
            return await RuntimeExecutor(machines, client, solver)(tasks[0])

    outcome = asyncio.run(run())
    assert outcome.status.value == "invalid_task"
    assert outcome.reward is None
    assert outcome.gap is not None and outcome.gap.name == "PROTOCOL_INPUT_BUDGET_EXCEEDED"
