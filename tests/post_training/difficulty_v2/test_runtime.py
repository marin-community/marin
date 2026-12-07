# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Execute placed graders and agent actions with real Shellbox machines and runtime grading."""

import asyncio
import json
from collections.abc import Mapping
from dataclasses import replace
from typing import Any

import httpx
import pytest
from shellbox.backends.shellsim.machine import ShellSimMachineFactory
from shellbox.context import ShellboxContext
from shellbox.machine import CommandSemantics, PackageSpec
from taskcompendium.grader import verifyit_package
from taskcompendium.models import AgentMachine, EnvironmentRequirements, GraderMachine, ScriptGrader
from verifyit.modes.grade_judge import JudgeConnection
from verifyit.spec import RUBRIC_LABELS, JudgeSpec

from experiments.post_training.difficulty_v2.run_trials import RuntimeExecutor


class Replies:
    def __init__(self, messages):
        self.messages = iter(messages)
        self.requests = []

    def complete(self, body: Mapping[str, Any]) -> dict[str, Any]:
        self.requests.append(body)
        return {
            "choices": [{"message": next(self.messages), "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 2},
        }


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
    provider = Replies(messages)

    async def run():
        async with ShellboxContext((ShellSimMachineFactory(),)) as machines:
            return await RuntimeExecutor(machines, provider, solver)(task)

    outcome = asyncio.run(run())
    assert outcome.status.value == "scored", outcome.evidence
    assert outcome.reward == reward and outcome.gap is None
    assert outcome.completion_tokens == 2 * len(messages)
    assert outcome.evidence["grade"]["status"] == "graded"
    assert len(provider.requests) == len(messages)
    if placement == "agent":
        history = outcome.evidence["rollout"]["conversations"][0]["messages"]
        assert any(message["role"] == "tool" for message in history)


def test_remote_judge_uses_the_pinned_route_without_local_gate_bias(tasks, solver):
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
                    )
                ).grader
            )
        }
    )
    configured = replace(solver, runtime=solver.runtime.model_copy(update={"judge_base_url": "https://fixture/v1"}))
    connection = JudgeConnection("https://fixture/v1", "fixture-secret", transport=httpx.MockTransport(judge))

    async def run():
        async with ShellboxContext() as machines:
            return await RuntimeExecutor(
                machines, Replies([{"role": "assistant", "content": "a distinct answer"}]), configured, connection
            )(task)

    outcome = asyncio.run(run())
    assert outcome.reward == 1.0 and outcome.status.value == "scored"
    assert requests[0]["model"] == "fixture-judge"
    assert "a distinct answer" in json.dumps(requests[0]["messages"])


def test_unsupported_machine_spec_records_infra_error_instead_of_crashing(tasks, solver):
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

    async def run():
        async with ShellboxContext() as machines:
            return await RuntimeExecutor(machines, Replies([{"role": "assistant", "content": "ok"}]), solver)(task)

    outcome = asyncio.run(run())
    assert outcome.status.value == "infra_error"
    assert outcome.reward is None
    assert outcome.gap is not None and outcome.gap.name == "NO_QUALIFIED_MEASUREMENT_RECORDED"
    assert outcome.evidence["error"]["type"] == "UnsupportedMachineSpec"
