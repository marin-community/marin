# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The ``ns_tools_simple_agent`` provider serves the stateful Python tool that math_tir rows declare."""

import asyncio

import pytest
from rolloutengine.harness.core import UnsupportedTask
from rolloutengine.harness.shell import ShellHarness
from rolloutengine.models import RolloutLimits
from shellbox.machine import ExitReason, Result
from skyrl_gym.nemotron_python_tools import (
    NEMOTRON_PYTHON_ACTION_INTERFACE,
    PYTHON_TOOL_NAME,
    NemotronPythonSession,
)
from skyrl_gym.rollout_specs import TOOL_PROVIDERS
from taskcompendium.models import (
    AnswerType,
    ConversationInput,
    EnvironmentRequirements,
    FunctionDefinition,
    NoGrader,
    PlainText,
    ProviderRequirement,
    Source,
    TaskSpec,
    TextMessage,
)

# The task-level tool of every row in nemotron-ultra-rlvr1-math-tir-slim-20261207-v1, verbatim.
ROW_TOOL = FunctionDefinition.model_validate(
    {
        "name": "stateful_python_code_exec",
        "parameters": {
            "properties": {"code": {"description": "Code to execute", "type": "string"}},
            "required": ["code"],
            "type": "object",
        },
        "description": (
            "Call this function to execute Python code in a stateful Jupyter notebook environment. "
            "Python will respond with the output of the execution or time out after 10.0 seconds."
        ),
        "strict": True,
    }
)
LIMITS = RolloutLimits(
    max_turns=4,
    max_total_tokens=None,
    model_turn_timeout=None,
    tool_turn_timeout=None,
    total_turn_timeout=None,
    attempt_timeout=None,
    verifier_timeout=None,
    cleanup_timeout=30.0,
)


def math_tir_task(initial_state: dict) -> TaskSpec:
    return TaskSpec(
        id="math-tir",
        context=ConversationInput(events=(TextMessage(role="user", content="Compute 2 + 2."),)),
        environment_requirements=EnvironmentRequirements(
            tool_providers={
                "nemotron_agent": ProviderRequirement(
                    action_interface=NEMOTRON_PYTHON_ACTION_INTERFACE, initial_state=initial_state
                )
            }
        ),
        interaction_tools=(ROW_TOOL,),
        answer_type=AnswerType.TEXT,
        answer_format=PlainText(),
        grader=NoGrader(reason="Harness check fixture"),
        source=Source(dataset="fixture", revision="1", row="0", importer_revision="1"),
    )


def test_the_shell_harness_serves_the_math_tir_row_tool():
    ShellHarness(command_timeout=None, tools=TOOL_PROVIDERS).check(math_tir_task({}), LIMITS)


def test_the_provider_rejects_an_initial_state():
    with pytest.raises(ValueError, match="takes no initial state"):
        ShellHarness(command_timeout=None, tools=TOOL_PROVIDERS).check(math_tir_task({"seed": 3}), LIMITS)


def test_the_shell_harness_rejects_a_different_tool_definition():
    task = math_tir_task({}).model_copy(
        update={"interaction_tools": (ROW_TOOL.model_copy(update={"description": "Run Python."}),)}
    )
    with pytest.raises(UnsupportedTask, match="differs from its provider's definition"):
        ShellHarness(command_timeout=None, tools=TOOL_PROVIDERS).check(task, LIMITS)


class _Kernel:
    """Stands in for the task-machine interpreter, which needs the IPython of the task image."""

    def __init__(self):
        self.calls = []

    async def execute(self, code, *, timeout):
        self.calls.append((code, timeout))
        return Result(0, b"2\n", b"", False, False, ExitReason.EXITED)


def test_the_session_runs_calls_with_the_upstream_limit():
    kernel = _Kernel()
    session = NemotronPythonSession(kernel)
    assert asyncio.run(session.call(PYTHON_TOOL_NAME, {"code": "print(1+1)"})).content == "2"
    # The upstream agent stops each call after 10 seconds.
    assert kernel.calls == [("print(1+1)", 10.0)]
    assert "string code" in asyncio.run(session.call(PYTHON_TOOL_NAME, {"code": 3})).content
    assert "Unknown tool" in asyncio.run(session.call("shell", {"code": "x"})).content
    assert len(kernel.calls) == 1
