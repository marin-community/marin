# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The ``ns_tools_simple_agent`` provider serves the declared stateful Python tool."""

import asyncio

from rolloutengine.harness.shell import ToolContext
from shellbox.machine import ExitReason, Result
from skyrl_gym.nemotron_python_tools import NemotronPythonProvider, NemotronPythonSession
from taskcompendium.models import FunctionDefinition, ProviderRequirement
from taskcompendium.nemotron_python import (
    NEMOTRON_PYTHON_ACTION_INTERFACE,
    PYTHON_CALL_TIMEOUT,
    PYTHON_TOOL_NAME,
    nemotron_python_requirement,
    python_tool_definition,
)

PYTHON_TOOL = FunctionDefinition(
    name=PYTHON_TOOL_NAME,
    description="Call this function to execute Python code in a stateful Jupyter notebook environment.",
    parameters={
        "type": "object",
        "properties": {"code": {"type": "string", "description": "Code to execute"}},
        "required": ["code"],
        "additionalProperties": False,
    },
    strict=True,
)

# The task-level declaration a retained math_tir row carries, verbatim from the selection:
# selections that predate state-carried tool declarations pose the tool here, with an empty state.
RETAINED_ROW_TOOL = python_tool_definition()


def test_the_provider_advertises_the_declared_tools():
    requirement = nemotron_python_requirement((PYTHON_TOOL,))
    assert requirement.action_interface == NEMOTRON_PYTHON_ACTION_INTERFACE
    assert NemotronPythonProvider().tools(requirement) == (PYTHON_TOOL,)
    empty = nemotron_python_requirement((PYTHON_TOOL,)).model_copy(update={"initial_state": {"tools": []}})
    try:
        NemotronPythonProvider().tools(empty)
        raise AssertionError("An empty tool declaration must be rejected")
    except ValueError as error:
        assert "serves only" in str(error)


def test_the_provider_serves_the_fixed_contract_for_retained_rows():
    """A v11 math_tir row: the interface with an empty state and the tool at the task level."""
    empty_state = ProviderRequirement(action_interface=NEMOTRON_PYTHON_ACTION_INTERFACE, initial_state={})
    assert NemotronPythonProvider().tools(empty_state) == (RETAINED_ROW_TOOL,)
    environment_state = ProviderRequirement(
        action_interface=NEMOTRON_PYTHON_ACTION_INTERFACE, initial_state={"environment": {"seed": 3}}
    )
    assert NemotronPythonProvider().tools(environment_state) == (RETAINED_ROW_TOOL,)
    not_a_list = ProviderRequirement(
        action_interface=NEMOTRON_PYTHON_ACTION_INTERFACE, initial_state={"tools": "python"}
    )
    try:
        NemotronPythonProvider().tools(not_a_list)
        raise AssertionError("A non-list tool declaration must be rejected")
    except ValueError as error:
        assert "requires declared tools" in str(error)


class _Kernel:
    def __init__(self):
        self.calls = []

    async def execute(self, code, *, timeout):
        self.calls.append((code, timeout))
        return Result(0, b"2\n", b"", False, False, ExitReason.EXITED)


def test_the_session_runs_calls_with_the_native_limit():
    kernel = _Kernel()
    session = NemotronPythonSession(kernel)
    assert asyncio.run(session.call(PYTHON_TOOL_NAME, {"code": "print(1+1)"})).content == "2"
    assert kernel.calls == [("print(1+1)", PYTHON_CALL_TIMEOUT)]
    assert "string code" in asyncio.run(session.call(PYTHON_TOOL_NAME, {"code": 3})).content
    assert "Unknown tool" in asyncio.run(session.call("shell", {"code": "x"})).content


def test_the_provider_requires_a_task_machine():
    requirement = nemotron_python_requirement((PYTHON_TOOL,))
    try:
        asyncio.run(NemotronPythonProvider().open(ToolContext(None, requirement)))
        raise AssertionError("Opening without a machine must fail")
    except ValueError as error:
        assert "requires a task machine" in str(error)


def test_the_registry_serves_the_python_action_interface():
    from skyrl_gym.rollout_specs import TOOL_PROVIDERS

    provider = TOOL_PROVIDERS[NEMOTRON_PYTHON_ACTION_INTERFACE]
    assert isinstance(provider, NemotronPythonProvider)
    assert TOOL_PROVIDERS["fetch-v1"] is not provider
