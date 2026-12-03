# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The ``ns_tools_simple_agent`` stateful-Python provider contract and its static audit."""

import pytest

from taskcompendium.models import FunctionDefinition, ProviderRequirement
from taskcompendium.nemotron_python import (
    NEMOTRON_PYTHON_ACTION_INTERFACE,
    PYTHON_TOOL_NAME,
    declared_tools,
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

# The task-level declaration a retained math_tir row carries, verbatim from the selection
# the ns_tools_simple_agent interface serves. Selections that predate state-carried tool
# declarations pose the tool here, with an empty provider state.
RETAINED_ROW_TOOL = FunctionDefinition.model_validate(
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


def test_declared_tools_round_trip_the_requirement_state() -> None:
    requirement = nemotron_python_requirement((PYTHON_TOOL,))
    assert requirement.action_interface == NEMOTRON_PYTHON_ACTION_INTERFACE
    assert declared_tools(requirement) == (PYTHON_TOOL,)
    assert set(requirement.initial_state) == {"tools"}
    assert requirement.initial_state["tools"] == [PYTHON_TOOL.model_dump(mode="json")]


def test_declared_tools_serve_the_fixed_contract_without_state_tools() -> None:
    """A retained math_tir row poses the tool at the task level with an empty provider state."""
    empty = ProviderRequirement(action_interface=NEMOTRON_PYTHON_ACTION_INTERFACE, initial_state={})
    assert declared_tools(empty) == (RETAINED_ROW_TOOL,)
    # A state that describes the environment, as the converter records it, still serves the fixed contract.
    environment_state = ProviderRequirement(
        action_interface=NEMOTRON_PYTHON_ACTION_INTERFACE, initial_state={"environment": {"seed": 3}}
    )
    assert declared_tools(environment_state) == (RETAINED_ROW_TOOL,)
    # The fixed contract matches what the rows declare, so the harness equality check holds.
    assert python_tool_definition() == RETAINED_ROW_TOOL


def test_declared_tools_reject_other_tools_and_missing_state() -> None:
    shell = PYTHON_TOOL.model_copy(update={"name": "shell"})
    with pytest.raises(ValueError, match="serves only"):
        nemotron_python_requirement((shell,))
    with pytest.raises(ValueError, match="serves only"):
        nemotron_python_requirement(())
    malformed = nemotron_python_requirement((PYTHON_TOOL,)).model_copy(
        update={"initial_state": {"tools": [], "extra": 1}}
    )
    with pytest.raises(ValueError, match="serves only"):
        declared_tools(malformed)
    not_a_list = ProviderRequirement(
        action_interface=NEMOTRON_PYTHON_ACTION_INTERFACE, initial_state={"tools": "python"}
    )
    with pytest.raises(ValueError, match="requires declared tools"):
        declared_tools(not_a_list)
