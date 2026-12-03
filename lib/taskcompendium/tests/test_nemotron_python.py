# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The ``ns_tools_simple_agent`` stateful-Python provider contract and its static audit."""

import pytest

from taskcompendium.models import (
    AnswerType,
    CommandSemantics,
    ConversationInput,
    EnvironmentRequirements,
    FunctionDefinition,
    PlainText,
    ProviderRequirement,
    ResourceGroups,
    Source,
    TaskSpec,
    TextMessage,
    VerifyitGrader,
)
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


def math_tir_task(
    requirement: EnvironmentRequirements, tools: tuple[FunctionDefinition, ...] = (PYTHON_TOOL,)
) -> TaskSpec:
    grader = VerifyitGrader(mode="math", parameters={"expected": "4"})
    return TaskSpec(
        id="nemotron_ultra_rlvr2_ultra_sft_step3200_math_tir-abc",
        source=Source(
            dataset="nvidia/Nemotron-RL-Ultra-Training-Blends",
            revision="pinned",
            row="rlvr2.jsonl:0",
            importer_revision="1",
        ),
        context=ConversationInput(events=(TextMessage(role="user", content="Compute 2 + 2 with Python."),)),
        environment_requirements=requirement,
        interaction_tools=tools,
        answer_type=AnswerType.TEXT,
        answer_format=PlainText(),
        grader=grader,
        resources=ResourceGroups(),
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


def test_a_math_tir_contract_declares_its_provider_requirement() -> None:
    """A retained math_tir row carries the interface the maintained provider registers for."""
    requirement = nemotron_python_requirement((PYTHON_TOOL,))
    environment = EnvironmentRequirements(
        required_backend=None,
        command_semantics=CommandSemantics.LINUX_PROCESS,
        docker_image="us-east1-docker.pkg.dev/hai-gcp-models/marin/nemo-skills-sandbox@sha256:"
        "280e0871b02f5dc935c1b3fdfbf75c394cceb087a0a284b13918aeb22e10b104",
        working_directory="/workspace",
        tool_providers={"nemotron_agent": requirement},
    )
    task = math_tir_task(environment)
    assert task.environment_requirements.tool_providers["nemotron_agent"].action_interface == (
        NEMOTRON_PYTHON_ACTION_INTERFACE
    )
    assert declared_tools(task.environment_requirements.tool_providers["nemotron_agent"]) == (PYTHON_TOOL,)


def test_a_retained_math_tir_row_serves_its_task_level_tool() -> None:
    """The v11 row shape: the interface with an empty state and the tool at the task level."""
    requirement = ProviderRequirement(action_interface=NEMOTRON_PYTHON_ACTION_INTERFACE, initial_state={})
    environment = EnvironmentRequirements(
        required_backend="local",
        command_semantics=CommandSemantics.LINUX_PROCESS,
        working_directory="/workspace",
        tool_providers={"nemotron_agent": requirement},
    )
    task = math_tir_task(environment, tools=(RETAINED_ROW_TOOL,))
    assert task.interaction_tools == (RETAINED_ROW_TOOL,)
    assert declared_tools(task.environment_requirements.tool_providers["nemotron_agent"]) == task.interaction_tools


def test_an_unrecognized_interface_is_not_the_python_contract() -> None:
    requirement = nemotron_python_requirement((PYTHON_TOOL,)).model_copy(
        update={"action_interface": "nemotron-agent:unknown_agent"}
    )
    environment = EnvironmentRequirements(
        command_semantics=CommandSemantics.LINUX_PROCESS, tool_providers={"nemotron_agent": requirement}
    )
    task = math_tir_task(environment)
    assert task.environment_requirements.tool_providers["nemotron_agent"].action_interface != (
        NEMOTRON_PYTHON_ACTION_INTERFACE
    )
