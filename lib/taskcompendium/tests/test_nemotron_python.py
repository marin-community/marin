# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The ``ns_tools_simple_agent`` stateful-Python provider contract and its static audit."""

import pytest

from taskcompendium.harbor.adapter import unsupported_harbor_contract
from taskcompendium.models import (
    AnswerType,
    CommandSemantics,
    ConversationInput,
    EnvironmentRequirements,
    FunctionDefinition,
    PlainText,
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


def math_tir_task(requirement: EnvironmentRequirements) -> TaskSpec:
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
        interaction_tools=(PYTHON_TOOL,),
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


def test_declared_tools_reject_other_tools_and_missing_state() -> None:
    shell = PYTHON_TOOL.model_copy(update={"name": "shell"})
    with pytest.raises(ValueError, match="serves only"):
        nemotron_python_requirement((shell,))
    with pytest.raises(ValueError, match="serves only"):
        nemotron_python_requirement(())
    malformed = nemotron_python_requirement((PYTHON_TOOL,)).model_copy(
        update={"initial_state": {"tools": [], "extra": 1}}
    )
    with pytest.raises(ValueError, match="requires declared tools"):
        declared_tools(malformed)


def test_a_math_tir_contract_is_no_longer_an_unsupported_provider() -> None:
    """The maintained provider qualifies the contract: the static audit retains the task."""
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
    assert unsupported_harbor_contract(task) is None


def test_a_declared_tool_mismatch_stays_invalid() -> None:
    """A task presenting different tools than the provider serves is contract-invalid."""
    requirement = nemotron_python_requirement((PYTHON_TOOL,))
    environment = EnvironmentRequirements(
        command_semantics=CommandSemantics.LINUX_PROCESS, tool_providers={"nemotron_agent": requirement}
    )
    task = math_tir_task(environment)
    other = task.model_copy(update={"interaction_tools": (PYTHON_TOOL.model_copy(update={"description": "Different"}),)})
    assert unsupported_harbor_contract(other) == "task_spec_provider_contract_invalid"


def test_an_unrecognized_interface_stays_tool_provider_required() -> None:
    requirement = nemotron_python_requirement((PYTHON_TOOL,)).model_copy(
        update={"action_interface": "nemotron-agent:unknown_agent"}
    )
    environment = EnvironmentRequirements(
        command_semantics=CommandSemantics.LINUX_PROCESS, tool_providers={"nemotron_agent": requirement}
    )
    task = math_tir_task(environment)
    assert unsupported_harbor_contract(task) == "task_spec_tool_provider_required"
