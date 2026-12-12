# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The NeMo Gym ``ns_tools_simple_agent`` stateful-Python tool-provider contract.

A task declares the tools the NeMo Gym agent serves either in
``ProviderRequirement.initial_state`` as ``{"tools": [FunctionDefinition, ...]}`` (the
shape the current converter writes) or, for selections that predate it, at the task level
alone, with an empty state. The maintained provider
(``skyrl_gym.nemotron_python_tools``) serves the fixed contract in both cases: it
executes each ``stateful_python_code_exec`` call in one persistent task-machine
interpreter per attempt, with the native session's per-call limit, so an attempt's
namespace carries across its calls exactly as the upstream agent session does.
"""

from taskcompendium.models import FunctionDefinition, ProviderRequirement

NEMOTRON_PYTHON_ACTION_INTERFACE = "nemotron-agent:ns_tools_simple_agent"
PYTHON_TOOL_NAME = "stateful_python_code_exec"
PYTHON_CALL_TIMEOUT = 10.0
"""The native Nemotron task session's per-call limit for the stateful Python tool."""

PYTHON_TOOL_DESCRIPTION = (
    "Call this function to execute Python code in a stateful Jupyter notebook environment. "
    "Python will respond with the output of the execution or time out after 10.0 seconds."
)
PYTHON_TOOL_PARAMETERS = {
    "type": "object",
    "properties": {"code": {"type": "string", "description": "Code to execute"}},
    "required": ["code"],
}
"""The NeMo Gym ``ns_tools_simple_agent`` fixed contract for the stateful Python tool."""


def python_tool_definition() -> FunctionDefinition:
    """The stateful Python tool as the NeMo Gym agent serves it."""
    return FunctionDefinition(
        name=PYTHON_TOOL_NAME,
        description=PYTHON_TOOL_DESCRIPTION,
        parameters=PYTHON_TOOL_PARAMETERS,
        strict=True,
    )


def nemotron_python_requirement(tools: tuple[FunctionDefinition, ...]) -> ProviderRequirement:
    """A ``ns_tools_simple_agent`` requirement serving exactly the declared tools."""
    if not tools or [tool.name for tool in tools] != [PYTHON_TOOL_NAME]:
        raise ValueError(f"{NEMOTRON_PYTHON_ACTION_INTERFACE} serves only {PYTHON_TOOL_NAME}")
    return ProviderRequirement(
        action_interface=NEMOTRON_PYTHON_ACTION_INTERFACE,
        initial_state={"tools": [tool.model_dump(mode="json") for tool in tools]},
    )


def declared_tools(requirement: ProviderRequirement) -> tuple[FunctionDefinition, ...]:
    """Validate a requirement's declared tools: exactly one ``stateful_python_code_exec``.

    A requirement whose state carries no tools serves the fixed contract: selections that
    predate state-carried declarations pose the task-level tool, which the harness requires
    the provider to match exactly, so a mismatch still fails closed at the harness check.
    """
    state = requirement.initial_state
    tools_state = state.get("tools") if isinstance(state, dict) else None
    if tools_state is None:
        return (python_tool_definition(),)
    if not isinstance(tools_state, list):
        raise ValueError(f"{NEMOTRON_PYTHON_ACTION_INTERFACE} requires declared tools in its initial state")
    tools = tuple(FunctionDefinition.model_validate(tool) for tool in tools_state)
    if not tools or [tool.name for tool in tools] != [PYTHON_TOOL_NAME]:
        raise ValueError(f"{NEMOTRON_PYTHON_ACTION_INTERFACE} serves only {PYTHON_TOOL_NAME}")
    return tools
