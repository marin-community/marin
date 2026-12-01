# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The NeMo Gym ``ns_tools_simple_agent`` stateful-Python tool-provider contract.

A task declares the tools the NeMo Gym agent serves in
``ProviderRequirement.initial_state`` as ``{"tools": [FunctionDefinition, ...]}``. The
maintained provider (``skyrl_gym.nemotron_python_tools``) executes each
``stateful_python_code_exec`` call in one persistent task-machine interpreter per
attempt, with the native session's per-call limit, so an attempt's namespace carries
across its calls exactly as the upstream agent session does.
"""

from taskcompendium.models import FunctionDefinition, ProviderRequirement

NEMOTRON_PYTHON_ACTION_INTERFACE = "nemotron-agent:ns_tools_simple_agent"
PYTHON_TOOL_NAME = "stateful_python_code_exec"
PYTHON_CALL_TIMEOUT = 10.0
"""The native Nemotron task session's per-call limit for the stateful Python tool."""


def nemotron_python_requirement(tools: tuple[FunctionDefinition, ...]) -> ProviderRequirement:
    """A ``ns_tools_simple_agent`` requirement serving exactly the declared tools."""
    if not tools or [tool.name for tool in tools] != [PYTHON_TOOL_NAME]:
        raise ValueError(f"{NEMOTRON_PYTHON_ACTION_INTERFACE} serves only {PYTHON_TOOL_NAME}")
    return ProviderRequirement(
        action_interface=NEMOTRON_PYTHON_ACTION_INTERFACE,
        initial_state={"tools": [tool.model_dump(mode="json") for tool in tools]},
    )


def declared_tools(requirement: ProviderRequirement) -> tuple[FunctionDefinition, ...]:
    """Validate a requirement's declared tools: exactly one ``stateful_python_code_exec``."""
    state = requirement.initial_state
    if not isinstance(state, dict) or set(state) != {"tools"} or not isinstance(state["tools"], list):
        raise ValueError(f"{NEMOTRON_PYTHON_ACTION_INTERFACE} requires declared tools in its initial state")
    tools = tuple(FunctionDefinition.model_validate(tool) for tool in state["tools"])
    if not tools or [tool.name for tool in tools] != [PYTHON_TOOL_NAME]:
        raise ValueError(f"{NEMOTRON_PYTHON_ACTION_INTERFACE} serves only {PYTHON_TOOL_NAME}")
    return tools
