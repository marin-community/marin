# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The task context an installed agent receives, and the MCP servers its tools come from."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from taskcompendium.models import ProviderRequirement, TaskSpec, TextMessage

from rolloutengine.harness.core import UnsupportedTask

MCP_INTERFACE = "mcp:v1"
"""The action interface of a task's MCP server, which an installed agent connects to."""
MCP_TRANSPORTS = frozenset({"sse", "streamable-http"})


@dataclass(frozen=True)
class AgentInstruction:
    user: str
    system: str = ""


def task_instruction(task: TaskSpec, *, agent: str) -> AgentInstruction:
    """Read one user instruction and optional leading system text for an installed agent."""
    match task.context.events:
        case (TextMessage(role="user", content=user),):
            return AgentInstruction(user=user)
        case (TextMessage(role="system", content=system), TextMessage(role="user", content=user)):
            return AgentInstruction(user=user, system=system)
        case _:
            raise UnsupportedTask(f"{agent} requires one user instruction, optionally preceded by system text")


def mcp_servers(providers: Mapping[str, ProviderRequirement]) -> dict[str, dict[str, Any]]:
    """The MCP configuration of each ``mcp:v1`` provider, by name.

    Raises:
        UnsupportedTask: A provider's initial state is not an HTTP transport and URL.
    """
    servers: dict[str, dict[str, Any]] = {}
    for name, provider in providers.items():
        if provider.action_interface != MCP_INTERFACE:
            continue
        state = provider.initial_state
        if (
            not isinstance(state, dict)
            or state.keys() != {"transport", "url"}
            or state["transport"] not in MCP_TRANSPORTS
            or not isinstance(state["url"], str)
        ):
            raise UnsupportedTask(f"MCP server {name!r} must name an SSE or streamable HTTP transport and its URL")
        servers[name] = state
    return servers
