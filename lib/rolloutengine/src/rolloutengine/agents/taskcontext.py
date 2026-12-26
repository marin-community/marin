# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The task context an installed agent receives, and the MCP servers its tools come from."""

from collections.abc import Mapping
from dataclasses import dataclass

from taskcompendium.models import ProviderRequirement, TaskSpec, TextMessage

from rolloutengine.harness.core import UnsupportedTask

MCP_INTERFACE = "mcp:v1"
"""The action interface of a task's MCP server, which an installed agent connects to."""
MCP_TRANSPORTS = frozenset({"sse", "streamable-http"})


def task_instruction(task: TaskSpec, *, agent: str) -> str:
    """The single user instruction an installed agent runs from a task's context."""
    events = task.context.events
    if len(events) != 1 or not isinstance(events[0], TextMessage) or events[0].role != "user":
        raise UnsupportedTask(f"{agent} requires one user instruction as the task context")
    return events[0].content


@dataclass(frozen=True)
class McpServer:
    """An ``mcp:v1`` provider's HTTP transport and its URL."""

    transport: str
    url: str


def mcp_servers(providers: Mapping[str, ProviderRequirement]) -> dict[str, McpServer]:
    """The MCP servers of each ``mcp:v1`` provider, by name.

    Raises:
        UnsupportedTask: A provider's initial state is not an HTTP transport and URL.
    """
    servers: dict[str, McpServer] = {}
    for name, provider in providers.items():
        if provider.action_interface != MCP_INTERFACE:
            continue
        state = provider.initial_state
        if not isinstance(state, dict) or state.keys() != {"transport", "url"}:
            raise UnsupportedTask(f"MCP server {name!r} must name an SSE or streamable HTTP transport and its URL")
        transport = state["transport"]
        url = state["url"]
        if not isinstance(transport, str) or transport not in MCP_TRANSPORTS or not isinstance(url, str):
            raise UnsupportedTask(f"MCP server {name!r} must name an SSE or streamable HTTP transport and its URL")
        servers[name] = McpServer(transport=transport, url=url)
    return servers
