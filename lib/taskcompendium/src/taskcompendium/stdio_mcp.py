# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The ``mcp-stdio:v1`` tool-provider contract: an MCP server program in the task's own machine.

A task declares the server's command and the tools it lists, so a harness can advertise them before the
machine starts. A harness may start the server anew for every call, so the server must keep the state that
its tools share outside its own process.
"""

from pydantic import BaseModel, ConfigDict, Field

from taskcompendium.models import FunctionDefinition, ProviderRequirement

STDIO_MCP_INTERFACE = "mcp-stdio:v1"


class StdioMcpServer(BaseModel):
    """One server program, which runs as the agent's user in the task's working directory."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    command: tuple[str, ...] = Field(min_length=1)
    tools: tuple[FunctionDefinition, ...] = Field(min_length=1)


def stdio_mcp_requirement(server: StdioMcpServer) -> ProviderRequirement:
    return ProviderRequirement(action_interface=STDIO_MCP_INTERFACE, initial_state=server.model_dump(mode="json"))
