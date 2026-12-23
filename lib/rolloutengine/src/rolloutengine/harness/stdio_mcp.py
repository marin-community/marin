# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Serve ``mcp-stdio:v1`` tools by running the task's MCP server in its machine, once per call."""

import json
from dataclasses import dataclass
from typing import Any

from pydantic import JsonValue
from shellbox.machine import Command, Machine, Result
from taskcompendium.models import FunctionDefinition, ProviderRequirement
from taskcompendium.stdio_mcp import StdioMcpServer

from rolloutengine.harness.shell import ToolCallResult, ToolContext

PROTOCOL_VERSION = "2025-06-18"
CALL_ID = 2
# A server may read its input asynchronously, which fails on the regular file that some machines redirect from.
PIPED_INPUT = ("sh", "-c", 'cat | "$@"', "sh")
ERROR_TAIL_CHARS = 2000
OUTPUT_LIMIT_BYTES = 16 * 1024 * 1024
OBSERVATION_CHARS = 20_000


def _call_input(name: str, arguments: dict[str, JsonValue]) -> bytes:
    """The client's side of a session that makes one tool call, as newline-delimited JSON-RPC."""
    messages: list[dict[str, Any]] = [
        {
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": "rolloutengine", "version": "1"},
            },
        },
        {"method": "notifications/initialized"},
        {"id": CALL_ID, "method": "tools/call", "params": {"name": name, "arguments": arguments}},
    ]
    return "".join(json.dumps({"jsonrpc": "2.0", **message}) + "\n" for message in messages).encode()


def _call_response(stdout: bytes) -> dict[str, Any] | None:
    for line in stdout.splitlines():
        try:
            message = json.loads(line)
        except ValueError:
            continue
        if isinstance(message, dict) and message.get("id") == CALL_ID:
            return message
    return None


def _error(message: str) -> str:
    return json.dumps({"error": message})


def _shortened(text: str) -> str:
    """Keep the start of a long result, so that one call cannot fill the model's context window."""
    if len(text) <= OBSERVATION_CHARS:
        return text
    return f"{text[:OBSERVATION_CHARS]}\n[Truncated: showing {OBSERVATION_CHARS} of {len(text)} characters.]"


def _observation(result: Result) -> str:
    """The tool's text. A failure is an observation too, because the agent can break its own machine."""
    response = _call_response(result.stdout)
    if response is None:
        detail = result.stderr.decode(errors="replace")[-ERROR_TAIL_CHARS:]
        cause = "output is too long" if result.stdout_truncated else f"server {result.reason.value}: {detail}"
        return _error(f"The tool returned no result: {cause}")
    if "error" in response:
        return _error(str(response["error"].get("message")))
    content = response["result"]["content"]
    if any(block["type"] != "text" for block in content):
        raise NotImplementedError("MCP tool results other than text")
    text = _shortened("\n".join(block["text"] for block in content))
    return _error(text) if response["result"].get("isError") else text


@dataclass(frozen=True)
class StdioMcpSession:
    machine: Machine
    server: StdioMcpServer

    async def call(self, name: str, arguments: dict[str, JsonValue]) -> ToolCallResult:
        # The harness's turn limits bound the call.
        command = (*PIPED_INPUT, *self.server.command)
        result = await self.machine.run(
            Command(command, stdin=_call_input(name, arguments), output_limit_bytes=OUTPUT_LIMIT_BYTES)
        )
        return ToolCallResult(_observation(result))

    async def close(self) -> None:
        pass


class StdioMcpProvider:
    """Serve the tools that an ``mcp-stdio:v1`` requirement declares."""

    def tools(self, requirement: ProviderRequirement) -> tuple[FunctionDefinition, ...]:
        return StdioMcpServer.model_validate(requirement.initial_state).tools

    async def open(self, context: ToolContext) -> StdioMcpSession:
        if context.machine is None:
            raise ValueError("A stdio MCP server requires a task machine")
        return StdioMcpSession(context.machine, StdioMcpServer.model_validate(context.requirement.initial_state))
