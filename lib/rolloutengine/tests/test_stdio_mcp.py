# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import asyncio
import json
import sys
import tempfile

import pytest
from shellbox.machine import ExitReason, Result
from taskcompendium.models import FunctionDefinition
from taskcompendium.stdio_mcp import StdioMcpServer, stdio_mcp_requirement

from rolloutengine.harness.shell import ToolContext
from rolloutengine.harness.stdio_mcp import StdioMcpProvider

SERVER = """
import json, os, stat, sys

assert stat.S_ISFIFO(os.fstat(0).st_mode), "a server may read its input asynchronously, which needs a pipe"
print("starting")
initialized = False
for line in sys.stdin:
    request = json.loads(line)
    if request["method"] == "notifications/initialized":
        initialized = True
        continue
    if request["method"] == "initialize":
        result = {"protocolVersion": "2025-06-18", "capabilities": {"tools": {}}}
    else:
        assert initialized
        arguments = request["params"]["arguments"]
        if arguments.get("crash"):
            sys.exit("server crashed")
        if arguments.get("reject"):
            print(json.dumps({"id": request["id"], "error": {"code": -32603, "message": "bad call"}}))
            continue
        text = request["params"]["name"] + " " + str(arguments["n"]) + "x" * arguments.get("rows", 0)
        result = {"content": [{"type": "text", "text": text}], "isError": arguments["n"] < 0}
    print(json.dumps({"jsonrpc": "2.0", "id": request["id"], "result": result}), flush=True)
"""
SAMPLE = FunctionDefinition(name="sample", description="Draw rows.", parameters={"type": "object"})

pytestmark = pytest.mark.asyncio


class SubprocessMachine:
    """Runs commands on the host and redirects their input from a file, as the Daytona machine does."""

    async def run(self, command):
        with tempfile.TemporaryFile() as stdin:
            stdin.write(command.stdin)
            stdin.seek(0)
            process = await asyncio.create_subprocess_exec(
                *command.argv, stdin=stdin, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE
            )
            stdout, stderr = await process.communicate()
        return Result(process.returncode, stdout, stderr, False, False, ExitReason.EXITED)


@pytest.mark.parametrize(
    "arguments, observation",
    [
        pytest.param({"n": 3}, "sample 3", id="text"),
        pytest.param({"n": -1}, json.dumps({"error": "sample -1"}), id="tool_error"),
        pytest.param(
            {"n": 3, "rows": 2_000_000},
            f"sample 3{'x' * 19_992}\n[Truncated: showing 20000 of 2000008 characters.]",
            id="long_text",
        ),
        pytest.param({"reject": True}, json.dumps({"error": "bad call"}), id="protocol_error"),
        pytest.param(
            {"crash": True},
            json.dumps({"error": "The tool returned no result: server exited: server crashed\n"}),
            id="server_crash",
        ),
    ],
)
async def test_each_call_reaches_the_tasks_server_and_returns_its_text_or_failure(arguments, observation):
    requirement = stdio_mcp_requirement(StdioMcpServer(command=(sys.executable, "-c", SERVER), tools=(SAMPLE,)))
    provider = StdioMcpProvider()

    session = await provider.open(ToolContext(SubprocessMachine(), requirement))
    result = await session.call("sample", arguments)

    assert provider.tools(requirement) == (SAMPLE,)
    assert (result.content, result.done) == (observation, False)
