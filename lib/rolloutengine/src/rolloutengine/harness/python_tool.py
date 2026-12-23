# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Stateful Python execution ``ToolProvider`` for ``nemotron-agent:ns_tools_simple_agent`` (``math_tir``)."""

import asyncio
import json
import sys
from dataclasses import dataclass

from pydantic import JsonValue
from shellbox.machine import Command
from taskcompendium.models import FunctionDefinition, ProviderRequirement

from rolloutengine.harness.shell import ToolCallResult, ToolContext, ToolProviderSession

STATEFUL_PYTHON_INTERFACE = "nemotron-agent:ns_tools_simple_agent"
STATEFUL_PYTHON_TOOL_NAME = "stateful_python_code_exec"
DEFAULT_CELL_TIMEOUT = 10.0
MAX_OUTPUT_CHARS = 16_000

STATEFUL_PYTHON_DEFINITION = FunctionDefinition(
    name=STATEFUL_PYTHON_TOOL_NAME,
    description=(
        "Call this function to execute Python code in a stateful Jupyter notebook environment. "
        "Python will respond with the output of the execution or time out after 10.0 seconds."
    ),
    parameters={
        "type": "object",
        "properties": {"code": {"type": "string", "description": "Code to execute"}},
        "required": ["code"],
    },
    strict=True,
)

# Persistent REPL worker: reads JSON lines {"code": "..."} from stdin, executes in one shared globals dict,
# and writes one JSON line {"stdout": ..., "stderr": ..., "error": ...} per cell.
_REPL_SCRIPT = r"""
import contextlib, io, json, sys, traceback

namespace = {"__name__": "__main__"}
for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    req = json.loads(line)
    code = req.get("code", "")
    stdout_buf, stderr_buf = io.StringIO(), io.StringIO()
    error = None
    with contextlib.redirect_stdout(stdout_buf), contextlib.redirect_stderr(stderr_buf):
        try:
            compiled = compile(code, "<cell>", "exec")
            exec(compiled, namespace, namespace)
        except BaseException:
            error = traceback.format_exc()
    resp = {"stdout": stdout_buf.getvalue(), "stderr": stderr_buf.getvalue(), "error": error}
    sys.stdout.write(json.dumps(resp) + "\n")
    sys.stdout.flush()
"""


def _format_cell_output(payload: dict[str, object]) -> str:
    parts: list[str] = []
    stdout = str(payload.get("stdout") or "")
    stderr = str(payload.get("stderr") or "")
    error = str(payload.get("error") or "")
    if stdout:
        parts.append(stdout)
    if stderr:
        parts.append(f"[stderr]\n{stderr}")
    if error:
        parts.append(error)
    text = "\n".join(parts).strip() or "(no output)"
    if len(text) > MAX_OUTPUT_CHARS:
        text = text[:MAX_OUTPUT_CHARS] + "\n...[output truncated]..."
    return text


class _LocalStatefulPythonSession:
    """In-process async subprocess stateful Python REPL for one attempt."""

    def __init__(self, process: asyncio.subprocess.Process, timeout: float):
        self._process = process
        self._timeout = timeout
        self._lock = asyncio.Lock()

    async def call(self, name: str, arguments: dict[str, JsonValue]) -> ToolCallResult:
        if name != STATEFUL_PYTHON_TOOL_NAME:
            return ToolCallResult(content=f"Unknown tool: {name}")
        code = arguments.get("code")
        if not isinstance(code, str):
            return ToolCallResult(content="Expected string argument 'code'")
        async with self._lock:
            if self._process.returncode is not None or self._process.stdin is None or self._process.stdout is None:
                return ToolCallResult(content="Python kernel has exited")
            self._process.stdin.write((json.dumps({"code": code}) + "\n").encode())
            await self._process.stdin.drain()
            try:
                raw = await asyncio.wait_for(self._process.stdout.readline(), timeout=self._timeout)
            except TimeoutError:
                self._process.kill()
                await self._process.wait()
                return ToolCallResult(content=f"Execution timed out after {self._timeout:.1f} seconds.")
            if not raw:
                return ToolCallResult(content="Python kernel exited unexpectedly.")
            return ToolCallResult(content=_format_cell_output(json.loads(raw.decode())))

    async def close(self) -> None:
        if self._process.returncode is None:
            self._process.kill()
            await self._process.wait()


class _MachineStatefulPythonSession:
    """Execute stateful Python cells inside a Shellbox task machine by persisting cell history in /tmp."""

    def __init__(self, context: ToolContext, timeout: float):
        self._context = context
        self._timeout = timeout
        self._cells: list[str] = []

    async def call(self, name: str, arguments: dict[str, JsonValue]) -> ToolCallResult:
        if name != STATEFUL_PYTHON_TOOL_NAME:
            return ToolCallResult(content=f"Unknown tool: {name}")
        code = arguments.get("code")
        if not isinstance(code, str):
            return ToolCallResult(content="Expected string argument 'code'")
        assert self._context.machine is not None
        runner = (
            "import contextlib, io, json, sys, traceback\n"
            "cells = json.loads(sys.stdin.read())\n"
            "ns = {'__name__': '__main__'}\n"
            "for prev in cells[:-1]:\n"
            "    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):\n"
            "        try:\n"
            "            exec(compile(prev, '<cell>', 'exec'), ns, ns)\n"
            "        except BaseException:\n"
            "            pass\n"
            "out, err, tb = io.StringIO(), io.StringIO(), None\n"
            "with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):\n"
            "    try:\n"
            "        exec(compile(cells[-1], '<cell>', 'exec'), ns, ns)\n"
            "    except BaseException:\n"
            "        tb = traceback.format_exc()\n"
            "print(json.dumps({'stdout': out.getvalue(), 'stderr': err.getvalue(), 'error': tb}))\n"
        )
        candidate = [*self._cells, code]
        result = await self._context.machine.run(
            Command(
                argv=("python3", "-I", "-c", runner),
                stdin=json.dumps(candidate).encode(),
                timeout=self._timeout,
            )
        )
        if result.exit_code is None:
            return ToolCallResult(content=f"Execution timed out after {self._timeout:.1f} seconds.")
        stdout = result.stdout.decode("utf-8", "replace").strip()
        if not stdout:
            stderr = result.stderr.decode("utf-8", "replace").strip()
            return ToolCallResult(content=stderr or "(no output)")
        payload = json.loads(stdout.splitlines()[-1])
        if not payload.get("error"):
            self._cells.append(code)
        return ToolCallResult(content=_format_cell_output(payload))

    async def close(self) -> None:
        return None


@dataclass(frozen=True)
class StatefulPythonToolProvider:
    """``ToolProvider`` for ``stateful_python_code_exec`` (``nemotron-agent:ns_tools_simple_agent``)."""

    cell_timeout: float = DEFAULT_CELL_TIMEOUT

    def tools(self, requirement: ProviderRequirement) -> tuple[FunctionDefinition, ...]:
        return (STATEFUL_PYTHON_DEFINITION,)

    async def open(self, context: ToolContext) -> ToolProviderSession:
        if context.machine is not None:
            return _MachineStatefulPythonSession(context, self.cell_timeout)
        process = await asyncio.create_subprocess_exec(
            sys.executable,
            "-I",
            "-u",
            "-c",
            _REPL_SCRIPT,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        return _LocalStatefulPythonSession(process, self.cell_timeout)
