"""Serve the NeMo Gym ``ns_tools_simple_agent`` stateful Python tool.

Each attempt runs one persistent interpreter on the task machine, so names defined in one call
stay defined in later calls, as in the upstream agent session.
"""

import json
from dataclasses import dataclass

from pydantic import JsonValue
from rolloutengine.harness.shell import ToolCallResult, ToolContext
from taskcompendium.models import FunctionDefinition, ProviderRequirement

from skyrl_gym.python_execution import PythonKernel

NEMOTRON_PYTHON_ACTION_INTERFACE = "nemotron-agent:ns_tools_simple_agent"
PYTHON_TOOL_NAME = "stateful_python_code_exec"
PYTHON_CALL_TIMEOUT = 10.0
"""The upstream agent's limit for one call, in seconds."""


def python_tool_definition() -> FunctionDefinition:
    """The stateful Python tool as the upstream agent declares it."""
    return FunctionDefinition(
        name=PYTHON_TOOL_NAME,
        description=(
            "Call this function to execute Python code in a stateful Jupyter notebook environment. "
            f"Python will respond with the output of the execution or time out after {PYTHON_CALL_TIMEOUT} seconds."
        ),
        parameters={
            "type": "object",
            "properties": {"code": {"type": "string", "description": "Code to execute"}},
            "required": ["code"],
        },
        strict=True,
    )


async def python_call_output(kernel: PythonKernel, name: str | None, arguments: object) -> str:
    """Run one stateful Python tool call and return its observation text."""
    if name != PYTHON_TOOL_NAME:
        return json.dumps({"error": f"Unknown tool: {name}"})
    if not isinstance(arguments, dict) or not isinstance(arguments.get("code"), str):
        return json.dumps({"error": f"{PYTHON_TOOL_NAME} requires a string code argument"})
    result = await kernel.execute(arguments["code"], timeout=PYTHON_CALL_TIMEOUT)
    return (result.stdout + result.stderr).decode(errors="replace").removesuffix("\n")


@dataclass
class NemotronPythonSession:
    kernel: PythonKernel

    async def call(self, name: str, arguments: dict[str, JsonValue]) -> ToolCallResult:
        return ToolCallResult(await python_call_output(self.kernel, name, arguments))

    async def close(self) -> None:
        await self.kernel.close()


class NemotronPythonProvider:
    """Serve the fixed stateful Python tool. The harness requires that the task declares the same tool."""

    def tools(self, requirement: ProviderRequirement) -> tuple[FunctionDefinition, ...]:
        if requirement.initial_state:
            raise ValueError(f"{NEMOTRON_PYTHON_ACTION_INTERFACE} takes no initial state")
        return (python_tool_definition(),)

    async def open(self, context: ToolContext) -> NemotronPythonSession:
        if context.machine is None:
            raise ValueError(f"{PYTHON_TOOL_NAME} requires a task machine")
        kernel = PythonKernel(context.machine)
        await kernel.start()
        return NemotronPythonSession(kernel)
