"""Build published Marin rollout specs from SkyRL's task configuration."""

import json
from collections.abc import Mapping
from types import MappingProxyType
from typing import Any

from pydantic import BaseModel, JsonValue
from rolloutengine.harness.fetch import FetchProvider
from rolloutengine.harness.shell import ShellHarness, ToolCallResult, ToolContext, ToolProvider
from shellbox.requirements import MachineRuntimeSpec
from rolloutengine.models import RolloutLimits, TaskRolloutSpec, TraceMode
from taskcompendium.fetch import FETCH_ACTION_INTERFACE
from taskcompendium.models import FunctionDefinition, ProviderRequirement, TaskSpec
from taskcompendium.runtime.shell import ShellToolConfig

from skyrl_gym.python_execution import PythonKernel

SHELLBOX_HARNESS = "shellbox"
_SHELLBOX_PREFIX = SHELLBOX_HARNESS + ":"
_NEMOTRON_PYTHON_INTERFACE = "nemotron-agent:ns_tools_simple_agent"
_NEMOTRON_PYTHON_TIMEOUT = 10.0
_NEMOTRON_PYTHON_TOOL = FunctionDefinition(
    name="stateful_python_code_exec",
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


class ShellHarnessSettings(BaseModel):
    """Per-task Shellbox settings serialized in the harness identifier."""

    command_timeout: float | None
    shell_tool: ShellToolConfig


def rollout_spec(
    task: TaskSpec,
    session: Mapping[str, Any],
    *,
    task_machine: MachineRuntimeSpec | None = None,
    verifier_machine: MachineRuntimeSpec | None = None,
) -> TaskRolloutSpec:
    """Separate harness selection from rollout limits in the published task spec."""
    settings = dict(session)
    harness = settings.pop("task_session")
    shell_tool = settings.pop("shell_tool", {})
    command_timeout = settings.pop("command_timeout", None)
    trace = TraceMode(settings.pop("trace", TraceMode.EXACT_TOKENS))
    if harness == SHELLBOX_HARNESS:
        shell_settings = ShellHarnessSettings(
            command_timeout=command_timeout,
            shell_tool=ShellToolConfig.model_validate(shell_tool),
        )
        harness += ":" + json.dumps(shell_settings.model_dump(), sort_keys=True, separators=(",", ":"))
    return TaskRolloutSpec(
        task=task,
        harness=harness,
        task_machine=task_machine,
        verifier_machine=verifier_machine,
        limits=RolloutLimits.model_validate(settings),
        trace=trace,
    )


class NemotronPythonSession:
    """Serve the published Nemotron Python action on one task-local kernel."""

    def __init__(self, kernel: PythonKernel):
        self.kernel = kernel

    async def call(self, name: str, arguments: dict[str, JsonValue]) -> ToolCallResult:
        code = arguments.get("code")
        if name != _NEMOTRON_PYTHON_TOOL.name or not isinstance(code, str):
            return ToolCallResult(json.dumps({"error": "stateful_python_code_exec requires a string code argument"}))
        result = await self.kernel.execute(code, timeout=_NEMOTRON_PYTHON_TIMEOUT)
        output = (result.stdout + result.stderr).decode(errors="replace").removesuffix("\n")
        return ToolCallResult(output, done=self.kernel.failure is not None)

    async def close(self) -> None:
        await self.kernel.close()


class NemotronPythonProvider:
    """Bind the Nemotron Math TIR action to the actor's Shellbox machine."""

    def tools(self, requirement: ProviderRequirement) -> tuple[FunctionDefinition, ...]:
        return (_NEMOTRON_PYTHON_TOOL,)

    async def open(self, context: ToolContext) -> NemotronPythonSession:
        if context.machine is None:
            raise ValueError("The Nemotron Python tool needs a task machine")
        kernel = PythonKernel(context.machine)
        await kernel.start()
        return NemotronPythonSession(kernel)


TOOL_PROVIDERS: Mapping[str, ToolProvider] = MappingProxyType(
    {FETCH_ACTION_INTERFACE: FetchProvider(), _NEMOTRON_PYTHON_INTERFACE: NemotronPythonProvider()}
)
"""Host tools every Shellbox harness serves, by action interface."""


def shell_harness(name: str) -> ShellHarness:
    """Restore the shell configuration encoded in a task's harness name."""
    if not name.startswith(_SHELLBOX_PREFIX):
        raise ValueError(f"Not a Shellbox harness: {name!r}")
    settings = ShellHarnessSettings.model_validate_json(name[len(_SHELLBOX_PREFIX) :])
    return ShellHarness(
        command_timeout=settings.command_timeout,
        shell_tool=settings.shell_tool,
        tools=TOOL_PROVIDERS,
    )


def is_shell_harness(name: str) -> bool:
    return name.startswith(_SHELLBOX_PREFIX)
