# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Bind shell tasks to Shellbox machines without exposing private resources."""

import json
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from pydantic import BaseModel, ConfigDict, Field
from shellbox.image import TaskResource
from shellbox.machine import (
    DEFAULT_MACHINE_OUTPUT_LIMIT_BYTES,
    Command,
    Machine,
)

from taskcompendium.models import (
    ANSWER_CALL_NAME,
    AnswerCall,
    FunctionCall,
    FunctionDefinition,
    TaskSpec,
)
from taskcompendium.runtime.staging import resource_files, write_archive

OUTPUT_PATH = "/output/command_capture.txt"
CONTROL_PATH = "/controls/reference.sh"


class ShellToolConfig(BaseModel):
    """Harness presentation of command execution, independent of task semantics."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(default="shell", min_length=1)
    command_parameter: str = Field(default="command", min_length=1)


@dataclass(frozen=True)
class BoundShellTool:
    """The advertised definition and the argument the Bash executor consumes."""

    definition: FunctionDefinition
    command_parameter: str


def resolve_shell_tool(task: TaskSpec, config: ShellToolConfig) -> BoundShellTool | None:
    """Preserve an explicit task interface, or bind the harness shell capability."""
    names = {tool.name for tool in task.final_tools}
    if isinstance(task.answer_format, AnswerCall):
        names.add(ANSWER_CALL_NAME)
    if task.tool_bindings:
        if len(task.tool_bindings) != 1:
            raise ValueError("The shell session requires exactly one shell binding")
        name, binding = next(iter(task.tool_bindings.items()))
        definitions = [tool for tool in task.interaction_tools if tool.name == name]
        if len(definitions) != 1 or name in names:
            raise ValueError(f"Shell binding must name one unambiguous interaction tool: {name}")
        definition = definitions[0]
        parameters = definition.parameters
        properties = parameters.get("properties")
        parameter = binding.command_parameter
        allowed_annotations = {"title", "description"}
        if (
            parameters.get("type") != "object"
            or parameters.get("required") != [parameter]
            or parameters.get("additionalProperties") is not False
            or set(parameters) - {"type", "properties", "required", "additionalProperties"} - allowed_annotations
            or not isinstance(properties, dict)
            or set(properties) != {parameter}
        ):
            raise ValueError("Shell tools require exactly one required string argument and no additional properties")
        argument = properties[parameter]
        if (
            not isinstance(argument, dict)
            or argument.get("type") != "string"
            or set(argument) - {"type"} - allowed_annotations
        ):
            raise ValueError("Shell command arguments must be unconstrained strings")
        return BoundShellTool(definition, parameter)
    if "shell" not in task.environment_requirements.capabilities:
        return None
    names.update(tool.name for tool in task.interaction_tools)
    if config.name in names:
        raise ValueError(f"Shell tool collides with a task-owned tool: {config.name}")
    return BoundShellTool(
        FunctionDefinition(
            name=config.name,
            description="Run a Bash command in the task workspace. Files persist between commands.",
            parameters={
                "type": "object",
                "properties": {config.command_parameter: {"type": "string"}},
                "required": [config.command_parameter],
                "additionalProperties": False,
            },
        ),
        config.command_parameter,
    )


async def run_shell_call(
    machine: Machine,
    call: FunctionCall,
    tool: BoundShellTool,
    *,
    timeout: float | None,
    output_limit_bytes: int = DEFAULT_MACHINE_OUTPUT_LIMIT_BYTES,
    cwd: str | None = None,
) -> str:
    """Decode a harness call and return the Bash command's observation."""
    command = call.arguments.get(tool.command_parameter)
    if (
        call.name != tool.definition.name
        or set(call.arguments) != {tool.command_parameter}
        or not isinstance(command, str)
    ):
        return json.dumps({"error": f"{tool.definition.name} requires one string {tool.command_parameter}"})
    # A JSON \u escape can decode to a lone surrogate, which no machine can encode for Bash.
    try:
        command.encode()
    except UnicodeEncodeError:
        return json.dumps({"error": f"{tool.definition.name} {tool.command_parameter} must be valid Unicode text"})
    result = await machine.run(
        Command(("bash", "-c", command), cwd=cwd, timeout=timeout, output_limit_bytes=output_limit_bytes)
    )
    return json.dumps(
        {
            "exit_code": result.exit_code,
            "reason": result.reason.value,
            "stdout": result.stdout.decode(errors="replace"),
            "stderr": result.stderr.decode(errors="replace"),
            "stdout_truncated": result.stdout_truncated,
            "stderr_truncated": result.stderr_truncated,
        }
    )


async def upload_resources(
    machine: Machine, resources: Sequence[TaskResource], timeout: float, *, user: str | None
) -> None:
    """Write task resources at their absolute paths, applying declared file modes."""
    if not resources:
        return
    with TemporaryDirectory() as directory:
        for resource in resources:
            if resource.mtime_ns is not None:
                raise ValueError("Oracle resources do not support mounting file timestamps")
        archive = Path(directory) / "resources.tar"
        target = f"/tmp/taskcompendium-resources-{uuid.uuid4().hex}.tar"
        # Batch resources into one upload to avoid a machine RPC for every file.
        # File-only entries preserve existing guest directory ownership and modes.
        write_archive(archive, resource_files(resources, ""), [])
        await machine.upload(archive, target)
        for arguments in (("tar", "-xf", target, "-C", "/"), ("rm", "-f", target)):
            result = await machine.run(Command(arguments, cwd="/", timeout=timeout, user=user))
            if result.exit_code != 0:
                raise RuntimeError(f"Could not stage task resources: {result.stderr.decode(errors='replace')}")
