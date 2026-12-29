# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Bind shell tasks to Shellbox machines without exposing private resources."""

import json
from dataclasses import dataclass

from pydantic import BaseModel, ConfigDict, Field
from shellbox.machine import (
    DEFAULT_MACHINE_OUTPUT_LIMIT_BYTES,
    Command,
    ExitReason,
    Machine,
)

from taskcompendium.models import (
    ANSWER_CALL_NAME,
    AnswerCall,
    FunctionCall,
    FunctionDefinition,
    TaskSpec,
)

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


def shell_tool_description(command_timeout: float | None) -> str:
    """Describe the harness shell tool, including the limit of each command when the harness sets one."""
    description = "Run a Bash command in the task workspace. Files persist between commands."
    if command_timeout is None:
        return description
    return (
        f"{description} Each command is stopped after {command_timeout:g} seconds, and the output of a stopped "
        "command may be lost. Run longer work in the background and write its output to a file."
    )


def resolve_shell_tool(
    task: TaskSpec, config: ShellToolConfig, *, command_timeout: float | None = None
) -> BoundShellTool | None:
    """Preserve an explicit task interface, or bind the harness shell capability.

    The harness tool states ``command_timeout``, the limit the harness applies to each command; a task's own tool
    definition is kept as written.
    """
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
            description=shell_tool_description(command_timeout),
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
    observation: dict[str, object] = {
        "exit_code": result.exit_code,
        "reason": result.reason.value,
        "stdout": result.stdout.decode(errors="replace"),
        "stderr": result.stderr.decode(errors="replace"),
        "stdout_truncated": result.stdout_truncated,
        "stderr_truncated": result.stderr_truncated,
    }
    # The tool description does not state the limit, so a stopped command reports it.
    if result.reason == ExitReason.TIMED_OUT and timeout is not None:
        observation["timeout"] = timeout
    return json.dumps(observation)
