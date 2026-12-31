# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The ``machine-tool:v1`` tool-provider contract: the tools an actor image serves from inside its machine.

A task declares the entrypoint its image holds and the functions the model may call. ``argv`` is the
image-local command, ``tools`` are the advertised ``FunctionDefinition``s, ``file_output_tools`` names
the tools whose observations exceed the machine's stdout capture limit and therefore transfer as a file
in the machine, and ``state`` is opaque JSON that the entrypoint receives with every request. The
provider never interprets ``state``, so one contract serves a retrieval index, a database, or any other
input that must stay inside the task machine.

One call arrives at the entrypoint on stdin as ``{"name", "arguments", "state"}`` and one observation
leaves on stdout as JSON.
"""

import json
from collections.abc import Callable

from pydantic import BaseModel, ConfigDict, Field, JsonValue, model_validator

from taskcompendium.models import FunctionDefinition, ProviderRequirement

MACHINE_TOOL_INTERFACE = "machine-tool:v1"

_JSON_TYPE_CHECKS: dict[str, Callable[[object], bool]] = {
    "string": lambda value: isinstance(value, str),
    "integer": lambda value: isinstance(value, int) and not isinstance(value, bool),
    "number": lambda value: isinstance(value, (int, float)) and not isinstance(value, bool),
    "boolean": lambda value: isinstance(value, bool),
    "array": lambda value: isinstance(value, list),
    "object": lambda value: isinstance(value, dict),
    "null": lambda value: value is None,
}


class MachineToolState(BaseModel):
    """The image-local entrypoint, the tools it serves, and the state each request carries."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    argv: tuple[str, ...] = Field(min_length=1)
    tools: tuple[FunctionDefinition, ...] = Field(min_length=1)
    file_output_tools: tuple[str, ...] = ()
    state: dict[str, JsonValue] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_declaration(self) -> "MachineToolState":
        if any(not argument for argument in self.argv):
            raise ValueError("A machine-tool command requires nonempty arguments")
        names = [tool.name for tool in self.tools]
        if len(set(names)) != len(names):
            raise ValueError("Machine-tool functions require unique names")
        if not set(self.file_output_tools) <= set(names):
            raise ValueError("Each file-output tool must be an advertised function")
        json.dumps(self.state, allow_nan=False)
        return self


def machine_tool_state(requirement: ProviderRequirement) -> MachineToolState:
    """The entrypoint, functions and state one ``machine-tool:v1`` requirement declares."""
    if requirement.action_interface != MACHINE_TOOL_INTERFACE:
        raise ValueError(f"Unsupported machine-tool interface: {requirement.action_interface}")
    return MachineToolState.model_validate(requirement.initial_state)


def machine_tool_requirement(
    *,
    argv: tuple[str, ...],
    tools: tuple[FunctionDefinition, ...],
    file_output_tools: tuple[str, ...] = (),
    state: dict[str, JsonValue],
) -> ProviderRequirement:
    """A ``machine-tool:v1`` requirement that serves ``tools`` from the image-local ``argv``."""
    declared = MachineToolState(argv=argv, tools=tools, file_output_tools=file_output_tools, state=state)
    return ProviderRequirement(
        action_interface=MACHINE_TOOL_INTERFACE, initial_state=declared.model_dump(mode="json")
    )


def call_matches(definition: FunctionDefinition, arguments: dict[str, JsonValue]) -> bool:
    """Whether one call matches the argument schema its declared function advertises.

    A call runs only when it matches, so a missing, extra or mistyped argument becomes an observation
    instead of reaching the image-local entrypoint. Schema keywords the check does not model, such as a
    description or an enumeration, do not restrict the call.
    """
    schema = definition.parameters
    properties = schema.get("properties", {})
    if not isinstance(properties, dict):
        return False
    required = schema.get("required", [])
    if not isinstance(required, list) or not all(isinstance(name, str) for name in required):
        return False
    if any(name not in arguments for name in required):
        return False
    for name, value in arguments.items():
        declared = properties.get(name)
        if not isinstance(declared, dict):
            if schema.get("additionalProperties", True) is False:
                return False
            continue
        if not _value_matches(declared, value):
            return False
    return True


def _value_matches(schema: dict[str, JsonValue], value: JsonValue) -> bool:
    declared = schema.get("type")
    check = _JSON_TYPE_CHECKS.get(declared) if isinstance(declared, str) else None
    return check is None or check(value)
