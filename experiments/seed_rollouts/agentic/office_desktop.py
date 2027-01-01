# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Run visual office actions against one isolated desktop fixture."""

from base64 import b64encode
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, Field, JsonValue, ValidationError
from rolloutengine.harness.shell import ToolCallResult, ToolContext
from shellbox.image import InlineFile
from shellbox.machine import Command, Machine
from taskcompendium.models import FunctionDefinition, ImageInput, ProviderRequirement

INTERFACE = "office-desktop-v1"
DESKTOP_COMMAND_TIMEOUT = 45


class OfficeDesktopState(BaseModel):
    """X display declared by the task's desktop image."""

    display: Literal[":0", ":99"] = ":99"


class Click(BaseModel):
    x: int = Field(ge=0, lt=1024, strict=True)
    y: int = Field(ge=0, lt=768, strict=True)


class Key(BaseModel):
    keys: str = Field(pattern=r"^[A-Za-z0-9_+]{1,48}$")


class Text(BaseModel):
    text: str = Field(min_length=1, max_length=4096)


TOOLS = (
    FunctionDefinition(
        name="screenshot",
        description="View the isolated 1024 by 768 desktop.",
        parameters={"type": "object", "properties": {}, "additionalProperties": False},
    ),
    FunctionDefinition(
        name="click", description="Click an absolute screenshot pixel.", parameters=Click.model_json_schema()
    ),
    FunctionDefinition(
        name="key",
        description="Press one key or key combination, for example ctrl+s.",
        parameters=Key.model_json_schema(),
    ),
    FunctionDefinition(
        name="type_text",
        description="Type literal text into the focused desktop control.",
        parameters=Text.model_json_schema(),
    ),
)


@dataclass(frozen=True)
class OfficeDesktopSession:
    machine: Machine
    display: Literal[":0", ":99"]

    async def close(self) -> None:
        """The harness releases the desktop machine."""

    async def call(self, name: str, arguments: dict[str, JsonValue]) -> ToolCallResult:
        try:
            if name == "click":
                click = Click.model_validate(arguments)
                command = ("xdotool", "mousemove", str(click.x), str(click.y), "click", "1")
            elif name == "key":
                key = Key.model_validate(arguments)
                command = ("xdotool", "key", "--clearmodifiers", key.keys)
            elif name == "type_text":
                text = Text.model_validate(arguments)
                command = ("xdotool", "type", "--clearmodifiers", "--", text.text)
            elif name == "screenshot":
                command = ("import", "-window", "root", "-quality", "85", "jpeg:-")
            else:
                raise ValueError(f"Unknown office desktop operation {name!r}")
        except ValidationError:
            return ToolCallResult("Use the arguments declared for this desktop operation.")
        output = await self.machine.run(
            Command(command, env={"DISPLAY": self.display}, timeout=DESKTOP_COMMAND_TIMEOUT, output_limit_bytes=900_000)
        )
        if output.exit_code != 0 or output.stdout_truncated:
            raise RuntimeError(
                f"Office desktop operation {name!r} failed: {output.reason}, "
                f"exit_code={output.exit_code}, stdout_truncated={output.stdout_truncated}"
            )
        if name != "screenshot":
            return ToolCallResult("Desktop action completed.")
        image = ImageInput(media_type="image/jpeg", file=InlineFile(content_base64=b64encode(output.stdout).decode()))
        return ToolCallResult("Desktop screenshot captured.", image=image)


class OfficeDesktopProvider:
    """Expose screenshots and typed input on the sandbox's local X server."""

    def tools(self, requirement: ProviderRequirement) -> tuple[FunctionDefinition, ...]:
        return TOOLS

    async def open(self, context: ToolContext) -> OfficeDesktopSession:
        if context.machine is None:
            raise ValueError("Office desktop tools require a task machine")
        state = OfficeDesktopState.model_validate(context.requirement.initial_state or {})
        return OfficeDesktopSession(context.machine, state.display)
