# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Serve the ``desktop-v1`` screenshot and input tools on a task machine's headless display."""

import base64
import hashlib
import json
import struct
from dataclasses import dataclass

from pydantic import BaseModel, ConfigDict, Field, JsonValue, ValidationError
from shellbox.image import InlineFile
from shellbox.machine import Command, Machine, Result
from taskcompendium.models import FunctionDefinition, ImageInput, ProviderRequirement

from rolloutengine.harness.shell import ToolCallResult, ToolContext

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
DEFAULT_DISPLAY = ":0"
DEFAULT_WIDTH = 1024
DEFAULT_HEIGHT = 768
COMMAND_TIMEOUT = 20.0
SCREENSHOT_OUTPUT_LIMIT_BYTES = 8 * 1024 * 1024


class DesktopState(BaseModel):
    """The declared screen a desktop requirement serves."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    display: str = Field(default=DEFAULT_DISPLAY, pattern=r"^:\d+$")
    width: int = Field(default=DEFAULT_WIDTH, gt=0)
    height: int = Field(default=DEFAULT_HEIGHT, gt=0)


class Key(BaseModel):
    keys: str = Field(pattern=r"^[A-Za-z0-9_+]{1,48}$")


class Text(BaseModel):
    text: str = Field(min_length=1, max_length=4096)


def desktop_tools(state: DesktopState) -> tuple[FunctionDefinition, ...]:
    """The four desktop tools, with click bounds and screenshot size matching the declared screen."""
    screenshot = FunctionDefinition(
        name="screenshot",
        description=f"View the isolated {state.width} by {state.height} desktop.",
        parameters={"type": "object", "properties": {}, "additionalProperties": False},
    )
    click = FunctionDefinition(
        name="click",
        description="Click an absolute screenshot pixel.",
        parameters={
            "type": "object",
            "properties": {
                "x": {"type": "integer", "minimum": 0, "maximum": state.width - 1},
                "y": {"type": "integer", "minimum": 0, "maximum": state.height - 1},
            },
            "required": ["x", "y"],
            "additionalProperties": False,
        },
    )
    key = FunctionDefinition(
        name="key",
        description="Press one key or key combination, for example ctrl+s.",
        parameters=Key.model_json_schema(),
    )
    type_text = FunctionDefinition(
        name="type_text",
        description="Type literal text into the focused desktop control.",
        parameters=Text.model_json_schema(),
    )
    return (screenshot, click, key, type_text)


def _error(message: str) -> ToolCallResult:
    return ToolCallResult(json.dumps({"error": message}))


def _desktop_state(requirement: ProviderRequirement) -> DesktopState:
    """The screen a desktop requirement declares, defaulting to the standard display size."""
    return DesktopState.model_validate(requirement.initial_state or {})


def _png_dimensions(data: bytes) -> tuple[int, int]:
    if len(data) < 24 or data[:8] != PNG_SIGNATURE or data[12:16] != b"IHDR":
        raise ValueError("Screenshot is not a PNG image")
    return struct.unpack(">II", data[16:24])


@dataclass(frozen=True)
class DesktopSession:
    """One attempt's desktop session on the task machine's X display."""

    machine: Machine
    state: DesktopState

    @property
    def _display_env(self) -> dict[str, str]:
        return {"DISPLAY": self.state.display}

    async def call(self, name: str, arguments: dict[str, JsonValue]) -> ToolCallResult:
        if not isinstance(arguments, dict):
            return _error(f"{name} requires a JSON object of arguments")
        match name:
            case "screenshot":
                return await self._screenshot(arguments)
            case "click":
                return await self._click(arguments)
            case "key":
                return await self._key(arguments)
            case "type_text":
                return await self._type_text(arguments)
        return _error(f"Unknown desktop tool: {name}")

    async def _screenshot(self, arguments: dict[str, JsonValue]) -> ToolCallResult:
        if arguments:
            return _error("screenshot takes no arguments")
        result = await self.machine.run(
            Command(
                ("scrot", "-o", "-"),
                env=self._display_env,
                timeout=COMMAND_TIMEOUT,
                output_limit_bytes=SCREENSHOT_OUTPUT_LIMIT_BYTES,
            )
        )
        if result.exit_code != 0 or result.stdout_truncated:
            raise RuntimeError(
                f"Desktop screenshot failed (exit {result.exit_code}): "
                f"{result.stderr.decode(errors='replace')[:500]}"
            )
        try:
            width, height = _png_dimensions(result.stdout)
        except ValueError as error:
            raise RuntimeError(str(error)) from error
        image = ImageInput(
            media_type="image/png",
            file=InlineFile(content_base64=base64.b64encode(result.stdout).decode("ascii")),
        )
        ack = {
            "ok": True,
            "action": "screenshot",
            "width": width,
            "height": height,
            "bytes": len(result.stdout),
            "sha256": hashlib.sha256(result.stdout).hexdigest(),
        }
        return ToolCallResult(json.dumps(ack), image=image)

    async def _click(self, arguments: dict[str, JsonValue]) -> ToolCallResult:
        if set(arguments) != {"x", "y"} or isinstance(arguments.get("x"), bool) or isinstance(arguments.get("y"), bool):
            return _error(
                f"click requires integer x in [0, {self.state.width - 1}] and y in [0, {self.state.height - 1}]"
            )
        x, y = arguments["x"], arguments["y"]
        if not isinstance(x, int) or not isinstance(y, int):
            return _error("click requires integer x and y coordinates")
        if not (0 <= x < self.state.width and 0 <= y < self.state.height):
            return _error(f"click coordinates ({x}, {y}) are outside the {self.state.width}x{self.state.height} desktop")
        result = await self.machine.run(
            Command(
                ("xdotool", "mousemove", str(x), str(y), "click", "1"),
                env=self._display_env,
                timeout=COMMAND_TIMEOUT,
            )
        )
        self._check_result("click", result)
        return ToolCallResult(json.dumps({"ok": True, "action": "click", "x": x, "y": y}))

    async def _key(self, arguments: dict[str, JsonValue]) -> ToolCallResult:
        if set(arguments) != {"keys"} or not isinstance(arguments.get("keys"), str):
            return _error("key requires one string keys argument")
        try:
            key = Key.model_validate(arguments)
        except ValidationError as error:
            return _error(f"key arguments are invalid: {error.errors()[0].get('msg', 'invalid keys')}")
        result = await self.machine.run(
            Command(("xdotool", "key", "--clearmodifiers", key.keys), env=self._display_env, timeout=COMMAND_TIMEOUT)
        )
        self._check_result("key", result)
        return ToolCallResult(json.dumps({"ok": True, "action": "key", "keys": key.keys}))

    async def _type_text(self, arguments: dict[str, JsonValue]) -> ToolCallResult:
        if set(arguments) != {"text"} or not isinstance(arguments.get("text"), str):
            return _error("type_text requires one string text argument")
        try:
            text = Text.model_validate(arguments)
        except ValidationError as error:
            return _error(f"type_text arguments are invalid: {error.errors()[0].get('msg', 'invalid text')}")
        if "\x00" in text.text:
            return _error("type_text cannot send a NUL character")
        result = await self.machine.run(
            Command(
                ("xdotool", "type", "--clearmodifiers", "--", text.text),
                env=self._display_env,
                timeout=COMMAND_TIMEOUT,
            )
        )
        self._check_result("type_text", result)
        return ToolCallResult(json.dumps({"ok": True, "action": "type_text", "characters": len(text.text)}))

    @staticmethod
    def _check_result(name: str, result: Result) -> None:
        if result.exit_code != 0:
            raise RuntimeError(
                f"Desktop {name} failed (exit {result.exit_code}): {result.stderr.decode(errors='replace')[:500]}"
            )

    async def close(self) -> None:
        pass


class DesktopProvider:
    """Serve screenshots and typed input for ``desktop-v1`` requirements on the task machine."""

    def tools(self, requirement: ProviderRequirement) -> tuple[FunctionDefinition, ...]:
        return desktop_tools(_desktop_state(requirement))

    async def open(self, context: ToolContext) -> DesktopSession:
        if context.machine is None:
            raise ValueError("Desktop tools require a task machine")
        return DesktopSession(context.machine, _desktop_state(context.requirement))
