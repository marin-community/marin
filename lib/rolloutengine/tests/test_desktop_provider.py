# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The desktop-v1 provider, multimodal tool observations, and text-only transport preflight."""

import base64
import hashlib
import json
import re
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar

import jinja2
import pytest
from shellbox.image import InlineFile
from shellbox.machine import Command, ExitReason, Result
from taskcompendium.models import (
    ConversationInput,
    EnvironmentRequirements,
    FunctionDefinition,
    ImageInput,
    ProviderRequirement,
    TextMessage,
)

from rolloutengine.chat_template import MARIN_CHAT_TEMPLATE
from rolloutengine.completion import CompletionModel
from rolloutengine.harness.core import UnsupportedTask
from rolloutengine.harness.desktop import DesktopProvider, DesktopState, desktop_tools
from rolloutengine.harness.providers import DEFAULT_TOOL_PROVIDERS
from rolloutengine.harness.shell import ShellHarness, ToolCallResult, ToolContext
from rolloutengine.models import DESKTOP_ACTION_INTERFACE
from rolloutengine.test_support import (
    SHELL,
    ReplayModel,
    arithmetic_task,
    engine,
    rollout_limits,
    rollout_spec,
    tool_call,
)

pytestmark = pytest.mark.asyncio

PNG_HEADER = b"\x89PNG\r\n\x1a\n" + b"\x00\x00\x00\rIHDR" + struct.pack(">II", 1024, 768) + b"\x00" * 16
PNG_BYTES = PNG_HEADER + b"fixture-png-payload"
DESKTOP_STATE = DesktopState(display=":0", width=1024, height=768)
DESKTOP_REQUIREMENT = ProviderRequirement(
    action_interface=DESKTOP_ACTION_INTERFACE,
    initial_state=DESKTOP_STATE.model_dump(),
)
DESKTOP_TOOLS = desktop_tools(DESKTOP_STATE)
DESKTOP_TASK_UPDATE = {
    "labels": {"interaction_mode": "desktop"},
    "interaction_tools": DESKTOP_TOOLS,
}
DESKTOP_HARNESS = {SHELL: ShellHarness(command_timeout=None, tools={DESKTOP_ACTION_INTERFACE: DesktopProvider()})}

VIEW_TOOL = FunctionDefinition(
    name="view",
    description="Observe the fixture image.",
    parameters={"type": "object", "properties": {}, "additionalProperties": False},
)


def exited(stdout: bytes = b"", *, exit_code: int = 0, stderr: bytes = b"", truncated: bool = False) -> Result:
    return Result(exit_code, stdout, stderr, truncated, False, ExitReason.EXITED)


@dataclass
class FakeMachine:
    results: list[Result] = field(default_factory=list)
    commands: list[Command] = field(default_factory=list)

    async def run(self, command: Command) -> Result:
        self.commands.append(command)
        if not self.results:
            raise AssertionError("unexpected machine command")
        return self.results.pop(0)

    async def upload(self, source: Path, target: str) -> None:
        raise NotImplementedError

    async def download(self, source: str, target: Path) -> None:
        raise NotImplementedError

    async def close(self) -> None:
        pass


def desktop_task(**update):
    task_update = {
        **DESKTOP_TASK_UPDATE,
        "environment_requirements": EnvironmentRequirements(tool_providers={"desktop": DESKTOP_REQUIREMENT}),
        **update,
    }
    return arithmetic_task(**task_update)


async def test_desktop_provider_advertises_the_four_pinned_tools_and_requires_a_machine():
    provider = DesktopProvider()
    assert provider.tools(DESKTOP_REQUIREMENT) == DESKTOP_TOOLS
    assert tuple(tool.name for tool in DESKTOP_TOOLS) == ("screenshot", "click", "key", "type_text")
    with pytest.raises(ValueError, match="task machine"):
        await provider.open(ToolContext(None, DESKTOP_REQUIREMENT))


async def test_desktop_provider_advertises_click_bounds_from_the_declared_screen():
    wide = ProviderRequirement(
        action_interface=DESKTOP_ACTION_INTERFACE,
        initial_state={"display": ":0", "width": 1280, "height": 800},
    )

    screenshot, click, _, _ = DesktopProvider().tools(wide)

    bounds = click.parameters["properties"]
    assert (bounds["x"]["maximum"], bounds["y"]["maximum"]) == (1279, 799)
    assert "1280 by 800" in screenshot.description


async def test_desktop_screenshot_returns_a_png_data_uri_and_persisted_hash():
    machine = FakeMachine([exited(PNG_BYTES)])
    session = await DesktopProvider().open(ToolContext(machine, DESKTOP_REQUIREMENT))

    result = await session.call("screenshot", {})

    assert result.image is not None
    assert result.image.media_type == "image/png"
    assert result.image.data_url() == "data:image/png;base64," + base64.b64encode(PNG_BYTES).decode("ascii")
    ack = json.loads(result.content)
    assert ack == {
        "ok": True,
        "action": "screenshot",
        "width": 1024,
        "height": 768,
        "bytes": len(PNG_BYTES),
        "sha256": hashlib.sha256(PNG_BYTES).hexdigest(),
    }
    [command] = machine.commands
    assert command.argv == ("scrot", "-o", "-")
    assert command.env == {"DISPLAY": ":0"}
    assert command.output_limit_bytes >= len(PNG_BYTES)


async def test_desktop_click_key_and_type_text_run_xdotool_on_display_zero():
    machine = FakeMachine([exited(), exited(), exited()])
    session = await DesktopProvider().open(ToolContext(machine, DESKTOP_REQUIREMENT))

    clicked = await session.call("click", {"x": 3, "y": 7})
    keyed = await session.call("key", {"keys": "ctrl+s"})
    typed = await session.call("type_text", {"text": "-n hello world"})

    assert json.loads(clicked.content) == {"ok": True, "action": "click", "x": 3, "y": 7}
    assert json.loads(keyed.content) == {"ok": True, "action": "key", "keys": "ctrl+s"}
    assert json.loads(typed.content) == {"ok": True, "action": "type_text", "characters": len("-n hello world")}
    assert [command.argv for command in machine.commands] == [
        ("xdotool", "mousemove", "3", "7", "click", "1"),
        ("xdotool", "key", "--clearmodifiers", "ctrl+s"),
        ("xdotool", "type", "--clearmodifiers", "--", "-n hello world"),
    ]
    assert all(command.env == {"DISPLAY": ":0"} for command in machine.commands)


@pytest.mark.parametrize(
    "arguments",
    [
        {"x": -1, "y": 0},
        {"x": 0, "y": -1},
        {"x": 1024, "y": 0},
        {"x": 0, "y": 768},
        {"x": 1.5, "y": 0},
        {"x": True, "y": 0},
        {"x": 0},
        {"x": 0, "y": 0, "button": 2},
    ],
)
async def test_desktop_click_rejects_out_of_bounds_and_malformed_coordinates(arguments):
    machine = FakeMachine()
    session = await DesktopProvider().open(ToolContext(machine, DESKTOP_REQUIREMENT))

    result = await session.call("click", arguments)

    assert "error" in json.loads(result.content)
    assert machine.commands == []


async def test_desktop_click_uses_the_declared_screen_size():
    requirement = ProviderRequirement(
        action_interface=DESKTOP_ACTION_INTERFACE,
        initial_state={"display": ":0", "width": 800, "height": 600},
    )
    machine = FakeMachine([exited()])
    session = await DesktopProvider().open(ToolContext(machine, requirement))

    rejected = await session.call("click", {"x": 800, "y": 0})
    accepted = await session.call("click", {"x": 799, "y": 599})

    assert "error" in json.loads(rejected.content)
    assert json.loads(accepted.content)["x"] == 799
    assert [command.argv for command in machine.commands] == [("xdotool", "mousemove", "799", "599", "click", "1")]


@pytest.mark.parametrize(
    "name,arguments",
    [
        ("key", {"keys": "ctrl+shift;rm -rf"}),
        ("key", {"keys": "a" * 49}),
        ("key", {"key": "Return"}),
        ("type_text", {"text": ""}),
        ("type_text", {"text": "x" * 4097}),
        ("type_text", {"text": "bad\x00text"}),
        ("type_text", {"value": "text"}),
        ("screenshot", {"full": True}),
        ("unknown", {}),
    ],
)
async def test_desktop_rejects_malformed_input_without_running_commands(name, arguments):
    machine = FakeMachine()
    session = await DesktopProvider().open(ToolContext(machine, DESKTOP_REQUIREMENT))

    result = await session.call(name, arguments)

    assert "error" in json.loads(result.content)
    assert machine.commands == []


@pytest.mark.parametrize(
    "result,match",
    [
        (exited(exit_code=1, stderr=b"scrot failed"), "Desktop screenshot failed"),
        (exited(b"not a png"), "not a PNG"),
        (exited(PNG_BYTES, truncated=True), "Desktop screenshot failed"),
    ],
)
async def test_desktop_screenshot_failures_raise_with_context(result, match):
    machine = FakeMachine([result])
    session = await DesktopProvider().open(ToolContext(machine, DESKTOP_REQUIREMENT))

    with pytest.raises(RuntimeError, match=match):
        await session.call("screenshot", {})


async def test_shell_harness_accepts_registered_desktop_v1_and_rejects_missing_provider():
    task = desktop_task()
    limits = rollout_limits()

    ShellHarness(command_timeout=None, tools={DESKTOP_ACTION_INTERFACE: DesktopProvider()}).check(task, limits)
    ShellHarness(command_timeout=None, tools=DEFAULT_TOOL_PROVIDERS).check(task, limits)
    with pytest.raises(UnsupportedTask, match="desktop-v1"):
        ShellHarness(command_timeout=None).check(task, limits)
    with pytest.raises(UnsupportedTask, match="desktop-v1"):
        ShellHarness(command_timeout=None, tools={}).check(task, limits)


async def test_shell_harness_rejects_a_desktop_label_without_the_provider():
    task = arithmetic_task(labels={"interaction_mode": "desktop"}, interaction_tools=DESKTOP_TOOLS)
    with pytest.raises(UnsupportedTask, match="desktop-v1"):
        ShellHarness(command_timeout=None).check(task, rollout_limits())


@dataclass
class ImageProvider:
    def tools(self, requirement: ProviderRequirement) -> tuple[FunctionDefinition, ...]:
        return (VIEW_TOOL,)

    async def open(self, context: ToolContext):
        class Session:
            async def call(self, name: str, arguments: dict[str, Any]) -> ToolCallResult:
                assert (name, arguments) == ("view", {})
                return ToolCallResult(
                    json.dumps({"ok": True}),
                    image=ImageInput(
                        media_type="image/png",
                        file=InlineFile(content_base64=base64.b64encode(PNG_BYTES).decode("ascii")),
                    ),
                )

            async def close(self) -> None:
                pass

        return Session()


@dataclass
class PlainProvider:
    def tools(self, requirement: ProviderRequirement) -> tuple[FunctionDefinition, ...]:
        return (VIEW_TOOL,)

    async def open(self, context: ToolContext):
        class Session:
            async def call(self, name: str, arguments: dict[str, Any]) -> ToolCallResult:
                return ToolCallResult("plain observation")

            async def close(self) -> None:
                pass

        return Session()


def image_provider_task() -> Any:
    return arithmetic_task(
        environment_requirements=EnvironmentRequirements(
            tool_providers={"image": ProviderRequirement(action_interface="image/v1", initial_state=None)}
        ),
        interaction_tools=(VIEW_TOOL,),
    )


async def test_image_tool_result_adds_an_image_url_user_message_and_grades():
    provider = ImageProvider()
    model = ReplayModel(
        [
            tool_call("view", {}, call_id="view-1"),
            {"role": "assistant", "content": "12"},
        ]
    )

    graded = await engine(
        model, harnesses={SHELL: ShellHarness(command_timeout=None, tools={"image/v1": provider})}
    ).run_task(rollout_spec(image_provider_task()))

    messages = model.requests[1].messages
    assert messages[-2] == {"role": "tool", "tool_call_id": "view-1", "content": json.dumps({"ok": True})}
    assert messages[-1] == {
        "role": "user",
        "content": [
            {"type": "text", "text": "Image returned by view (view-1)."},
            {
                "type": "image_url",
                "image_url": {"url": "data:image/png;base64," + base64.b64encode(PNG_BYTES).decode("ascii")},
            },
        ],
    }
    assert (graded.grade.reward, graded.grade.status.value) == (1.0, "graded")


async def test_text_only_tool_result_observations_remain_plain_tool_messages():
    provider = PlainProvider()
    model = ReplayModel(
        [
            tool_call("view", {}, call_id="view-1"),
            {"role": "assistant", "content": "12"},
        ]
    )

    graded = await engine(
        model, harnesses={SHELL: ShellHarness(command_timeout=None, tools={"image/v1": provider})}
    ).run_task(rollout_spec(image_provider_task()))

    messages = model.requests[1].messages
    assert messages[-1] == {"role": "tool", "tool_call_id": "view-1", "content": "plain observation"}
    assert graded.grade.reward == 1.0


@dataclass
class TextOnlyTransport:
    supports_images: ClassVar[bool] = False
    requests: list[Any] = field(default_factory=list)

    async def complete(self, request: Any):
        self.requests.append(request)
        raise AssertionError("preflight must reject a text-only transport before any model request")


async def test_desktop_mode_task_rejects_a_text_only_transport_at_preflight():
    model = TextOnlyTransport()
    task = desktop_task(
        environment_requirements=EnvironmentRequirements(tool_providers={"desktop": DESKTOP_REQUIREMENT})
    )

    with pytest.raises(UnsupportedTask, match="text-only"):
        await engine(model, harnesses=DESKTOP_HARNESS).run_task(rollout_spec(task))
    assert model.requests == []


async def test_context_image_input_rejects_a_text_only_transport_at_preflight():
    model = TextOnlyTransport()
    image = ImageInput(
        media_type="image/png",
        file=InlineFile(content_base64=base64.b64encode(PNG_BYTES).decode("ascii")),
    )
    task = arithmetic_task(
        context=ConversationInput(
            events=(TextMessage(role="user", content="Describe this screenshot.", image_inputs=(image,)),)
        )
    )

    with pytest.raises(UnsupportedTask, match="text-only"):
        await engine(model).run_task(rollout_spec(task))
    assert model.requests == []


async def test_completion_transport_rejects_image_content_blocks_before_any_request():
    model = CompletionModel(client=object(), model="fixture")
    request = type(
        "Request",
        (),
        {
            "continuation": None,
            "messages": (
                {
                    "role": "user",
                    "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}],
                },
            ),
        },
    )()
    with pytest.raises(ValueError, match="text-only"):
        await model(request)


def _render_template(messages: list[dict[str, Any]]) -> str:
    template = re.sub(r"\{%-?\s*(?:generation|endgeneration)\s*-?%\}", "", MARIN_CHAT_TEMPLATE)
    rendered = (
        jinja2.Environment()
        .from_string(template)
        .render(messages=messages, bos_token="<|begin_of_text|>", add_generation_prompt=False)
    )
    return rendered


async def test_chat_template_keeps_text_only_tool_results_unchanged_and_preserves_image_blocks():
    tool_call_message = {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": "call-1",
                "type": "function",
                "function": {"name": "screenshot", "arguments": "{}"},
            }
        ],
    }
    text_only = _render_template(
        [
            {"role": "user", "content": "Describe it."},
            tool_call_message,
            {"role": "tool", "tool_call_id": "call-1", "content": "plain result"},
        ]
    )
    assert '<tool_response name="screenshot">plain result</tool_response>' in text_only

    text_blocks = _render_template(
        [
            {
                "role": "tool",
                "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}],
            }
        ]
    )
    assert ">ab</tool_response>" in text_blocks

    image_url = "data:image/png;base64,AAAA"
    multimodal = _render_template(
        [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Screenshot: "},
                    {"type": "image_url", "image_url": {"url": image_url}},
                ],
            }
        ]
    )
    assert "Screenshot: " in multimodal
    assert "image_url" in multimodal
    assert image_url in multimodal
