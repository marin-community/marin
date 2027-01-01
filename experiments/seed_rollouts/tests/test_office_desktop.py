# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Verify that desktop actions reach the display declared by the task."""

from unittest.mock import AsyncMock

import pytest
from rolloutengine.harness.shell import ToolContext
from rolloutengine.models import ModelRequest, ModelTurn
from shellbox.machine import Command, ExitReason, Machine, Result
from taskcompendium.models import ProviderRequirement

from experiments.seed_rollouts.agentic.office_desktop import INTERFACE, OfficeDesktopProvider, office_desktop_model


@pytest.mark.asyncio
@pytest.mark.parametrize(("initial_state", "display"), [(None, ":99"), ({"display": ":0"}, ":0")])
async def test_click_reaches_task_display(initial_state, display) -> None:
    machine = AsyncMock(spec=Machine)
    machine.run.return_value = Result(0, b"", b"", False, False, ExitReason.EXITED)
    requirement = ProviderRequirement(action_interface=INTERFACE, initial_state=initial_state)
    session = await OfficeDesktopProvider().open(ToolContext(machine, requirement))

    await session.call("click", {"x": 40, "y": 60})

    machine.run.assert_awaited_once_with(
        Command(
            ("xdotool", "mousemove", "40", "60", "click", "1"),
            env={"DISPLAY": display},
            timeout=45,
            output_limit_bytes=900_000,
        )
    )


@pytest.mark.asyncio
async def test_desktop_model_keeps_recent_screenshots_and_reuses_the_original_trace():
    prompt = {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:prompt"}}]}
    screenshots = tuple(
        {
            "role": "user",
            "content": [
                {"type": "text", "text": f"Image returned by screenshot (call_{index})."},
                {"type": "image_url", "image_url": {"url": f"data:screenshot-{index}"}},
            ],
        }
        for index in range(18)
    )
    request = ModelRequest((prompt, *screenshots), {"max_tokens": 512})
    response = ModelTurn({"role": "assistant", "content": "Done"}, (), (), None, "stop", "Done", {})
    transport = AsyncMock(return_value=response)

    turn = await office_desktop_model(transport)(request)

    submitted = transport.await_args.args[0]
    images = [
        part["image_url"]["url"]
        for message in submitted.messages
        for part in message["content"]
        if part["type"] == "image_url"
    ]
    assert images == ["data:prompt", *(f"data:screenshot-{index}" for index in range(3, 18))]
    assert submitted.options == request.options
    assert submitted.messages[1]["content"][0] == screenshots[0]["content"][0]
    assert all(message["content"][1]["type"] == "image_url" for message in screenshots)
    assert turn.metadata["desktop_screenshots_omitted"] == 3
