# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Verify that desktop actions reach the display declared by the task."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from rolloutengine.harness.shell import ToolContext
from rolloutengine.models import ModelRequest, ModelTurn
from shellbox.machine import Command, ExitReason, Machine, Result
from taskcompendium.models import ProviderRequirement

from experiments.seed_rollouts.agentic import runner
from experiments.seed_rollouts.agentic.office_desktop import (
    INTERFACE,
    OfficeDesktopProvider,
    desktop_request_image_limit,
    office_desktop_model,
    task_declares_office_desktop,
)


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


@pytest.mark.asyncio
async def test_desktop_model_applies_endpoint_image_cap():
    prompt = {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:prompt"}}]}
    screenshots = tuple(
        {
            "role": "user",
            "content": [
                {"type": "text", "text": f"Image returned by screenshot (call_{index})."},
                {"type": "image_url", "image_url": {"url": f"data:screenshot-{index}"}},
            ],
        }
        for index in range(10)
    )
    request = ModelRequest((prompt, *screenshots), {"max_tokens": 512})
    response = ModelTurn({"role": "assistant", "content": "Done"}, (), (), None, "stop", "Done", {})
    transport = AsyncMock(return_value=response)

    turn = await office_desktop_model(transport, image_limit=8)(request)

    submitted = transport.await_args.args[0]
    images = [
        part["image_url"]["url"]
        for message in submitted.messages
        for part in message["content"]
        if part["type"] == "image_url"
    ]
    assert images == ["data:prompt", *(f"data:screenshot-{index}" for index in range(3, 10))]
    assert len(images) == 8
    assert turn.metadata["desktop_screenshots_omitted"] == 3


@pytest.mark.parametrize(
    ("labels", "expected"),
    [
        (("/serve/teacher-deepseek", "deepseek-v4.1-flash-1214"), 16),
        (("/serve/teacher-hy4", "hy4-nvfp4-h100"), 8),
        (("/serve/teacher-muse", "teacher-hy4-nvfp4-h100"), 8),
    ],
)
def test_desktop_request_image_limit_per_endpoint(labels, expected) -> None:
    assert desktop_request_image_limit(*labels) == expected


def test_task_declares_office_desktop_from_tool_providers() -> None:
    requirement = ProviderRequirement(action_interface=INTERFACE, initial_state=None)
    office = SimpleNamespace(environment_requirements=SimpleNamespace(tool_providers={INTERFACE: requirement}))
    other = SimpleNamespace(environment_requirements=SimpleNamespace(tool_providers={}))
    assert task_declares_office_desktop(office)
    assert not task_declares_office_desktop(other)


def test_shard_uses_office_desktop_for_any_office_task(monkeypatch) -> None:
    requirement = ProviderRequirement(action_interface=INTERFACE, initial_state=None)
    office = SimpleNamespace(environment_requirements=SimpleNamespace(tool_providers={INTERFACE: requirement}))
    plain = SimpleNamespace(environment_requirements=SimpleNamespace(tool_providers={}))
    rows = {"office": {"POOL_TASK_KEY": "office"}, "plain": {"POOL_TASK_KEY": "plain"}}
    monkeypatch.setattr(runner.shards, "read_seed_rows", lambda pool, keys: rows)
    monkeypatch.setattr(
        runner.shards,
        "seed_task_spec",
        lambda row, shard, source_row: office if row["POOL_TASK_KEY"] == "office" else plain,
    )
    shard = SimpleNamespace(pool="pool", task_keys=("plain", "office"), shard_id="shard")
    assert runner.shard_uses_office_desktop(shard)
    only_plain = SimpleNamespace(pool="pool", task_keys=("plain",), shard_id="shard")
    assert not runner.shard_uses_office_desktop(only_plain)
