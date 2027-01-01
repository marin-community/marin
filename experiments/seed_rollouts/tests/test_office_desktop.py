# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Verify that desktop actions reach the display declared by the task."""

from unittest.mock import AsyncMock

import pytest
from rolloutengine.harness.shell import ToolContext
from shellbox.machine import Command, ExitReason, Machine, Result
from taskcompendium.models import ProviderRequirement

from experiments.seed_rollouts.agentic.office_desktop import INTERFACE, OfficeDesktopProvider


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
