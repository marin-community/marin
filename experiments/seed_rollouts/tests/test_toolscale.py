# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
from typing import cast

import pytest
from rolloutengine.harness.shell import ToolContext
from shellbox.machine import Machine
from taskcompendium.models import ProviderRequirement

from experiments.seed_rollouts.agentic.toolscale import (
    CALL,
    CALLS_PATH,
    CATALOG,
    INSPECT,
    INTERFACE,
    RESPONSE_PATH,
    SUBMIT,
    ToolScaleProvider,
)


class RecordingMachine:
    def __init__(self) -> None:
        self.files: dict[str, bytes] = {}

    async def upload_files(self, files: tuple[tuple[str, bytes], ...]) -> None:
        self.files.update(files)


@pytest.mark.asyncio
async def test_fixture_is_revealed_only_through_successful_calls() -> None:
    machine = RecordingMachine()
    context = ToolContext(
        cast(Machine, machine),
        ProviderRequirement(
            action_interface=INTERFACE,
            initial_state={
                "task_id": "test",
                "domain": "inventory",
                "catalog": {"get_stock": {"arguments": ["color"]}},
                "candidates": {"color": ["blue", "green"]},
                "calls": [{"name": "get_stock", "arguments": {"color": "green"}, "evidence_id": "evidence-12"}],
                "assertions": ["There are four green items."],
            },
        ),
    )
    session = await ToolScaleProvider().open(context)
    lookups = (
        await session.call(CATALOG, {}),
        await session.call(INSPECT, {}),
        await session.call(CALL, {"operation": "get_stock", "arguments": {"color": "blue"}}),
    )
    assert all(
        "evidence-12" not in observation.content and "four green" not in observation.content for observation in lookups
    )
    hit = await session.call(CALL, {"operation": "get_stock", "arguments": {"color": "green"}})
    record = json.loads(hit.content)
    assert record["evidence_id"] == "evidence-12"
    assert record["facts"] == {"source_assertion": "There are four green items."}
    assert not machine.files
    assert (await session.call(SUBMIT, {"response": "There are four green items. [evidence-12]"})).done
    assert json.loads(machine.files[CALLS_PATH]) == record
    assert machine.files[RESPONSE_PATH] == b"There are four green items. [evidence-12]"
