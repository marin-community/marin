# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Deployment shutdown retains ownership of late machine starts."""

import asyncio

import pytest
from shellbox.backends.docker.machine import DockerMachine, DockerMachineFactory
from shellbox.context import ShellboxContext
from shellbox.machine import DockerImage, MachineSpec


@pytest.mark.asyncio
@pytest.mark.parametrize("fails", [False, True], ids=["started", "startup_failed"])
async def test_context_drains_a_machine_start_that_finishes_after_cancellation(fails):
    started = asyncio.Event()
    finish_start = asyncio.Event()
    close_count = 0

    class LateMachine(DockerMachine):
        async def close(self) -> None:
            nonlocal close_count
            close_count += 1

    class Factory(DockerMachineFactory):
        async def create(self, spec: MachineSpec) -> LateMachine:
            started.set()
            await finish_start.wait()
            if fails:
                raise RuntimeError("Provider could not start a machine")
            return LateMachine("fixture", spec)

    context = ShellboxContext((Factory(),))

    async def run() -> None:
        async with context.allocate_machine(MachineSpec(DockerImage("fixture"))):
            pytest.fail("A cancelled startup must not hand a machine to the caller")

    async with context:
        attempt = asyncio.create_task(run())
        await started.wait()
        attempt.cancel()
        with pytest.raises(asyncio.CancelledError):
            await attempt
        try:
            with pytest.raises(TimeoutError):
                await context.close(timeout=0)
        finally:
            finish_start.set()

    assert close_count == (0 if fails else 1)
