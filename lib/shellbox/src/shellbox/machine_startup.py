# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Machine startup budgets that exclude observable admission queues."""

import asyncio

from shellbox.machine import Machine, MachineFactory, MachineSpec
from shellbox.process_session import own_cleanup


async def wait_for_machine_start(
    creation: asyncio.Task[Machine], queue_released: asyncio.Future, timeout: float | None
) -> Machine:
    """Wait for admission, then bound the remaining machine startup work."""
    if timeout is None:
        return await asyncio.shield(creation)

    def resolve(_):
        if not queue_released.done():
            queue_released.set_result(None)

    creation.add_done_callback(resolve)
    await asyncio.wait({creation, queue_released}, return_when=asyncio.FIRST_COMPLETED)
    if creation.done():
        return creation.result()
    async with asyncio.timeout(timeout):
        return await asyncio.shield(creation)


async def _close_interrupted_start(creation: asyncio.Task[Machine]) -> None:
    try:
        machine = await creation
    except asyncio.CancelledError:
        return
    await machine.close()


async def create_machine(factory: MachineFactory, spec: MachineSpec) -> Machine:
    """Create a machine with its full startup budget after admission, owning interrupted starts."""
    released = asyncio.get_running_loop().create_future()
    creation = asyncio.create_task(factory.create(spec))
    creation.queue_released = released  # type: ignore[attr-defined]
    if not getattr(factory, "queues_starts", False):
        released.set_result(None)
    try:
        return await wait_for_machine_start(creation, released, spec.startup_timeout)
    except BaseException:
        creation.cancel()
        own_cleanup(_close_interrupted_start(creation))
        raise
