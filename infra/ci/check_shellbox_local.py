# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Require a working Local sandbox on CI workers."""

import asyncio

from shellbox.deployment import ShellboxConfig
from shellbox.machine import Backend, HostImage, MachineSpec


async def main() -> None:
    request = MachineSpec(HostImage(), startup_timeout=30)
    deployment = ShellboxConfig(order=(Backend.LOCAL,))
    async with deployment.context() as machines, machines.allocate_machine(request):
        pass


if __name__ == "__main__":
    asyncio.run(main())
