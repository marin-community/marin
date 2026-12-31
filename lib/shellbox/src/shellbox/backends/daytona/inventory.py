# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Read the shared Daytona sandbox inventory for account operations."""

from daytona import AsyncDaytona, AsyncSandbox

INVENTORY_REQUEST_TIMEOUT = 30.0


class InventoryChangedError(ValueError):
    """The account inventory changed while reading its pages."""


async def inventory_sandboxes(client: AsyncDaytona) -> list[AsyncSandbox]:
    """Read every sandbox across all SDK result pages and account regions."""
    sandboxes = []
    seen = set()
    async for sandbox in client.list(request_timeout=INVENTORY_REQUEST_TIMEOUT):
        if sandbox.id in seen:
            raise InventoryChangedError("Repeated sandbox ID in paginated inventory; retry the reading")
        seen.add(sandbox.id)
        sandboxes.append(sandbox)
    return sandboxes
