# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Read the shared Daytona sandbox inventory for account operations."""

from daytona import AsyncDaytona, AsyncSandbox

INVENTORY_REQUEST_TIMEOUT = 30.0


async def inventory_sandboxes(client: AsyncDaytona) -> list[AsyncSandbox]:
    """Read every sandbox across all SDK result pages and account regions."""
    sandboxes = []
    seen = set()
    async for sandbox in client.list(request_timeout=INVENTORY_REQUEST_TIMEOUT):
        if sandbox.id in seen:
            raise ValueError("Repeated sandbox ID in paginated inventory; retry the reading")
        seen.add(sandbox.id)
        sandboxes.append(sandbox)
    return sandboxes
