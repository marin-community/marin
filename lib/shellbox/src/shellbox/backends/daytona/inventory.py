# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Read the shared Daytona sandbox inventory for account operations."""

import logging

from daytona import AsyncDaytona, AsyncSandbox

INVENTORY_REQUEST_TIMEOUT = 30.0
INVENTORY_READ_ATTEMPTS = 3

logger = logging.getLogger(__name__)


def _identity(sandbox: AsyncSandbox) -> tuple[str | None, str | None]:
    """Return the attributes that must never change for one sandbox ID."""
    return sandbox.organization_id, sandbox.target


async def _read_inventory(client: AsyncDaytona) -> tuple[list[AsyncSandbox], set[str]]:
    """Read one pass of pages; return one record per ID plus IDs that disagree.

    The cursor walks a set that callers keep changing, so a sandbox can appear on
    two pages. The later record replaces the earlier one, so each ID is reported
    once with its newest state. A repeat whose organization or region disagrees
    cannot be resolved by recency and is reported as a conflict.
    """
    records: dict[str, AsyncSandbox] = {}
    conflicts = set()
    async for sandbox in client.list(request_timeout=INVENTORY_REQUEST_TIMEOUT):
        previous = records.get(sandbox.id)
        if previous is not None and _identity(previous) != _identity(sandbox):
            conflicts.add(sandbox.id)
        records[sandbox.id] = sandbox
    return list(records.values()), conflicts


async def inventory_sandboxes(client: AsyncDaytona) -> list[AsyncSandbox]:
    """Read every sandbox across all SDK result pages and account regions.

    Each ID is reported once, with the latest record when pages overlap, so a
    caller never selects or deletes one sandbox twice. A read whose repeated IDs
    disagree on organization or region is repeated up to
    ``INVENTORY_READ_ATTEMPTS`` times before raising.
    """
    conflicts: set[str] = set()
    for attempt in range(1, INVENTORY_READ_ATTEMPTS + 1):
        sandboxes, read_conflicts = await _read_inventory(client)
        if not read_conflicts:
            return sandboxes
        conflicts = read_conflicts
        logger.warning(
            "Daytona inventory read %d of %d disagreed on %d sandbox ID(s)",
            attempt,
            INVENTORY_READ_ATTEMPTS,
            len(conflicts),
        )
    raise ValueError(
        f"Daytona inventory disagreed on organization or region for {sorted(conflicts)} "
        f"after {INVENTORY_READ_ATTEMPTS} reads; retry the reading"
    )
