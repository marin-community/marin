# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Read the shared Daytona sandbox inventory for account operations."""

import contextlib
import logging
from datetime import UTC, datetime

from daytona import AsyncDaytona, AsyncSandbox, ListSandboxesQuery, SandboxListSortDirection, SandboxListSortField

INVENTORY_REQUEST_TIMEOUT = 30.0
INVENTORY_READ_ATTEMPTS = 3

logger = logging.getLogger(__name__)


def _inventory_query(created_before: datetime) -> ListSandboxesQuery:
    """Read a stable slice: newest first, only sandboxes that existed when the read started.

    An unordered listing shifts pages while trial sandboxes are created and deleted, so a
    sandbox can appear on two pages. Creation order puts sandboxes created during the read
    ahead of the cursor, and ``created_at_before`` keeps them out of it entirely; a sandbox
    that does not exist yet cannot be stale, so neither choice omits a candidate.
    """
    return ListSandboxesQuery(
        sort=SandboxListSortField.CREATEDAT,
        order=SandboxListSortDirection.DESC,
        created_at_before=created_before,
    )


def _identity(sandbox: AsyncSandbox) -> tuple[str | None, str | None]:
    """Return the attributes that must never change for one sandbox ID."""
    return sandbox.organization_id, sandbox.target


async def _read_inventory(client: AsyncDaytona) -> tuple[list[AsyncSandbox], set[str]]:
    """Return one record per sandbox ID plus the IDs whose organization or region disagreed.

    Report a bad row only after the full listing is read.
    """
    records: dict[str, AsyncSandbox] = {}
    conflicts = set()
    failure: Exception | None = None
    query = _inventory_query(datetime.now(UTC))
    listing = client.list(query, request_timeout=INVENTORY_REQUEST_TIMEOUT)
    async with contextlib.aclosing(listing):
        # The SDK keeps an OpenTelemetry span open across the listing's yields.
        # Abandoning the generator finalizes the span in another asyncio task,
        # where its ``current_context`` token reset fails and hides the row error.
        async for sandbox in listing:
            try:
                previous = records.get(sandbox.id)
                if previous is not None and _identity(previous) != _identity(sandbox):
                    conflicts.add(sandbox.id)
                records[sandbox.id] = sandbox
            except Exception as error:  # pylint: disable=broad-exception-caught
                if failure is None:
                    failure = error
    if failure is not None:
        raise failure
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
