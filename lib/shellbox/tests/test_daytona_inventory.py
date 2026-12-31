# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Check inventory reads over pages that repeat sandbox IDs."""

import asyncio
from datetime import UTC, datetime
from types import SimpleNamespace

import pytest

pytest.importorskip("daytona")

from daytona import SandboxListSortDirection, SandboxListSortField
from shellbox.backends.daytona.inventory import INVENTORY_READ_ATTEMPTS, inventory_sandboxes


def sandbox(
    identifier: str,
    *,
    organization_id: str = "org",
    target: str = "us",
    state: str = "started",
    updated_at: str = "2026-12-26T00:00:00Z",
) -> SimpleNamespace:
    return SimpleNamespace(
        id=identifier, organization_id=organization_id, target=target, state=state, updated_at=updated_at
    )


class PagedClient:
    """Serve SDK-style pages, one pass of pages per read, repeating the last pass."""

    def __init__(self, *passes: tuple[tuple[object, ...], ...]):
        self._passes = passes
        self.reads = 0
        self.queries = []

    def list(self, query=None, **_kwargs):
        pages = self._passes[min(self.reads, len(self._passes) - 1)]
        self.reads += 1
        self.queries.append(query)

        async def iterate():
            for page in pages:
                for row in page:
                    yield row

        return iterate()


def test_inventory_reads_a_stable_slice_of_the_listing():
    before = datetime.now(UTC)
    client = PagedClient(((sandbox("one"),),))

    asyncio.run(inventory_sandboxes(client))

    (query,) = client.queries
    assert query.sort is SandboxListSortField.CREATEDAT
    assert query.order is SandboxListSortDirection.DESC
    assert before <= query.created_at_before <= datetime.now(UTC)


def test_overlapping_pages_report_each_id_once_with_its_latest_record():
    stale = sandbox("shared", state="started", updated_at="2026-12-26T00:00:00Z")
    fresh = sandbox("shared", state="destroying", updated_at="2026-12-26T01:00:00Z")
    client = PagedClient(((sandbox("first"), stale), (fresh, sandbox("last"))))

    sandboxes = asyncio.run(inventory_sandboxes(client))

    assert [row.id for row in sandboxes] == ["first", "shared", "last"]
    assert next(row for row in sandboxes if row.id == "shared").updated_at == fresh.updated_at
    assert client.reads == 1


def test_disagreeing_organization_retries_then_fails():
    client = PagedClient(((sandbox("moved"),), (sandbox("moved", organization_id="other"),)))

    with pytest.raises(ValueError, match="organization or region"):
        asyncio.run(inventory_sandboxes(client))

    assert client.reads == INVENTORY_READ_ATTEMPTS


def test_transient_disagreement_recovers_on_a_later_read():
    client = PagedClient(
        ((sandbox("moved", target="us"),), (sandbox("moved", target="eu"),)),
        ((sandbox("moved"), sandbox("steady")),),
    )

    sandboxes = asyncio.run(inventory_sandboxes(client))

    assert [row.id for row in sandboxes] == ["moved", "steady"]
    assert client.reads == 2
