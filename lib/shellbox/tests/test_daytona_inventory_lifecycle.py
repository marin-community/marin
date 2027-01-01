# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Check the inventory reader finishes the SDK listing before reporting a bad row."""

from collections.abc import AsyncIterator

import pytest

pytest.importorskip("daytona")

from shellbox.backends.daytona.inventory import inventory_sandboxes


class _BadRow:
    @property
    def id(self) -> str:
        raise ValueError("bad row")


class _Row:
    def __init__(self, identifier: str):
        self.id = identifier
        self.organization_id = "org"
        self.target = "us"


class _Client:
    def __init__(self, rows: list[object], seen: list[int]):
        self._rows = rows
        self._seen = seen

    def list(self, query: object, request_timeout: float) -> AsyncIterator[object]:
        rows = self._rows
        seen = self._seen

        async def iterate() -> AsyncIterator[object]:
            for index, row in enumerate(rows):
                seen.append(index)
                yield row

        return iterate()


async def test_inventory_finishes_the_listing_before_reporting_a_bad_row():
    seen: list[int] = []

    with pytest.raises(ValueError, match="bad row"):
        await inventory_sandboxes(_Client([_Row("first"), _BadRow(), _Row("last")], seen))

    assert seen == [0, 1, 2]
