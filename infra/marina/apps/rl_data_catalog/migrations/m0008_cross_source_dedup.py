# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Store the verified cross-source dedup snapshot each load was measured against.

The catalog reports a load's unique task count beside its raw count, so the
snapshot's totals and per-source counts need a home in the served database. The
tables live in ``server.dedup`` because the sync script writes them through the
same statements the server reads them with, and every statement there runs on
Postgres and on a local SQLite copy.
"""

from sqlalchemy import Connection

from ..server.dedup import apply_dedup_schema  # noqa: TID252


def upgrade(connection: Connection) -> None:
    """Create the dedup tables when they are absent."""
    apply_dedup_schema(connection)
