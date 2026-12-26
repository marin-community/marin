# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Key candidates by snapshot so a staged reload can hold two loads at once.

``marina apps table load`` appends rows with plain INSERTs, and a candidate keeps
its identity across snapshots because the id derives from the dataset identity.
Keying on the candidate alone therefore rejects the second load of a candidate
that changes its report digest. The primary key becomes ``(seed_load_id,
candidate_id)`` so a staged snapshot and the served snapshot coexist until the
load row switches; the API reads only the newest load row.
"""

from sqlalchemy import Connection, text

from ..untracked_candidates import CANDIDATES_TABLE  # noqa: TID252

SNAPSHOT_KEY = ("seed_load_id", "candidate_id")


def _primary_key_columns(connection: Connection, table: str) -> tuple[str, ...]:
    rows = connection.execute(
        text(
            """
            SELECT a.attname
            FROM pg_index i
            JOIN pg_class t ON t.oid = i.indrelid
            JOIN pg_namespace n ON n.oid = t.relnamespace
            JOIN unnest(i.indkey) WITH ORDINALITY AS k(attnum, ord) ON TRUE
            JOIN pg_attribute a ON a.attrelid = t.oid AND a.attnum = k.attnum
            WHERE i.indisprimary AND t.relname = :table AND n.nspname = current_schema()
            ORDER BY k.ord
            """
        ),
        {"table": table},
    ).all()
    return tuple(str(row[0]) for row in rows)


def upgrade(connection: Connection) -> None:
    """Widen the candidate primary key to the snapshot identity."""
    if _primary_key_columns(connection, CANDIDATES_TABLE) == SNAPSHOT_KEY:
        return
    connection.execute(text(f"ALTER TABLE {CANDIDATES_TABLE} DROP CONSTRAINT IF EXISTS {CANDIDATES_TABLE}_pkey"))
    connection.execute(
        text(f"ALTER TABLE {CANDIDATES_TABLE} ADD PRIMARY KEY (seed_load_id, candidate_id)")
    )
