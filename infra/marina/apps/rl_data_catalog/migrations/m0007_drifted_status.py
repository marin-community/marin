# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Admit the Drifted source status and record the drift caveat beside it.

An ``Available`` source whose declaration changed keeps serving the task
release it last committed, so the registry needs a status for it and the frozen
loads need the metadata that names its entry stage and changed components.
Every statement is idempotent: the migration re-runs safely against a database
that already widened the constraint or added the columns.
"""

from sqlalchemy import Connection, text

REGISTRY = "atlas_v2_source_registry"
LOADS = "atlas_v2_loads"
LOAD_SOURCES = "atlas_v2_load_sources"

DRIFT_COLUMNS = (
    (REGISTRY, "drift_json", "JSONB"),
    (LOAD_SOURCES, "drift_json", "JSONB"),
    (LOADS, "drifted_sources", "INTEGER NOT NULL DEFAULT 0"),
)


def _column_exists(connection: Connection, table: str, column: str) -> bool:
    return (
        connection.execute(
            text(
                "SELECT 1 FROM information_schema.columns "
                "WHERE table_schema = current_schema() AND table_name = :table AND column_name = :column"
            ),
            {"table": table, "column": column},
        ).first()
        is not None
    )


def _status_check_definitions(connection: Connection) -> list[tuple[str, str]]:
    """Named CHECK constraints on the registry table that constrain its status column."""
    return [
        (str(row[0]), str(row[1]))
        for row in connection.execute(
            text(
                """
        SELECT c.conname, pg_get_constraintdef(c.oid)
        FROM pg_constraint c
        JOIN pg_class t ON t.oid = c.conrelid
        JOIN pg_namespace n ON n.oid = t.relnamespace
        WHERE c.contype = 'c' AND t.relname = :table AND n.nspname = current_schema()
        """
            ),
            {"table": REGISTRY},
        )
        if "status" in str(row[1])
    ]


def _widen_status_check(connection: Connection) -> None:
    """Recreate the registry status CHECK so it admits 'Drifted'."""
    for name, definition in _status_check_definitions(connection):
        if "Drifted" in definition:
            continue
        connection.execute(text(f'ALTER TABLE {REGISTRY} DROP CONSTRAINT "{name}"'))
        connection.execute(
            text(
                f"ALTER TABLE {REGISTRY} ADD CONSTRAINT \"{name}\" CHECK (status IN "
                "('Pending', 'Available', 'Drifted', 'Excluded', 'Deprecated', 'Removed'))"
            )
        )


def upgrade(connection: Connection) -> None:
    """Widen the registry status constraint and add the drift metadata columns."""
    _widen_status_check(connection)
    for table, column, definition in DRIFT_COLUMNS:
        if _column_exists(connection, table, column):
            continue
        connection.execute(text(f"ALTER TABLE {table} ADD COLUMN {column} {definition}"))
