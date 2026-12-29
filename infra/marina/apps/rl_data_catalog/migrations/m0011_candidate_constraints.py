# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Constrain candidate categorical columns and add the user-priority overrides.

The candidates table carries the priority seeded from the #12649 source queue;
user edits live in a dedicated table so replacing a seeded snapshot never
clobbers them. CHECK constraints keep arbitrary strings out of the API schema.
"""

from sqlalchemy import Connection, text

from ..untracked_candidates import (  # noqa: TID252
    CANDIDATES_TABLE,
    PRIORITIES_TABLE,
    CandidateInput,
    CandidatePriority,
    ProposedUse,
)

PROVENANCE_FUNCTION = "atlas_v2_untracked_provenance_valid"


def _sql_values(values: tuple[str, ...]) -> str:
    return ", ".join("'" + value.replace("'", "''") + "'" for value in values)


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


def _constraint_exists(connection: Connection, table: str, name: str) -> bool:
    return (
        connection.execute(
            text(
                """
                SELECT 1
                FROM pg_constraint c
                JOIN pg_class t ON t.oid = c.conrelid
                JOIN pg_namespace n ON n.oid = t.relnamespace
                WHERE c.contype = 'c' AND t.relname = :table
                  AND n.nspname = current_schema() AND c.conname = :name
                """
            ),
            {"table": table, "name": name},
        ).first()
        is not None
    )


def _add_check(connection: Connection, table: str, name: str, expression: str) -> None:
    if _constraint_exists(connection, table, name):
        return
    connection.execute(text(f"ALTER TABLE {table} ADD CONSTRAINT {name} CHECK ({expression})"))


def _provenance_function_sql() -> str:
    inputs = _sql_values(tuple(item.value for item in CandidateInput))
    return f"""
    CREATE OR REPLACE FUNCTION {PROVENANCE_FUNCTION}(raw TEXT)
    RETURNS BOOLEAN
    LANGUAGE plpgsql
    IMMUTABLE
    AS $$
    DECLARE
        parsed JSONB;
        item JSONB;
    BEGIN
        BEGIN
            parsed := raw::jsonb;
        EXCEPTION WHEN others THEN
            RETURN FALSE;
        END;
        IF jsonb_typeof(parsed) <> 'array' OR jsonb_array_length(parsed) = 0 THEN
            RETURN FALSE;
        END IF;
        FOR item IN SELECT value FROM jsonb_array_elements(parsed) LOOP
            IF jsonb_typeof(item) <> 'object' THEN
                RETURN FALSE;
            END IF;
            IF COALESCE(item->>'input', '') NOT IN ({inputs}) THEN
                RETURN FALSE;
            END IF;
            IF length(btrim(COALESCE(item->>'detail', ''))) = 0 THEN
                RETURN FALSE;
            END IF;
        END LOOP;
        RETURN TRUE;
    END;
    $$
    """


def upgrade(connection: Connection) -> None:
    """Add candidate priority storage, enum CHECKs and the provenance check."""
    if not _column_exists(connection, CANDIDATES_TABLE, "priority"):
        connection.execute(text(f"ALTER TABLE {CANDIDATES_TABLE} ADD COLUMN priority TEXT"))

    connection.execute(text(_provenance_function_sql()))

    uses = _sql_values(tuple(item.value for item in ProposedUse))
    _add_check(
        connection,
        CANDIDATES_TABLE,
        f"{CANDIDATES_TABLE}_proposed_use_check",
        f"proposed_use IN ({uses})",
    )
    priorities = _sql_values(tuple(item.value for item in CandidatePriority))
    _add_check(
        connection,
        CANDIDATES_TABLE,
        f"{CANDIDATES_TABLE}_priority_check",
        f"priority IS NULL OR priority IN ({priorities})",
    )
    _add_check(
        connection,
        CANDIDATES_TABLE,
        f"{CANDIDATES_TABLE}_provenance_check",
        f"{PROVENANCE_FUNCTION}(provenance)",
    )

    connection.execute(
        text(
            f"""
            CREATE TABLE IF NOT EXISTS {PRIORITIES_TABLE} (
                candidate_id TEXT PRIMARY KEY,
                priority TEXT,
                updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
            )
            """
        )
    )
    _add_check(
        connection,
        PRIORITIES_TABLE,
        f"{PRIORITIES_TABLE}_priority_check",
        f"priority IS NULL OR priority IN ({priorities})",
    )
