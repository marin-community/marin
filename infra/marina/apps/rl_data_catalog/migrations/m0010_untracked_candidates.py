# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Add the untracked-candidate tables the Atlas view serves.

A candidate is a source the catalog holds no row for in any status. Each seeded
snapshot names one source row per candidate and one load row that carries the
per-input reconciliation counts; the API serves only the newest load.
"""

from sqlalchemy import Connection, text

CANDIDATES = "atlas_v2_untracked_candidates"
LOADS = "atlas_v2_untracked_candidate_loads"

DDL = (
    f"""
    CREATE TABLE IF NOT EXISTS {CANDIDATES} (
        candidate_id TEXT PRIMARY KEY,
        name TEXT NOT NULL,
        source_key TEXT NOT NULL,
        origin_url TEXT,
        proposed_use TEXT NOT NULL,
        rationale TEXT NOT NULL,
        provenance TEXT NOT NULL,
        seed_load_id TEXT NOT NULL,
        created_at TIMESTAMPTZ NOT NULL DEFAULT now()
    )
    """,
    f"CREATE INDEX IF NOT EXISTS {CANDIDATES}_seed ON {CANDIDATES} (seed_load_id)",
    f"""
    CREATE TABLE IF NOT EXISTS {LOADS} (
        load_seq BIGSERIAL UNIQUE NOT NULL,
        load_id TEXT PRIMARY KEY,
        atlas_load_id TEXT,
        atlas_main_commit TEXT,
        summary JSONB NOT NULL,
        created_at TIMESTAMPTZ NOT NULL DEFAULT now()
    )
    """,
)


def upgrade(connection: Connection) -> None:
    """Create the candidate tables on a catalog database that predates them."""
    for statement in DDL:
        connection.execute(text(statement))
