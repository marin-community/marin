# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Project verified cross-source dedup counts onto the served catalog.

The dedup artifact ranks duplicate tasks over one frozen load: ``manifest.json``
carries the load totals and ``source_stats.parquet`` carries the per-source
counts. This module stores both so the served catalog can report unique task
counts beside the raw ones. Input field names are the artifact's own, so a sync
script passes the manifest and the parquet rows through without renaming.
"""

from collections.abc import Mapping, Sequence
from typing import Any

from sqlalchemy import text
from sqlalchemy.engine import Connection

DEDUP_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS atlas_dedup_loads (
    load_id TEXT PRIMARY KEY, raw_total_tasks BIGINT NOT NULL,
    unique_total_tasks BIGINT NOT NULL, duplicate_tasks_exact BIGINT NOT NULL,
    duplicate_tasks_subset BIGINT NOT NULL, dedup_map_uri TEXT NOT NULL,
    dedup_map_sha256 TEXT, synced_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS atlas_dedup_sources (
    load_id TEXT NOT NULL, source_id TEXT NOT NULL, raw_task_count BIGINT NOT NULL,
    unique_task_count BIGINT NOT NULL, duplicate_task_count BIGINT NOT NULL,
    exact_duplicate_count BIGINT NOT NULL, subset_duplicate_count BIGINT NOT NULL,
    PRIMARY KEY (load_id, source_id)
);
"""
"""Dedup tables. The DDL and every statement below run on Postgres and on a local SQLite copy."""

# Status fields the API reports for the active load; absent means null, never the raw count.
DEDUP_STATUS_FIELDS = (
    "total_tasks",
    "raw_total_tasks",
    "duplicate_tasks_exact",
    "duplicate_tasks_subset",
    "dedup_map_uri",
)

# source_stats.parquet columns written per source, in table order.
SOURCE_STAT_COLUMNS = (
    "source_id",
    "raw_task_count",
    "unique_task_count",
    "duplicate_task_count",
    "exact_duplicate_count",
    "subset_duplicate_count",
)


def apply_dedup_schema(connection: Connection) -> None:
    """Create the dedup tables when they are absent."""
    for statement in DEDUP_SCHEMA_SQL.split(";"):
        if statement.strip():
            connection.execute(text(statement))


def load_dedup_snapshot(
    connection: Connection,
    *,
    load_id: str,
    totals: Mapping[str, Any],
    source_stats: Sequence[Mapping[str, Any]],
) -> None:
    """Replace the dedup totals and per-source counts stored for one load.

    ``totals`` carries the ``manifest.json`` fields and ``source_stats`` the
    ``source_stats.parquet`` columns. The caller owns the transaction.

    Args:
        connection: Open connection to the catalog schema.
        load_id: Load the snapshot was measured over.
        totals: Manifest totals for the load.
        source_stats: One row of per-source counts per source.
    """
    connection.execute(
        text(
            """
            INSERT INTO atlas_dedup_loads (
                load_id, raw_total_tasks, unique_total_tasks, duplicate_tasks_exact,
                duplicate_tasks_subset, dedup_map_uri, dedup_map_sha256
            ) VALUES (
                :load_id, :raw_total_tasks, :unique_total_tasks, :exact_duplicate_tasks,
                :subset_duplicate_tasks, :duplicate_map_uri, :dedup_map_sha256
            ) ON CONFLICT (load_id) DO UPDATE SET
                raw_total_tasks = EXCLUDED.raw_total_tasks,
                unique_total_tasks = EXCLUDED.unique_total_tasks,
                duplicate_tasks_exact = EXCLUDED.duplicate_tasks_exact,
                duplicate_tasks_subset = EXCLUDED.duplicate_tasks_subset,
                dedup_map_uri = EXCLUDED.dedup_map_uri,
                dedup_map_sha256 = EXCLUDED.dedup_map_sha256,
                synced_at = CURRENT_TIMESTAMP
        """
        ),
        {
            "load_id": load_id,
            "raw_total_tasks": totals["raw_total_tasks"],
            "unique_total_tasks": totals["unique_total_tasks"],
            "exact_duplicate_tasks": totals["exact_duplicate_tasks"],
            "subset_duplicate_tasks": totals["subset_duplicate_tasks"],
            "duplicate_map_uri": totals["duplicate_map_uri"],
            "dedup_map_sha256": totals.get("dedup_map_sha256"),
        },
    )
    connection.execute(text("DELETE FROM atlas_dedup_sources WHERE load_id = :load_id"), {"load_id": load_id})
    if source_stats:
        connection.execute(
            text(
                """
                INSERT INTO atlas_dedup_sources (
                    load_id, source_id, raw_task_count, unique_task_count,
                    duplicate_task_count, exact_duplicate_count, subset_duplicate_count
                ) VALUES (
                    :load_id, :source_id, :raw_task_count, :unique_task_count,
                    :duplicate_task_count, :exact_duplicate_count, :subset_duplicate_count
                )
            """
            ),
            [{"load_id": load_id, **{column: row[column] for column in SOURCE_STAT_COLUMNS}} for row in source_stats],
        )


def dedup_status_fields(connection: Connection, load_id: str) -> dict[str, Any]:
    """Return the load's unique-task totals under the names the status route reports.

    Returns an empty mapping when the load has no dedup row, which leaves the
    caller to report the counts as unknown rather than guessing them.
    """
    row = (
        connection.execute(
            text(
                """
                SELECT unique_total_tasks, raw_total_tasks, duplicate_tasks_exact,
                    duplicate_tasks_subset, dedup_map_uri
                FROM atlas_dedup_loads WHERE load_id = :load_id
            """
            ),
            {"load_id": load_id},
        )
        .mappings()
        .one_or_none()
    )
    if row is None:
        return {}
    return {
        "total_tasks": row["unique_total_tasks"],
        "raw_total_tasks": row["raw_total_tasks"],
        "duplicate_tasks_exact": row["duplicate_tasks_exact"],
        "duplicate_tasks_subset": row["duplicate_tasks_subset"],
        "dedup_map_uri": row["dedup_map_uri"],
    }


def dedup_source_counts(connection: Connection, load_id: str) -> dict[str, dict[str, int]]:
    """Return each source's unique and duplicate task counts, keyed by source id.

    Sources without a dedup row are absent from the result, so callers report
    their counts as unknown instead of falling back to the raw count.
    """
    rows = connection.execute(
        text(
            """
            SELECT source_id, unique_task_count, duplicate_task_count
            FROM atlas_dedup_sources WHERE load_id = :load_id ORDER BY source_id
        """
        ),
        {"load_id": load_id},
    ).mappings()
    return {
        row["source_id"]: {
            "unique_task_count": row["unique_task_count"],
            "duplicate_task_count": row["duplicate_task_count"],
        }
        for row in rows
    }
