# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Project verified cross-source dedup counts onto the served catalog.

The dedup artifact ranks duplicate tasks over one frozen load: ``manifest.json``
carries the totals and ``source_stats.parquet`` the per-source counts. This
module stores both for one load and reports them under the names the catalog
API publishes, which differ from the artifact's own field names:
``unique_total_tasks`` is served as ``total_tasks``, ``exact_duplicate_tasks``
and ``subset_duplicate_tasks`` as ``duplicate_tasks_exact`` and
``duplicate_tasks_subset``, and ``duplicate_map_uri`` as ``dedup_map_uri``.
"""

from collections.abc import Sequence
from dataclasses import asdict, dataclass, fields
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


@dataclass(frozen=True)
class DedupTotals:
    """One snapshot's totals, with the artifact's field names."""

    raw_total_tasks: int
    unique_total_tasks: int
    exact_duplicate_tasks: int
    subset_duplicate_tasks: int
    duplicate_map_uri: str
    duplicate_map_sha256: str | None = None


@dataclass(frozen=True)
class SourceDedupCounts:
    """One source's task counts, with ``source_stats.parquet``'s column names."""

    source_id: str
    raw_task_count: int
    unique_task_count: int
    duplicate_task_count: int
    exact_duplicate_count: int
    subset_duplicate_count: int


@dataclass(frozen=True)
class DedupStatus:
    """The dedup fields the status route publishes for a load."""

    total_tasks: int
    raw_total_tasks: int
    duplicate_tasks_exact: int
    duplicate_tasks_subset: int
    dedup_map_uri: str

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


DEDUP_STATUS_FIELDS: tuple[str, ...] = tuple(field.name for field in fields(DedupStatus))


def apply_dedup_schema(connection: Connection) -> None:
    """Create the dedup tables when they are absent."""
    for statement in DEDUP_SCHEMA_SQL.split(";"):
        if statement.strip():
            connection.execute(text(statement))


def load_dedup_snapshot(
    connection: Connection,
    *,
    load_id: str,
    totals: DedupTotals,
    source_stats: Sequence[SourceDedupCounts],
) -> None:
    """Replace the dedup totals and per-source counts stored for one load.

    The caller owns the transaction.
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
            "raw_total_tasks": totals.raw_total_tasks,
            "unique_total_tasks": totals.unique_total_tasks,
            "exact_duplicate_tasks": totals.exact_duplicate_tasks,
            "subset_duplicate_tasks": totals.subset_duplicate_tasks,
            "duplicate_map_uri": totals.duplicate_map_uri,
            "dedup_map_sha256": totals.duplicate_map_sha256,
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
            [{"load_id": load_id, **asdict(row)} for row in source_stats],
        )


def dedup_status_fields(connection: Connection, load_id: str) -> DedupStatus | None:
    """Return the load's unique-task totals under the names the status route reports.

    Returns ``None`` when the load has no dedup row, which leaves the caller to
    report the counts as unknown rather than guessing them.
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
        return None
    return DedupStatus(
        total_tasks=row["unique_total_tasks"],
        raw_total_tasks=row["raw_total_tasks"],
        duplicate_tasks_exact=row["duplicate_tasks_exact"],
        duplicate_tasks_subset=row["duplicate_tasks_subset"],
        dedup_map_uri=row["dedup_map_uri"],
    )


def dedup_source_counts(connection: Connection, load_id: str) -> dict[str, SourceDedupCounts]:
    """Return each source's counts keyed by source id; unsnapshotted sources are absent."""
    rows = connection.execute(
        text(
            """
            SELECT source_id, raw_task_count, unique_task_count, duplicate_task_count,
                exact_duplicate_count, subset_duplicate_count
            FROM atlas_dedup_sources WHERE load_id = :load_id ORDER BY source_id
        """
        ),
        {"load_id": load_id},
    ).mappings()
    names = tuple(field.name for field in fields(SourceDedupCounts))
    return {str(row["source_id"]): SourceDedupCounts(**{name: row[name] for name in names}) for row in rows}
