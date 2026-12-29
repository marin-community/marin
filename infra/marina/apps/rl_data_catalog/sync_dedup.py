# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Load one verified cross-source dedup snapshot into the served catalog database.

The catalog reports unique task counts only for a load whose dedup snapshot it
holds. This command verifies a snapshot against the digest recorded in its own
manifest and an expected digest, cross-checks its totals against the per-source
rows, and stores the result for one load. Every statement also runs on a local
SQLite copy, so the same command proves itself against a throwaway database
before it touches the served catalog.

    uv run python -m infra.marina.apps.rl_data_catalog.sync_dedup \
        --dsn "$ATLAS_DSN" --load-id "$LOAD_ID" \
        --prefix s3://marin-us-east-02a/marin/rl-data/atlas/cross_source_dedup/"$LOAD_ID" \
        --expected-sha256 0903fc704cf3349ca9b36e4a51d0be49794240fd50c5fe880955cbc49da46132
"""

import argparse
import hashlib
import json
import logging
import sys
from collections.abc import Sequence
from dataclasses import dataclass, fields
from typing import Any

import pyarrow.parquet as pq
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath
from sqlalchemy import create_engine

from .server.dedup import DedupTotals, SourceDedupCounts, apply_dedup_schema, load_dedup_snapshot

LOGGER = logging.getLogger(__name__)

DIGEST_CHUNK_BYTES = 8 * 1024 * 1024
TOTAL_COLUMN: dict[str, str] = {
    "raw_total_tasks": "raw_task_count",
    "unique_total_tasks": "unique_task_count",
    "exact_duplicate_tasks": "exact_duplicate_count",
    "subset_duplicate_tasks": "subset_duplicate_count",
}
"""Each manifest total and the ``source_stats.parquet`` column it must equal the sum of."""


@dataclass(frozen=True)
class DedupSnapshot:
    """One verified snapshot: the totals and every per-source row."""

    totals: DedupTotals
    source_stats: tuple[SourceDedupCounts, ...]


def _file_sha256(path: StoragePath) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(DIGEST_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def read_snapshot(prefix: str, expected_sha256: str) -> DedupSnapshot:
    """Read a snapshot from ``prefix`` and prove it is the artifact the caller expects.

    Args:
        prefix: Directory holding ``manifest.json``, ``duplicate_map.parquet`` and
            ``source_stats.parquet``.
        expected_sha256: Digest the duplicate map must have.

    Returns:
        The manifest totals and the per-source rows.

    Raises:
        ValueError: A digest, a column, or a total does not match the artifact.
    """
    base = StoragePath(prefix)
    manifest = json.loads((base / "manifest.json").read_text())
    _require(
        manifest.get("duplicate_map_sha256") == expected_sha256,
        f"manifest records duplicate map {manifest.get('duplicate_map_sha256')!r}, expected {expected_sha256!r}",
    )
    actual = _file_sha256(base / "duplicate_map.parquet")
    _require(
        actual == expected_sha256,
        f"duplicate map at {base / 'duplicate_map.parquet'} hashes to {actual!r}, expected {expected_sha256!r}",
    )

    with (base / "source_stats.parquet").open("rb") as f:
        rows = pq.read_table(f).to_pylist()
    _require(bool(rows), "source_stats.parquet has no rows")
    names = tuple(field.name for field in fields(SourceDedupCounts))
    source_stats = tuple(SourceDedupCounts(**{name: row[name] for name in names}) for row in rows)
    totals = DedupTotals(
        raw_total_tasks=manifest["raw_total_tasks"],
        unique_total_tasks=manifest["unique_total_tasks"],
        exact_duplicate_tasks=manifest["exact_duplicate_tasks"],
        subset_duplicate_tasks=manifest["subset_duplicate_tasks"],
        duplicate_map_uri=manifest["duplicate_map_uri"],
        duplicate_map_sha256=expected_sha256,
    )
    for total, column in TOTAL_COLUMN.items():
        measured = sum(getattr(row, column) for row in source_stats)
        _require(
            measured == getattr(totals, total),
            f"manifest {total} is {getattr(totals, total)}, but source_stats.parquet sums to {measured}",
        )
    return DedupSnapshot(totals=totals, source_stats=source_stats)


def sync(snapshot: DedupSnapshot, *, dsn: str, load_id: str, dry_run: bool) -> dict[str, Any]:
    """Store one verified snapshot for ``load_id``; with ``dry_run`` prove the database accepts it."""
    engine = create_engine(dsn)
    try:
        with engine.begin() as connection:
            apply_dedup_schema(connection)
            load_dedup_snapshot(connection, load_id=load_id, totals=snapshot.totals, source_stats=snapshot.source_stats)
            if dry_run:
                connection.rollback()
    finally:
        engine.dispose()
    return {
        "load_id": load_id,
        "dry_run": dry_run,
        "sources": len(snapshot.source_stats),
        **{name: getattr(snapshot.totals, name) for name in TOTAL_COLUMN},
        "dedup_map_uri": snapshot.totals.duplicate_map_uri,
    }


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="Load a verified cross-source dedup snapshot into the catalog.")
    parser.add_argument("--dsn", required=True, help="Catalog database URL (postgresql:// or sqlite:///...).")
    parser.add_argument("--load-id", required=True, help="Frozen load the snapshot was measured over.")
    parser.add_argument("--prefix", required=True, help="Snapshot directory (s3://... or a local path).")
    parser.add_argument("--expected-sha256", required=True, help="Digest the duplicate map must have.")
    parser.add_argument("--dry-run", action="store_true", help="Verify and apply, then roll back.")
    args = parser.parse_args(argv)

    if str(args.prefix).startswith("s3://"):
        configure_coreweave_s3()
    snapshot = read_snapshot(args.prefix, args.expected_sha256)
    summary = sync(snapshot, dsn=args.dsn, load_id=args.load_id, dry_run=args.dry_run)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
