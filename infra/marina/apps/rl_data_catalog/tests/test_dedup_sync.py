# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The sync command proves a dedup artifact before it loads it into a catalog copy."""

import hashlib
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from sqlalchemy import create_engine

from infra.marina.apps.rl_data_catalog.server.dedup import dedup_source_counts, dedup_status_fields
from infra.marina.apps.rl_data_catalog.sync_dedup import read_snapshot, sync

LOAD_ID = "be53bdcc1e324438561efaf5dec5d063d7b130b7d5a4dc4e2ace465da7e6395a"
SOURCE_STATS = (
    {
        "source_id": "Marin:a",
        "raw_task_count": 1000,
        "unique_task_count": 900,
        "duplicate_task_count": 100,
        "exact_duplicate_count": 80,
        "subset_duplicate_count": 20,
    },
    {
        "source_id": "Marin:b",
        "raw_task_count": 500,
        "unique_task_count": 400,
        "duplicate_task_count": 100,
        "exact_duplicate_count": 60,
        "subset_duplicate_count": 40,
    },
)
MANIFEST: dict[str, object] = {
    "load_id": LOAD_ID,
    "canonical_rule_version": "v1",
    "raw_total_tasks": 1500,
    "unique_total_tasks": 1300,
    "total_duplicate_tasks": 200,
    "exact_duplicate_tasks": 140,
    "subset_duplicate_tasks": 60,
    "duplicate_map_uri": "s3://bucket/cross_source_dedup/load/duplicate_map.parquet",
    "sources_scanned": 2,
    "cluster_member_rows": 2,
    "overlapping_source_pairs": 1,
}


def write_artifact(root: Path, manifest: dict[str, object] = MANIFEST) -> str:
    """Write a snapshot shaped like the verified artifact and return its duplicate-map digest."""
    root.mkdir(parents=True, exist_ok=True)
    # Member rows name the canonical owner of each duplicate task; the command verifies the bytes it hashes.
    member_rows = [
        {
            "cluster_id": f"c{index}",
            "canonical_source_id": owner,
            "member_source_id": member,
            "is_canonical": False,
        }
        for index, (member, owner) in enumerate([("Marin:b", "Marin:a")] * 100)
    ]
    pq.write_table(pa.Table.from_pylist(member_rows), root / "duplicate_map.parquet")
    digest = hashlib.sha256((root / "duplicate_map.parquet").read_bytes()).hexdigest()
    pq.write_table(pa.Table.from_pylist(list(SOURCE_STATS)), root / "source_stats.parquet")
    (root / "manifest.json").write_text(json.dumps({**manifest, "duplicate_map_sha256": digest}))
    return digest


def test_the_command_loads_a_verified_snapshot_into_a_local_catalog_copy(tmp_path: Path) -> None:
    digest = write_artifact(tmp_path / "snapshot")
    dsn = f"sqlite:///{tmp_path / 'catalog.db'}"
    snapshot = read_snapshot(str(tmp_path / "snapshot"), digest)

    dry_run = sync(snapshot, dsn=dsn, load_id=LOAD_ID, dry_run=True)
    engine = create_engine(dsn)
    with engine.connect() as connection:
        assert dedup_status_fields(connection, LOAD_ID) is None

    summary = sync(snapshot, dsn=dsn, load_id=LOAD_ID, dry_run=False)
    with engine.connect() as connection:
        status = dedup_status_fields(connection, LOAD_ID)
        per_source = dedup_source_counts(connection, LOAD_ID)
    engine.dispose()

    assert dry_run["dry_run"] is True and dry_run["unique_total_tasks"] == 1300
    assert summary["sources"] == 2
    assert status is not None
    assert (status.total_tasks, status.raw_total_tasks) == (1300, 1500)
    assert (status.duplicate_tasks_exact, status.duplicate_tasks_subset) == (140, 60)
    assert status.dedup_map_uri == MANIFEST["duplicate_map_uri"]
    assert per_source["Marin:a"].unique_task_count == 900
    assert per_source["Marin:b"].duplicate_task_count == 100
    # A fifth of Marin:b is duplicated, well under the fold threshold, so nothing collapses.
    assert (summary["collapsed_sources"], summary["duplicate_groups"]) == (0, 0)


def test_the_command_refuses_a_map_that_does_not_match_the_expected_digest(tmp_path: Path) -> None:
    write_artifact(tmp_path / "snapshot")

    with pytest.raises(ValueError, match="manifest records duplicate map"):
        read_snapshot(str(tmp_path / "snapshot"), "0" * 64)


def test_the_command_refuses_totals_the_per_source_rows_contradict(tmp_path: Path) -> None:
    write_artifact(tmp_path / "snapshot", {**MANIFEST, "raw_total_tasks": 1501})

    with pytest.raises(ValueError, match="raw_total_tasks is 1501"):
        read_snapshot(str(tmp_path / "snapshot"), _digest(tmp_path / "snapshot"))


def _digest(root: Path) -> str:
    return hashlib.sha256((root / "duplicate_map.parquet").read_bytes()).hexdigest()
