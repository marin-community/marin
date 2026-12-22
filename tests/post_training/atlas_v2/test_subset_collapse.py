# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The verified cross-source duplicate map folds subset sources into their canonical parent."""

import hashlib
import json
from pathlib import Path
from uuid import uuid4

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from click.testing import CliRunner
from sqlalchemy import create_engine
from taskcompendium.source_fingerprints import CollapsedSource, CollapseRule

from experiments.post_training.atlas_v2.cli import cli
from experiments.post_training.atlas_v2.db import LocalAtlasDb, top_level_source_counts
from experiments.post_training.atlas_v2.enrichment.subset_collapse import (
    compute_subset_collapse,
    merge_collapse_members,
    read_verified_duplicate_map,
    run_subset_collapse,
)
from experiments.post_training.atlas_v2.models import (
    DuplicateGroupMember,
    IntegrityError,
    SnapshotSourceInput,
    SourceStatus,
)
from infra.marina.apps.rl_data_catalog.server.atlas_v2_bridge import duplicate_group_counts

MAP_DIGEST = "0903fc704cf3349ca9b36e4a51d0be49794240fd50c5fe880955cbc49da46132"


def write_snapshot(
    prefix: Path,
    stats: list[tuple[str, int]],
    members: list[tuple[str, str]],
    *,
    digest_override: str | None = None,
) -> str:
    """Write a verified-shaped snapshot; ``members`` pairs each duplicate task's member and owner."""
    prefix.mkdir(parents=True, exist_ok=True)
    rows = [
        {"cluster_id": f"c{index}", "canonical_source_id": owner, "member_source_id": member, "is_canonical": False}
        for index, (member, owner) in enumerate(members)
    ]
    buffer = pa.BufferOutputStream()
    pq.write_table(pa.Table.from_pylist(rows), buffer, compression="zstd")
    raw = buffer.getvalue().to_pybytes()
    (prefix / "duplicate_map.parquet").write_bytes(raw)
    digest = hashlib.sha256(raw).hexdigest()
    pq.write_table(
        pa.Table.from_pylist([{"source_id": source_id, "raw_task_count": raw_count} for source_id, raw_count in stats]),
        prefix / "source_stats.parquet",
    )
    (prefix / "manifest.json").write_text(
        json.dumps({"duplicate_map_sha256": digest_override or digest, "duplicate_map_uri": str(prefix)})
    )
    return digest


def test_the_map_folds_a_near_subset_and_reads_it_by_canonical_owner(tmp_path: Path) -> None:
    prefix = tmp_path / "snapshot"
    digest = write_snapshot(
        prefix,
        [("parent", 1_000), ("subset", 100), ("shared", 200)],
        [("subset", "parent")] * 100 + [("shared", "parent")] * 190,
    )

    owners = read_verified_duplicate_map(str(prefix), digest)
    collapsed = compute_subset_collapse(str(prefix), digest)

    assert owners["subset"] == {"parent": 100}
    assert [(source.source_id, source.parent_source_id, source.rule) for source in collapsed] == [
        ("shared", "parent", CollapseRule.CONTAINMENT),
        ("subset", "parent", CollapseRule.CONTAINMENT),
    ]
    assert collapsed[0].containment_share == pytest.approx(0.95)


def test_the_reader_refuses_a_map_whose_bytes_or_manifest_disagree_with_the_digest(tmp_path: Path) -> None:
    prefix = tmp_path / "snapshot"
    digest = write_snapshot(prefix, [("parent", 10)], [("child", "parent")])
    with pytest.raises(IntegrityError, match=MAP_DIGEST):
        read_verified_duplicate_map(str(prefix), MAP_DIGEST)

    manifest_prefix = tmp_path / "manifest"
    write_snapshot(manifest_prefix, [("parent", 10)], [("child", "parent")], digest_override=MAP_DIGEST)
    with pytest.raises(IntegrityError):
        read_verified_duplicate_map(str(manifest_prefix), digest)


def test_a_folded_source_leaves_its_measured_group_and_the_other_groups_survive() -> None:
    existing = [
        DuplicateGroupMember(
            group_id="overlap:measured",
            source_id="measured",
            parent_source_id=None,
            overlap_fraction=1.0,
            relation="canonical_parent",
        ),
        DuplicateGroupMember(
            group_id="overlap:measured",
            source_id="shared-source",
            parent_source_id="measured",
            overlap_fraction=0.6,
            relation="cross_source_overlap",
        ),
        DuplicateGroupMember(
            group_id="overlap:measured",
            source_id="subset",
            parent_source_id="measured",
            overlap_fraction=0.8,
            relation="cross_source_overlap",
        ),
    ]
    collapsed = [
        CollapsedSource(
            source_id="subset",
            parent_source_id="parent",
            raw_task_count=100,
            duplicate_task_count=100,
            containment_share=1.0,
            rule=CollapseRule.CONTAINMENT,
        )
    ]

    merged = {(member.group_id, member.source_id): member for member in merge_collapse_members(collapsed, existing)}

    assert merged[("overlap:measured", "shared-source")].relation == "cross_source_overlap"
    assert ("overlap:measured", "subset") not in merged
    assert merged[("overlap:parent", "parent")].relation == "canonical_parent"
    assert merged[("overlap:parent", "subset")].parent_source_id == "parent"
    assert merged[("overlap:parent", "subset")].overlap_fraction == 1.0


def test_a_group_that_loses_every_child_disappears() -> None:
    existing = [
        DuplicateGroupMember(
            group_id="overlap:old",
            source_id="old",
            parent_source_id=None,
            overlap_fraction=1.0,
            relation="canonical_parent",
        ),
        DuplicateGroupMember(
            group_id="overlap:old",
            source_id="child",
            parent_source_id="old",
            overlap_fraction=0.7,
            relation="cross_source_overlap",
        ),
    ]
    collapsed = [
        CollapsedSource(
            source_id="child",
            parent_source_id="bigger",
            raw_task_count=100,
            duplicate_task_count=100,
            containment_share=1.0,
            rule=CollapseRule.CONTAINMENT,
        )
    ]

    merged = merge_collapse_members(collapsed, existing)

    assert {member.group_id for member in merged} == {"overlap:bigger"}


def test_the_cli_folds_the_map_and_reports_each_folded_source(tmp_path: Path) -> None:
    prefix = tmp_path / "snapshot"
    digest = write_snapshot(prefix, [("parent", 1_000), ("subset", 100)], [("subset", "parent")] * 100)
    db_path = tmp_path / "atlas.db"
    local = LocalAtlasDb(db_path)
    with local.transaction() as tx:
        tx.replace_overlap_group_members(
            [
                DuplicateGroupMember(
                    group_id="overlap:measured",
                    source_id="measured",
                    parent_source_id=None,
                    overlap_fraction=1.0,
                    relation="canonical_parent",
                ),
                DuplicateGroupMember(
                    group_id="overlap:measured",
                    source_id="sibling",
                    parent_source_id="measured",
                    overlap_fraction=0.7,
                    relation="cross_source_overlap",
                ),
            ]
        )

    result = CliRunner().invoke(
        cli,
        ["enrich-collapse", "--dsn", f"sqlite:///{db_path}", "--prefix", str(prefix), "--duplicate-map-sha256", digest],
    )

    assert result.exit_code == 0, result.output
    report = json.loads(result.output)
    assert report["collapsed_sources"] == 1
    assert report["collapsed"][0]["parent_source_id"] == "parent"
    assert report["collapsed"][0]["rule"] == "containment_share>=0.95"
    groups = {(member.group_id, member.source_id) for member in local.list_overlap_group_members()}
    assert ("overlap:measured", "sibling") in groups
    assert ("overlap:parent", "subset") in groups
    engine = create_engine(f"sqlite:///{db_path}")
    with engine.connect() as connection:
        assert duplicate_group_counts(connection) == {"collapsed_sources": 2, "duplicate_groups": 2}
    engine.dispose()


def test_snapshot_counts_exclude_available_sources_a_group_folds() -> None:
    inputs = [
        SnapshotSourceInput(
            source_id="parent",
            status=SourceStatus.AVAILABLE.value,
            exclusion_reason=None,
            replacement_source_id=None,
            final_tasks_uri="s3://tasks/parent",
            final_tasks_sha256="0" * 64,
            final_task_count=1_000,
            commit_receipt_id=str(uuid4()),
            valid_receipts={},
        ),
        SnapshotSourceInput(
            source_id="subset",
            status=SourceStatus.AVAILABLE.value,
            exclusion_reason=None,
            replacement_source_id=None,
            final_tasks_uri="s3://tasks/subset",
            final_tasks_sha256="1" * 64,
            final_task_count=100,
            commit_receipt_id=str(uuid4()),
            valid_receipts={},
            duplicate_group_id="overlap:parent",
            parent_source_id="parent",
            overlap_fraction=1.0,
            relation="cross_source_overlap",
        ),
    ]

    counts = top_level_source_counts(inputs)

    assert counts["available_sources"] == 1
    assert counts["total_tasks"] == 1_000


def test_the_fold_is_idempotent_on_a_local_catalog_copy(tmp_path: Path) -> None:
    prefix = tmp_path / "snapshot"
    digest = write_snapshot(prefix, [("parent", 1_000), ("subset", 100)], [("subset", "parent")] * 100)
    local = LocalAtlasDb(tmp_path / "atlas.db")

    for _ in range(2):
        run_subset_collapse(db=local, prefix=str(prefix), duplicate_map_sha256=digest)

    groups = local.list_overlap_group_members()
    assert sorted((member.group_id, member.source_id, member.parent_source_id) for member in groups) == [
        ("overlap:parent", "parent", None),
        ("overlap:parent", "subset", "parent"),
    ]
