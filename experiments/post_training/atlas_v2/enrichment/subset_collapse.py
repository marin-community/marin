# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Async enrichment: fold subset sources the verified cross-source duplicate map already covers.

``cross_source_overlap`` elects a canonical parent per measured overlap component and stores the
result in ``atlas_v2_duplicate_groups``. This feed reads the durable duplicate map instead: every
non-canonical task row names the canonical source that already holds it, so a source whose parent
holds at least :data:`taskcompendium.source_fingerprints.CONTAINMENT_COLLAPSE_THRESHOLD` of its
tasks is a subset or near-subset of that parent and folds under it.

The stored rows keep the relation vocabulary and group ids the interface already collapses and
nests with. Existing overlap groups survive: only the sources this map folds are re-parented, so a
measured partial overlap still nests while exact and near containment is decided by the map.
"""

import hashlib
import json
from collections import Counter
from collections.abc import Sequence
from typing import Any

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.source_fingerprints import (
    CONTAINMENT_COLLAPSE_THRESHOLD,
    RELATION_CANONICAL_PARENT,
    RELATION_CROSS_SOURCE_OVERLAP,
    CollapsedSource,
    SourceContainment,
    collapse_contained_sources,
    duplicate_group_id,
)

from experiments.post_training.atlas_v2.db import AtlasDb
from experiments.post_training.atlas_v2.models import (
    DuplicateGroupMember,
    IntegrityError,
)

DUPLICATE_MAP_COLUMNS: tuple[str, ...] = ("member_source_id", "canonical_source_id", "is_canonical")
"""Columns the fold reads; projecting them keeps a wide duplicate map out of memory."""


def _digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def read_verified_duplicate_map(prefix: str, expected_sha256: str) -> dict[str, dict[str, int]]:
    """Read a duplicate map and return each source's duplicate tasks by canonical owner.

    Args:
        prefix: Snapshot directory holding ``manifest.json``, ``duplicate_map.parquet`` and
            ``source_stats.parquet``.
        expected_sha256: Digest the map must have in its manifest and in its bytes.

    Returns:
        Every member source's duplicate tasks keyed by canonical owner source id.

    Raises:
        IntegrityError: A digest or a required artifact does not match the verified snapshot.
    """
    base = StoragePath(prefix)
    manifest = json.loads((base / "manifest.json").read_text())
    if manifest.get("duplicate_map_sha256") != expected_sha256:
        raise IntegrityError(
            f"manifest records duplicate map {manifest.get('duplicate_map_sha256')!r}, expected {expected_sha256!r}"
        )
    raw = (base / "duplicate_map.parquet").read_bytes()
    if (actual := _digest(raw)) != expected_sha256:
        raise IntegrityError(f"duplicate map at {base / 'duplicate_map.parquet'} hashes to {actual!r}")
    table = pq.read_table(pa.BufferReader(raw), columns=list(DUPLICATE_MAP_COLUMNS))
    members = table.filter(pc.invert(pc.fill_null(table["is_canonical"], False)))
    grouped = (
        members.select(["member_source_id", "canonical_source_id"])
        .group_by(["member_source_id", "canonical_source_id"])
        .aggregate([("canonical_source_id", "count")])
    )
    owners: dict[str, dict[str, int]] = {}
    for row in grouped.to_pylist():
        owners.setdefault(str(row["member_source_id"]), {})[str(row["canonical_source_id"])] = int(
            row["canonical_source_id_count"]
        )
    return owners


def read_source_stats(prefix: str) -> dict[str, int]:
    """Read each scanned source's raw task count from the snapshot's ``source_stats.parquet``."""
    with (StoragePath(prefix) / "source_stats.parquet").open("rb") as f:
        rows = pq.read_table(f, columns=["source_id", "raw_task_count"]).to_pylist()
    return {str(row["source_id"]): int(row["raw_task_count"]) for row in rows}


def compute_subset_collapse(
    prefix: str,
    duplicate_map_sha256: str,
    *,
    threshold: float = CONTAINMENT_COLLAPSE_THRESHOLD,
) -> tuple[CollapsedSource, ...]:
    """Return the sources the verified duplicate map folds into a canonical parent."""
    owners = read_verified_duplicate_map(prefix, duplicate_map_sha256)
    containments = [
        SourceContainment(
            source_id=source_id,
            raw_task_count=raw_task_count,
            duplicate_owner_counts=owners.get(source_id, {}),
        )
        for source_id, raw_task_count in sorted(read_source_stats(prefix).items())
    ]
    return collapse_contained_sources(containments, threshold=threshold)


def merge_collapse_members(
    collapsed: Sequence[CollapsedSource],
    existing: Sequence[DuplicateGroupMember],
) -> list[DuplicateGroupMember]:
    """Re-parent the folded sources while keeping the catalog's other overlap groups.

    A folded source leaves whatever group it was in, because this map's exact task attribution is
    the authority for containment. Groups left with fewer than two members disappear; the map's
    parent gains the ``canonical_parent`` row when its group is new.
    """
    superseded = {source.source_id for source in collapsed}
    members: dict[tuple[str, str], DuplicateGroupMember] = {
        (member.group_id, member.source_id): member for member in existing if member.source_id not in superseded
    }
    for parent in sorted({source.parent_source_id for source in collapsed}):
        group_id = duplicate_group_id(parent)
        members.setdefault(
            (group_id, parent),
            DuplicateGroupMember(
                group_id=group_id,
                source_id=parent,
                parent_source_id=None,
                overlap_fraction=1.0,
                relation=RELATION_CANONICAL_PARENT,
            ),
        )
    for source in collapsed:
        group_id = duplicate_group_id(source.parent_source_id)
        members[group_id, source.source_id] = DuplicateGroupMember(
            group_id=group_id,
            source_id=source.source_id,
            parent_source_id=source.parent_source_id,
            overlap_fraction=source.containment_share,
            relation=RELATION_CROSS_SOURCE_OVERLAP,
        )
    sizes = Counter(group_id for group_id, _ in members)
    return [members[key] for key in sorted(members) if sizes[key[0]] >= 2]


def run_subset_collapse(
    *,
    db: AtlasDb,
    prefix: str,
    duplicate_map_sha256: str,
    threshold: float = CONTAINMENT_COLLAPSE_THRESHOLD,
) -> tuple[CollapsedSource, ...]:
    """Fold the map's subset sources into their canonical parents and store the groups."""
    collapsed = compute_subset_collapse(prefix, duplicate_map_sha256, threshold=threshold)
    with db.transaction() as tx:
        merged = merge_collapse_members(collapsed, tx.list_overlap_group_members())
        tx.replace_overlap_group_members(merged)
    return collapsed


def collapse_report(collapsed: Sequence[CollapsedSource]) -> list[dict[str, Any]]:
    """The folded sources with the share and rule that folded each one."""
    return [
        {
            "source_id": source.source_id,
            "parent_source_id": source.parent_source_id,
            "raw_task_count": source.raw_task_count,
            "duplicate_task_count": source.duplicate_task_count,
            "duplicate_share": source.duplicate_share,
            "containment_share": source.containment_share,
            "rule": source.rule.value,
        }
        for source in collapsed
    ]
