# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Collapse subset and near-subset sources under the canonical parent the duplicate map elected.

The catalog already folds duplicate sources through ``atlas_v2_duplicate_groups``: one row per
group member carries the canonical ``parent_source_id``, the member's ``overlap_fraction`` and the
``canonical_parent`` / ``cross_source_overlap`` relation, and the interface nests non-canonical
members under their parent. This module writes that same table from the verified cross-source
duplicate map, so a source whose tasks its parent already holds stops being a top-level row by code.
"""

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

from sqlalchemy import text
from sqlalchemy.engine import Connection
from taskcompendium.source_fingerprints import (
    RELATION_CANONICAL_PARENT,
    RELATION_CROSS_SOURCE_OVERLAP,
    CollapsedSource,
    duplicate_group_id,
)

COLLAPSE_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS atlas_v2_duplicate_groups (
    group_id TEXT NOT NULL, source_id TEXT NOT NULL, parent_source_id TEXT,
    overlap_fraction DOUBLE PRECISION NOT NULL, relation TEXT NOT NULL,
    computed_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (group_id, source_id)
);
CREATE INDEX IF NOT EXISTS atlas_v2_duplicate_groups_source_idx
    ON atlas_v2_duplicate_groups (source_id);
"""
"""The duplicate-group table the live catalog folds rows with. The DDL also runs on a local SQLite copy."""


@dataclass(frozen=True)
class GroupMember:
    """One stored duplicate-group row."""

    group_id: str
    source_id: str
    parent_source_id: str | None
    overlap_fraction: float
    relation: str


def apply_collapse_schema(connection: Connection) -> None:
    """Create the duplicate-group table when it is absent."""
    for statement in COLLAPSE_SCHEMA_SQL.split(";"):
        if statement.strip():
            connection.execute(text(statement))


def collapse_members(collapsed: Sequence[CollapsedSource]) -> list[GroupMember]:
    """Turn the collapse rule's output into the rows the catalog serves, parent rows first."""
    parents = sorted({source.parent_source_id for source in collapsed})
    members = [
        GroupMember(
            group_id=duplicate_group_id(parent),
            source_id=parent,
            parent_source_id=None,
            overlap_fraction=1.0,
            relation=RELATION_CANONICAL_PARENT,
        )
        for parent in parents
    ]
    members.extend(
        GroupMember(
            group_id=duplicate_group_id(source.parent_source_id),
            source_id=source.source_id,
            parent_source_id=source.parent_source_id,
            overlap_fraction=source.containment_share,
            relation=RELATION_CROSS_SOURCE_OVERLAP,
        )
        for source in collapsed
    )
    return members


def load_collapse_groups(connection: Connection, members: Sequence[GroupMember]) -> None:
    """Replace every stored duplicate-group row with this snapshot's collapse.

    The caller owns the transaction.
    """
    connection.execute(text("DELETE FROM atlas_v2_duplicate_groups"))
    if members:
        connection.execute(
            text(
                """
                INSERT INTO atlas_v2_duplicate_groups (
                    group_id, source_id, parent_source_id, overlap_fraction, relation
                ) VALUES (
                    :group_id, :source_id, :parent_source_id, :overlap_fraction, :relation
                )
            """
            ),
            [asdict(member) for member in members],
        )


def collapse_groups(connection: Connection) -> dict[str, dict[str, Any]]:
    """Return each folded source's duplicate group, keyed by source id; top-level sources are absent."""
    rows = connection.execute(
        text(
            """
            SELECT group_id, source_id, parent_source_id, overlap_fraction, relation
            FROM atlas_v2_duplicate_groups ORDER BY group_id, source_id
        """
        )
    ).mappings()
    by_group: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_group.setdefault(str(row["group_id"]), []).append(dict(row))
    groups: dict[str, dict[str, Any]] = {}
    for group_id, members in by_group.items():
        if len(members) < 2:
            continue
        canonical = next(
            (str(member["parent_source_id"]) for member in members if member["parent_source_id"]),
            str(members[0]["source_id"]),
        )
        group = {
            "group_id": group_id,
            "canonical_source_id": canonical,
            "members": [
                {
                    "source_id": str(member["source_id"]),
                    "overlap_with_canonical": float(member["overlap_fraction"]),
                    "relation": str(member["relation"]),
                }
                for member in members
            ],
        }
        for member in members:
            groups[str(member["source_id"])] = group
    return groups


def collapse_counts(connection: Connection) -> dict[str, int]:
    """Count the folded sources and the groups that hold them."""
    row = (
        connection.execute(
            text(
                """
                SELECT SUM(CASE WHEN parent_source_id IS NOT NULL THEN 1 ELSE 0 END) AS collapsed,
                    COUNT(DISTINCT group_id) AS groups
                FROM atlas_v2_duplicate_groups
            """
            )
        )
        .mappings()
        .one()
    )
    return {"collapsed": int(row["collapsed"] or 0), "groups": int(row["groups"] or 0)}
