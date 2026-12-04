# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Dashboard rows and alert projection for per-table Finelog segment counts.

A table whose compaction falls behind its flushes accumulates small L0 segments.
Each L0 spans the whole key range, so every read opens all of them and queries
start missing their deadlines.
"""

from collections.abc import Sequence
from dataclasses import dataclass

# Compaction promotes L0 once a table holds 32 of them, so a healthy table stays
# in the tens. 500 is a judgment made without a measured healthy maximum.
L0_SEGMENT_BACKLOG_THRESHOLD = 500
# One column per compaction level; L3 is terminal under Finelog's default policy.
LEVEL_COLUMNS = ("l0_segment_count", "l1_segment_count", "l2_segment_count", "l3_segment_count")
HEALTHY_SEGMENT_STATE = "healthy"
BACKLOGGED_SEGMENT_STATE = "backlogged"
UNAVAILABLE_SEGMENT_STATE = "unavailable"
NO_LEVEL_COUNTS_SEGMENT_STATE = "no_level_counts"


@dataclass(frozen=True)
class TableStorageStats:
    """One table's storage statistics from ListNamespaces.

    Attributes:
        segment_count_by_level: Segments at each compaction level, L0 first. Empty for
            a table without segments, and for every table when the server reports no
            level counts.
    """

    namespace: str
    segment_count: int
    segment_count_by_level: tuple[int, ...]
    row_count: int
    byte_size: int

    @property
    def reports_levels(self) -> bool:
        """Whether the level list can be trusted; a table without segments has nothing to report on any server."""
        return bool(self.segment_count_by_level) or self.segment_count == 0


def table_segment_rows(tables: Sequence[TableStorageStats]) -> list[dict[str, object]]:
    """Return one flat dashboard row per table, with a column for each compaction level.

    The level columns are null for a table whose server reports no level counts.
    """
    rows: list[dict[str, object]] = []
    for table in sorted(tables, key=lambda table: table.namespace):
        levels = table.segment_count_by_level
        if len(levels) > len(LEVEL_COLUMNS):
            raise ValueError(f"{table.namespace} has segments above L{len(LEVEL_COLUMNS) - 1}: {levels}")
        padded: tuple[int | None, ...] = (
            levels + (0,) * (len(LEVEL_COLUMNS) - len(levels)) if table.reports_levels else (None,) * len(LEVEL_COLUMNS)
        )
        rows.append(
            {
                "namespace": table.namespace,
                "segment_count": table.segment_count,
                **dict(zip(LEVEL_COLUMNS, padded, strict=True)),
                "row_count": table.row_count,
                "byte_size": table.byte_size,
            }
        )
    return rows


def segment_backlog_alert_rows(cluster: str, tables: Sequence[TableStorageStats]) -> list[dict[str, object]]:
    """Return one alert value per table, or one firing row for a server without level counts."""
    if not all(table.reports_levels for table in tables):
        return [{"cluster": cluster, "namespace": "", "state": NO_LEVEL_COUNTS_SEGMENT_STATE, "value": 1}]
    rows: list[dict[str, object]] = []
    for table in sorted(tables, key=lambda table: table.namespace):
        l0_segments = table.segment_count_by_level[0] if table.segment_count_by_level else 0
        backlogged = l0_segments >= L0_SEGMENT_BACKLOG_THRESHOLD
        rows.append(
            {
                "cluster": cluster,
                "namespace": table.namespace,
                "state": BACKLOGGED_SEGMENT_STATE if backlogged else HEALTHY_SEGMENT_STATE,
                "value": 1 if backlogged else 0,
            }
        )
    return rows


def segment_backlog_unavailable_rows(cluster: str) -> list[dict[str, object]]:
    """Return the non-firing row for a hub that cannot list its tables."""
    return [{"cluster": cluster, "namespace": "", "state": UNAVAILABLE_SEGMENT_STATE, "value": 0}]
