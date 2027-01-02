# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Build a frozen curation export and census it, for language-facet tests."""

import json
from collections.abc import Iterable
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
from finestore.rl.curation import LanguageFacetReceipt, LanguageRole

from experiments.post_training.task_curation.language_census import census, parquet_shards


def frozen_export(root, rows: Iterable[dict[str, Any]]) -> str:
    """Write one normalized export shard with the columns the census reads."""
    rows = list(rows)
    root.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pa.table(
            {
                "task_id": [row["task_id"] for row in rows],
                "task_json": [json.dumps(row.get("task", {"tags": []})) for row in rows],
                "raw_json": [json.dumps(row.get("raw", {})) for row in rows],
                "tags": [list(row.get("tags", ())) for row in rows],
                "labels": [[] for _ in rows],
                "admission": [row.get("admission", "admitted") for row in rows],
            }
        ),
        root / "tasks-00000.parquet",
    )
    return str(root)


def census_export(root, source_id: str, rows: Iterable[dict[str, Any]], role=LanguageRole.TRAIN) -> LanguageFacetReceipt:
    """Census one export shard, as the release build does for a source."""
    return census(parquet_shards(frozen_export(root, rows)), [role], source_id=source_id)


def patch(path: str) -> str:
    """A minimal git patch that touches one file."""
    return f"diff --git a/{path} b/{path}\n--- a/{path}\n+++ b/{path}\n"
