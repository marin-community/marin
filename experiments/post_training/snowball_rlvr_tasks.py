# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Build the Step 5 multi-domain RLVR task selection (``arm-a-rlvr@<version>``).

Combines the four Step 5 data families specified in ``RLVR-PLAN.md`` and ``BRIEF.md``:
1. ``polaris`` (from ``big-mochi`` drops-20261207-v1) -> ``nonagentic``
2. ``reasoning_gym`` (v11 from ``big-mochi``) -> ``nonagentic``
3. ``dolci_precise_if`` (GLM judge with #13485 fix: ``max_completion_tokens=4096``,
   ``incomplete_retry_tokens=8192``, ``parse_attempts=3``, ``empty_output=zero``) -> ``nonagentic``
4. ``swe_smith`` (``open-athena/swesmith-verifier-repaired-v5-base-only-20261215-v1@ca34178e``) -> ``agentic``

Excludes ``eval-lite@2026.11.25.1`` and publishes a clean local-grader ``validation.parquet``
so evaluation remains 100% deterministic without remote judge calls.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import pyarrow.parquet as pq
from finestore.rl.strata import MembershipState, SelectionDefinition, TaskStrata
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.identity import canonical_sha256
from taskcompendium.models import TaskSpec, VerifyitGrader
from taskcompendium.pipeline.sampling import seeded_order
from zephyr.writers import write_parquet_file

from experiments.post_training.task_curation.selection import (
    PARQUET_BATCH_ROWS,
    TASK_MANIFEST_FILENAME,
    TASK_MANIFEST_SCHEMA,
    TASK_SCHEMA,
    TASK_SPEC_COLUMN,
    TRAIN_FILENAME,
    VALIDATION_FILENAME,
    _panel_keys,
    _publish_selection,
    _selection_row,
)

BIG_MOCHI_TRAIN = "s3://marin-us-east-02a/marin/rl-data/task-selection/big-mochi/2026.12.15.2459309/train.parquet"
PRECISE_IF_PARQUET = (
    "s3://marin-us-east-02a/marin/users/benfeuer/atlas-repair/dolci-precise-if-glm-20261212-v1/tasks.parquet"
)
SWESMITH_HF_URI = (
    "hf://datasets/open-athena/swesmith-verifier-repaired-v5-base-only-20261215-v1"
    "@ca34178e05a9b2df477d51acdde2f8fdcf1c074d/tasks.parquet"
)
EVAL_LITE_FULL = "s3://marin-us-east-02a/marin/rl-data/task-selection/eval-lite/2026.11.25.1/full_validation.parquet"
SELECTION_BASE = "s3://marin-us-east-02a/marin/rl-data/task-selection"

DEFAULT_VERSION = "2026.12.22.1"
DEFAULT_SEED = 42
VALIDATION_COUNT = 256


def _iter_parquet_rows(uri: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with StoragePath(uri).open("rb") as handle:
        pf = pq.ParquetFile(handle)
        for batch in pf.iter_batches(batch_size=PARQUET_BATCH_ROWS):
            rows.extend(batch.to_pylist())
    return rows


def _load_excluded_keys(uri: str) -> set[tuple[str, str]]:
    keys: set[tuple[str, str]] = set()
    for row in _iter_parquet_rows(uri):
        task = TaskSpec.model_validate_json(row[TASK_SPEC_COLUMN])
        keys.update(_panel_keys(task).exclusion)
    return keys


def _patch_precise_if_task(task: TaskSpec) -> tuple[TaskSpec, str]:
    """Apply the #13485 fix parameters to a Dolci Precise IF GLM-judge TaskSpec."""
    grader = task.grader
    if isinstance(grader, VerifyitGrader):
        params = dict(grader.parameters)
        params["max_completion_tokens"] = 4096
        params["incomplete_retry_tokens"] = 8192
        params["parse_attempts"] = 3
        params["empty_output"] = "zero"
        task = task.model_copy(update={"grader": grader.model_copy(update={"parameters": params})})
    raw_json = task.model_dump_json()
    return task, raw_json


def _make_record(
    raw_json: str,
    task: TaskSpec,
    *,
    family: str,
    aai_category: str,
    source: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    strata = TaskStrata(
        family=family,
        aai_category=aai_category,
        source=source,
        agentic="agentic" in task.tags or family == "agentic",
    )
    manifest_row = _selection_row(task, strata, state=MembershipState.ACTIVE).model_copy(
        update={"task_digest": canonical_sha256(json.loads(raw_json))}
    )
    task_row = {TASK_SPEC_COLUMN: raw_json, **manifest_row.strata.model_dump()}
    return task_row, manifest_row.model_dump(mode="json")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", default=DEFAULT_VERSION)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--selection-base", default=SELECTION_BASE)
    args = parser.parse_args()

    seen_keys = _load_excluded_keys(EVAL_LITE_FULL)
    print(f"Loaded {len(seen_keys)} exclusion keys from {EVAL_LITE_FULL}", flush=True)

    stats: Counter[str] = Counter()
    local_nonagentic: list[tuple[str, dict[str, Any], dict[str, Any]]] = []
    judged_nonagentic: list[tuple[str, dict[str, Any], dict[str, Any]]] = []
    agentic_items: list[tuple[str, dict[str, Any], dict[str, Any]]] = []

    # 1 & 2. POLARIS + reasoning_gym from big-mochi
    for row in _iter_parquet_rows(BIG_MOCHI_TRAIN):
        src_fam = str(row.get("family", ""))
        if src_fam not in ("polaris", "reasoning_gym"):
            continue
        raw_json = row[TASK_SPEC_COLUMN]
        task = TaskSpec.model_validate_json(raw_json)
        keys = _panel_keys(task).exclusion
        if not seen_keys.isdisjoint(keys):
            stats["skipped_dup_or_eval_lite"] += 1
            continue
        seen_keys.update(keys)
        rec = _make_record(
            raw_json,
            task,
            family="nonagentic",
            aai_category="scientific_reasoning",
            source=str(row.get("source") or src_fam),
        )
        local_nonagentic.append((task.id, rec[0], rec[1]))
        stats[f"admitted_{src_fam}"] += 1

    # 3. Dolci Precise IF with #13485 fix
    for row in _iter_parquet_rows(PRECISE_IF_PARQUET):
        raw_col = row.get(TASK_SPEC_COLUMN) or row.get("task_json")
        if not isinstance(raw_col, str):
            continue
        task = TaskSpec.model_validate_json(raw_col)
        keys = _panel_keys(task).exclusion
        if not seen_keys.isdisjoint(keys):
            stats["skipped_dup_or_eval_lite"] += 1
            continue
        seen_keys.update(keys)
        patched_task, patched_json = _patch_precise_if_task(task)
        rec = _make_record(
            patched_json,
            patched_task,
            family="nonagentic",
            aai_category="format",
            source="dolci_precise_if",
        )
        judged_nonagentic.append((patched_task.id, rec[0], rec[1]))
        stats["admitted_precise_if"] += 1

    # 4. SWE-Smith base-only (#13483)
    for row in _iter_parquet_rows(SWESMITH_HF_URI):
        raw_col = row.get(TASK_SPEC_COLUMN) or row.get("task_json")
        if not isinstance(raw_col, str):
            continue
        task = TaskSpec.model_validate_json(raw_col)
        keys = _panel_keys(task).exclusion
        if not seen_keys.isdisjoint(keys):
            stats["skipped_dup_or_eval_lite"] += 1
            continue
        seen_keys.update(keys)
        rec = _make_record(
            raw_col,
            task,
            family="agentic",
            aai_category="coding",
            source="swesmith_base_only",
        )
        agentic_items.append((task.id, rec[0], rec[1]))
        stats["admitted_swe_smith"] += 1

    # Carve a deterministic 256-task local-grader validation set from local_nonagentic.
    ordered_local = sorted(local_nonagentic, key=lambda x: seeded_order(x[0], args.seed))
    val_items = [(t, m) for _, t, m in ordered_local[:VALIDATION_COUNT]]
    train_items = (
        [(t, m) for _, t, m in ordered_local[VALIDATION_COUNT:]]
        + [(t, m) for _, t, m in judged_nonagentic]
        + [(t, m) for _, t, m in agentic_items]
    )

    output_root = f"{args.selection_base.rstrip('/')}/arm-a-rlvr/{args.version}"
    task_files = (TRAIN_FILENAME, VALIDATION_FILENAME)
    with TemporaryDirectory(prefix="arm-a-rlvr-") as temporary:
        directory = Path(temporary)
        write_parquet_file((item[0] for item in train_items), str(directory / TRAIN_FILENAME), schema=TASK_SCHEMA)
        write_parquet_file((item[0] for item in val_items), str(directory / VALIDATION_FILENAME), schema=TASK_SCHEMA)
        write_parquet_file(
            (item[1] for item in (*train_items, *val_items)),
            str(directory / TASK_MANIFEST_FILENAME),
            schema=TASK_MANIFEST_SCHEMA,
        )
        definition = SelectionDefinition(
            name="arm-a-rlvr",
            version=args.version,
            sampling=(
                "Step 5 multi-domain RLVR: POLARIS + reasoning_gym v11 + "
                "Dolci Precise IF (#13485) + SWE-Smith base-only"
            ),
            task_files=task_files,
            active_files=task_files,
        )
        summary = {
            "selection_strata": definition.model_dump(mode="json"),
            "training_rows": len(train_items),
            "training_family_counts": dict(Counter(item[0]["family"] for item in train_items)),
            "validation_rows": len(val_items),
            "validation_family_counts": dict(Counter(item[0]["family"] for item in val_items)),
            "build_stats": dict(stats),
        }
        _publish_selection(directory, output_root, task_files, summary)

    print(
        f"Published {output_root} (train={len(train_items)}, val={len(val_items)}, stats={dict(stats)})",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
