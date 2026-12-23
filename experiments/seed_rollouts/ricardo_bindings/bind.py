# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Write per-split Ricardo Stage 3 binding tables from the in-region corpus scan.

A binding row maps a kept pool row to a corpus TaskSpec id, image digest and serialized grader. Rows
that match no corpus TaskSpec stay unbound with the recorded reason.
"""

from __future__ import annotations

import argparse
import collections
import json
import logging
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
from fsspec import AbstractFileSystem
from rigging.filesystem.buckets import filesystem_for

from experiments.seed_rollouts.ricardo_bindings.config import (
    BIND_DIR,
    BINDING_REPORT,
    BINDING_ROWS,
    KEPT_ROWS,
    NO_CORPUS,
    PREFIX,
    SCAN_TASKS,
    SPLIT_TARGETS,
)
from experiments.seed_rollouts.ricardo_bindings.corpora import CorpusTask, load_corpora

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("ricardo-bind")

BINDING_COLUMNS: tuple[tuple[str, pa.DataType], ...] = (
    ("POOL_TASK_KEY", pa.string()),
    ("POOL_TASK_ID", pa.string()),
    ("SOURCE", pa.string()),
    ("SPLIT", pa.string()),
    ("ORIG_IDX", pa.int64()),
    ("UPSTREAM_TASK_ID", pa.string()),
    ("UPSTREAM_RECORD_TYPE", pa.string()),
    ("BOUND", pa.bool_()),
    ("BOUND_CORPUS", pa.string()),
    ("TASK_SPEC_ID", pa.string()),
    ("TASK_SPEC_IMAGE", pa.string()),
    ("TASK_SPEC_IMAGE_DIGEST", pa.string()),
    ("TASK_SPEC_GRADER", pa.string()),
    ("MATCH_KIND", pa.string()),
    ("MATCH_SCORE", pa.float64()),
    ("REASON", pa.string()),
    ("IDENTIFIERS_JSON", pa.string()),
    ("REPOS_JSON", pa.string()),
)


def _read(fs: AbstractFileSystem, path: str) -> list[dict[str, Any]]:
    with fs.open(path, "rb") as stream:
        return pq.read_table(stream).to_pylist()


def _reason(split: str, scan: dict[str, Any] | None) -> str | None:
    if split in NO_CORPUS:
        return f"no corpus in Marin: synthetic tasks target {SPLIT_TARGETS.get(split, split)}"
    if scan is None:
        return "no scan record for this upstream task"
    return f"synthetic task targeting {SPLIT_TARGETS.get(split, split)}; no corpus TaskSpec match"


def _corpus_tasks(scan_rows: list[dict[str, Any]]) -> dict[str, dict[str, CorpusTask]]:
    if not any(row["BOUND"] for row in scan_rows):
        return {}
    return {name: {task.task_spec_id: task for task in tasks} for name, tasks in load_corpora().items()}


def _binding_rows(
    kept_rows: list[dict[str, Any]],
    scans: dict[tuple[str, str], dict[str, Any]],
    corpora: dict[str, dict[str, CorpusTask]],
) -> list[dict[str, Any]]:
    rows = []
    for kept in kept_rows:
        split = kept["SPLIT"]
        scan = scans.get((split, kept["UPSTREAM_TASK_ID"]))
        bound = bool(scan and scan["BOUND"])
        task_spec_id = image = digest = grader = corpus_name = None
        if bound:
            corpus_name = scan.get("BOUND_CORPUS")
            task_spec_id = scan.get("BOUND_TASK_SPEC_ID")
            task = corpora.get(corpus_name or "", {}).get(task_spec_id or "")
            if task is not None:
                image, digest, grader = task.image, task.image_digest, task.grader
        rows.append(
            {
                "POOL_TASK_KEY": kept["POOL_TASK_KEY"],
                "POOL_TASK_ID": kept["POOL_TASK_ID"],
                "SOURCE": "Ricardo Stage 3",
                "SPLIT": split,
                "ORIG_IDX": int(kept["ORIG_IDX"]),
                "UPSTREAM_TASK_ID": kept["UPSTREAM_TASK_ID"],
                "UPSTREAM_RECORD_TYPE": kept["RECORD_TYPE"],
                "BOUND": bound,
                "BOUND_CORPUS": corpus_name,
                "TASK_SPEC_ID": task_spec_id,
                "TASK_SPEC_IMAGE": image,
                "TASK_SPEC_IMAGE_DIGEST": digest,
                "TASK_SPEC_GRADER": grader,
                "MATCH_KIND": scan.get("MATCH_KIND") if scan else None,
                "MATCH_SCORE": scan.get("MATCH_SCORE") if scan else None,
                "REASON": None if bound else _reason(split, scan),
                "IDENTIFIERS_JSON": scan.get("IDENTIFIERS_JSON") if scan else "[]",
                "REPOS_JSON": scan.get("REPOS_JSON") if scan else "[]",
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scan-tasks", default=SCAN_TASKS)
    parser.add_argument("--kept-rows", default=KEPT_ROWS)
    parser.add_argument("--out-dir", default=BIND_DIR)
    parser.add_argument("--report", default=BINDING_REPORT)
    parser.add_argument("--all-rows", default=BINDING_ROWS)
    args = parser.parse_args()

    fs, _ = filesystem_for(PREFIX)
    scan_rows = _read(fs, args.scan_tasks)
    kept_rows = _read(fs, args.kept_rows)
    scans = {(row["SPLIT"], row["UPSTREAM_TASK_ID"]): row for row in scan_rows}
    rows = _binding_rows(kept_rows, scans, _corpus_tasks(scan_rows))
    rows_by_split: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for row in rows:
        rows_by_split[row["SPLIT"]].append(row)

    schema = pa.schema(BINDING_COLUMNS)
    report_splits: dict[str, Any] = {}
    for split in sorted(rows_by_split):
        split_rows = rows_by_split[split]
        path = f"{args.out_dir}/{split}.parquet"
        with fs.open(path, "wb") as stream:
            pq.write_table(pa.Table.from_pylist(split_rows, schema=schema), stream)
        bound_rows = sum(1 for row in split_rows if row["BOUND"])
        reasons = collections.Counter(row["REASON"] for row in split_rows if row["REASON"])
        report_splits[split] = {
            "kept_rows": len(split_rows),
            "bound_rows": bound_rows,
            "unbound_rows": len(split_rows) - bound_rows,
            "reasons": dict(sorted(reasons.items())),
            "path": path,
        }
    with fs.open(args.all_rows, "wb") as stream:
        pq.write_table(pa.Table.from_pylist(rows, schema=schema), stream)
    total_bound = sum(1 for row in rows if row["BOUND"])
    report = {
        "scan_tasks": args.scan_tasks,
        "kept_rows": args.kept_rows,
        "binding_rows": args.all_rows,
        "splits": report_splits,
        "total_kept_rows": len(rows),
        "total_bound_rows": total_bound,
        "rows_released": 0 if total_bound == 0 else None,
        "pool_updated": False if total_bound == 0 else None,
    }
    with fs.open(args.report, "wb") as stream:
        stream.write(json.dumps(report, indent=1, sort_keys=True).encode("utf-8"))
    log.info("wrote binding tables under %s (%d rows, %d bound)", args.out_dir, len(rows), total_bound)


if __name__ == "__main__":
    main()
