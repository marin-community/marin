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
from rigging.filesystem.buckets import filesystem_for

from experiments.seed_rollouts.ricardo_bindings.corpora import load_corpora

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("ricardo-bind")

PREFIX = "s3://marin-rno2a/marin/users/benfeuer/seedtasks/rollouts-20261222"
SCAN_DIR = f"{PREFIX}/ricardo_bindings"
BIND_DIR = f"{SCAN_DIR}/bindings"
SCAN_TASKS = f"{SCAN_DIR}/scan_tasks.parquet"
KEPT_ROWS = f"{SCAN_DIR}/kept_rows.parquet"
REPORT = f"{SCAN_DIR}/binding_report.json"
ALL_ROWS = f"{SCAN_DIR}/binding_rows.parquet"

SPLIT_TARGETS = {
    "terminal_bench": "Terminal-Bench 2.x",
    "deepswe": "DeepSWE",
    "swebench_pro": "SWE-bench Pro",
    "swebench_science": "SWE-bench Science",
    "tb_science_lite": "Terminal-Bench Science (lite)",
    "paperbench": "PaperBench (Code-Dev)",
    "gdpval": "GDPval",
}
NO_CORPUS = frozenset({"paperbench", "gdpval"})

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
    ("ATLAS_SOURCE_ID", pa.string()),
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


def _read(path: str) -> list[dict[str, Any]]:
    fs, _ = filesystem_for(path)
    with fs.open(path, "rb") as stream:
        return pq.read_table(stream).to_pylist()


def _reason(split: str, scan: dict[str, Any] | None) -> str:
    target = SPLIT_TARGETS.get(split, split)
    if split in NO_CORPUS:
        return f"no corpus in Marin for {target}; upstream split is synthetic tasks targeting {target} (see STATUS.md item 3)"
    if scan is None:
        return "no scan record for this upstream task"
    detail = json.loads(scan["MATCH_DETAIL_JSON"])
    best_scores = [float(entry.get("prompt_score") or 0.0) for entry in detail.get("corpora", {}).values()]
    best = max(best_scores, default=0.0)
    repo_hits = sum(len(entry.get("repo_hits") or []) for entry in detail.get("corpora", {}).values())
    if repo_hits:
        return (
            f"synthetic task targeting {target}; no corpus TaskSpec match "
            f"(best prompt similarity {best:.3f}; repo/asset URL overlap only)"
        )
    return f"synthetic task targeting {target}; no corpus TaskSpec match (best prompt similarity {best:.3f})"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scan-tasks", default=SCAN_TASKS)
    parser.add_argument("--kept-rows", default=KEPT_ROWS)
    parser.add_argument("--out-dir", default=BIND_DIR)
    parser.add_argument("--report", default=REPORT)
    parser.add_argument("--all-rows", default=ALL_ROWS)
    args = parser.parse_args()

    fs, _ = filesystem_for(PREFIX)
    scan_rows = _read(args.scan_tasks)
    kept_rows = _read(args.kept_rows)
    scans = {(row["SPLIT"], row["UPSTREAM_TASK_ID"]): row for row in scan_rows}
    bound_scans = [row for row in scan_rows if row["BOUND"]]
    corpora: dict[str, dict[str, Any]] = {}
    if bound_scans:
        loaded = load_corpora()
        for name, tasks in loaded.items():
            corpora[name] = {task.task_spec_id: task for task in tasks}

    rows_by_split: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    total_bound = 0
    for kept in kept_rows:
        split = kept["SPLIT"]
        scan = scans.get((split, kept["UPSTREAM_TASK_ID"]))
        bound = bool(scan and scan["BOUND"])
        task_spec_id = image = digest = grader = atlas_source_id = None
        if bound:
            task_spec_id = scan.get("BOUND_TASK_SPEC_ID")
            corpus = scan.get("BOUND_CORPUS")
            task = corpora.get(corpus or "", {}).get(task_spec_id or "")
            if task is not None:
                image, digest, grader = task.image, task.image_digest, task.grader
            atlas_source_id = corpus
            total_bound += 1
        rows_by_split[split].append(
            {
                "POOL_TASK_KEY": kept["POOL_TASK_KEY"],
                "POOL_TASK_ID": kept["POOL_TASK_ID"],
                "SOURCE": "Ricardo Stage 3",
                "SPLIT": split,
                "ORIG_IDX": int(kept["ORIG_IDX"]),
                "UPSTREAM_TASK_ID": kept["UPSTREAM_TASK_ID"],
                "UPSTREAM_RECORD_TYPE": kept["RECORD_TYPE"],
                "BOUND": bound,
                "BOUND_CORPUS": scan.get("BOUND_CORPUS") if scan else None,
                "ATLAS_SOURCE_ID": atlas_source_id,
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

    schema = pa.schema(BINDING_COLUMNS)
    report_splits: dict[str, Any] = {}
    all_rows: list[dict[str, Any]] = []
    for split in sorted(rows_by_split):
        rows = rows_by_split[split]
        all_rows.extend(rows)
        path = f"{args.out_dir}/{split}.parquet"
        with fs.open(path, "wb") as stream:
            pq.write_table(pa.Table.from_pylist(rows, schema=schema), stream)
        reasons = collections.Counter(row["REASON"] for row in rows if row["REASON"])
        report_splits[split] = {
            "kept_rows": len(rows),
            "bound_rows": sum(1 for row in rows if row["BOUND"]),
            "unbound_rows": sum(1 for row in rows if not row["BOUND"]),
            "reasons": dict(sorted(reasons.items())),
            "path": path,
        }
    with fs.open(args.all_rows, "wb") as stream:
        pq.write_table(pa.Table.from_pylist(all_rows, schema=schema), stream)
    report = {
        "scan_tasks": args.scan_tasks,
        "kept_rows": args.kept_rows,
        "binding_rows": args.all_rows,
        "splits": report_splits,
        "total_kept_rows": len(all_rows),
        "total_bound_rows": total_bound,
        "rows_released": 0 if total_bound == 0 else None,
        "pool_updated": False if total_bound == 0 else None,
    }
    with fs.open(args.report, "wb") as stream:
        stream.write(json.dumps(report, indent=1, sort_keys=True).encode("utf-8"))
    log.info("wrote binding tables under %s (%d rows, %d bound)", args.out_dir, len(all_rows), total_bound)


if __name__ == "__main__":
    main()
