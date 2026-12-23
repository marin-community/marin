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
from rigging.filesystem.storage_path import StoragePath

from experiments.seed_rollouts.ricardo_bindings.config import (
    BIND_DIR,
    BINDING_REPORT,
    BINDING_ROWS,
    KEPT_ROWS,
    MATCH_FIELDS,
    NO_CORPUS,
    RICARDO_SOURCE,
    SCAN_TASKS,
    SPLIT_TARGETS,
)
from experiments.seed_rollouts.ricardo_bindings.scan_upstream import KeptRow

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
    *(
        (name, pa.bool_() if name == "BOUND" else pa.float64() if name == "MATCH_SCORE" else pa.string())
        for name in MATCH_FIELDS
    ),
    ("REASON", pa.string()),
    ("IDENTIFIERS_JSON", pa.string()),
    ("REPOS_JSON", pa.string()),
)


def _read(fs: AbstractFileSystem, path: str) -> list[dict[str, Any]]:
    with fs.open(path, "rb") as stream:
        return pq.read_table(stream).to_pylist()


def _read_kept_rows(fs: AbstractFileSystem, path: str) -> list[KeptRow]:
    return [KeptRow(**row) for row in _read(fs, path)]


def _reason(split: str, scan: dict[str, Any] | None) -> str | None:
    if split in NO_CORPUS:
        return f"no corpus in Marin: synthetic tasks target {SPLIT_TARGETS.get(split, split)}"
    if scan is None:
        return "no scan record for this upstream task"
    return f"synthetic task targeting {SPLIT_TARGETS.get(split, split)}; no corpus TaskSpec match"


def _binding_rows(
    kept_rows: list[KeptRow],
    scans: dict[tuple[str, str], dict[str, Any]],
) -> list[dict[str, Any]]:
    rows = []
    for kept in kept_rows:
        scan = scans.get((kept.SPLIT, kept.UPSTREAM_TASK_ID))
        if scan and scan["BOUND"] and not scan.get("TASK_SPEC_ID"):
            raise ValueError(f"bound scan row for {kept.UPSTREAM_TASK_ID} has no TaskSpec id")
        row: dict[str, Any] = {
            "POOL_TASK_KEY": kept.POOL_TASK_KEY,
            "POOL_TASK_ID": kept.POOL_TASK_ID,
            "SOURCE": RICARDO_SOURCE,
            "SPLIT": kept.SPLIT,
            "ORIG_IDX": kept.ORIG_IDX,
            "UPSTREAM_TASK_ID": kept.UPSTREAM_TASK_ID,
            "UPSTREAM_RECORD_TYPE": kept.RECORD_TYPE,
            "REASON": None if scan and scan["BOUND"] else _reason(kept.SPLIT, scan),
            "IDENTIFIERS_JSON": scan.get("IDENTIFIERS_JSON") if scan else "[]",
            "REPOS_JSON": scan.get("REPOS_JSON") if scan else "[]",
        }
        for field in MATCH_FIELDS:
            row[field] = scan.get(field) if scan else (False if field == "BOUND" else None)
        rows.append(row)
    return rows


def _write_tables(
    fs: AbstractFileSystem,
    rows_by_split: dict[str, list[dict[str, Any]]],
    out_dir: str,
    all_rows_path: str,
    rows: list[dict[str, Any]],
) -> dict[str, Any]:
    schema = pa.schema(BINDING_COLUMNS)
    report_splits: dict[str, Any] = {}
    for split in sorted(rows_by_split):
        split_rows = rows_by_split[split]
        path = str(StoragePath(out_dir) / f"{split}.parquet")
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
    with fs.open(all_rows_path, "wb") as stream:
        pq.write_table(pa.Table.from_pylist(rows, schema=schema), stream)
    return report_splits


def _write_report(
    fs: AbstractFileSystem,
    path: str,
    args: argparse.Namespace,
    report_splits: dict[str, Any],
    rows: list[dict[str, Any]],
) -> None:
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
    with fs.open(path, "wb") as stream:
        stream.write(json.dumps(report, indent=1, sort_keys=True).encode("utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scan-tasks", default=SCAN_TASKS)
    parser.add_argument("--kept-rows", default=KEPT_ROWS)
    parser.add_argument("--out-dir", default=BIND_DIR)
    parser.add_argument("--report", default=BINDING_REPORT)
    parser.add_argument("--all-rows", default=BINDING_ROWS)
    args = parser.parse_args()

    fs, _ = filesystem_for(args.all_rows)
    scan_rows = _read(fs, args.scan_tasks)
    kept_rows = _read_kept_rows(fs, args.kept_rows)
    scans = {(row["SPLIT"], row["UPSTREAM_TASK_ID"]): row for row in scan_rows}
    rows = _binding_rows(kept_rows, scans)
    rows_by_split: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for row in rows:
        rows_by_split[row["SPLIT"]].append(row)
    report_splits = _write_tables(fs, rows_by_split, args.out_dir, args.all_rows, rows)
    _write_report(fs, args.report, args, report_splits, rows)
    log.info(
        "wrote binding tables under %s (%d rows, %d bound)",
        args.out_dir,
        len(rows),
        sum(1 for row in rows if row["BOUND"]),
    )


if __name__ == "__main__":
    main()
