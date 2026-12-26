#!/usr/bin/env python3
"""Print the registry rows, stage receipts and action items for the SWE-smith sources."""

from __future__ import annotations

import json
import sqlite3
import tempfile
from pathlib import Path

import fsspec

DB = "s3://marin-us-east-02a/marin/scratch/atlas-manager/lang-gap/results/swesmith/atlas_v2.db"
SOURCES = ("SWE-bench:SWE-smith-java/train", "SWE-bench:SWE-smith-go/train")
KEYS = (
    "disposition",
    "converted_rows",
    "rejected_rows",
    "retained_tasks",
    "dropped_tasks",
    "start_probes_checked",
    "start_probes_failed",
    "controls_tested",
    "noop_false_positives",
    "oracle_pass_rate",
    "dropped_task_ids",
    "runtime_mode",
    "report_uri",
)


def fetch(uri: str) -> Path:
    fs, path = fsspec.core.url_to_fs(uri)
    dest = Path(tempfile.mkdtemp()) / "atlas.db"
    with fs.open(path, "rb") as src, dest.open("wb") as dst:
        dst.write(src.read())
    return dest


def main() -> None:
    db = fetch(DB)
    conn = sqlite3.connect(db)
    for sid in SOURCES:
        print(f"=== {sid}", flush=True)
        for table in ("atlas_v2_source_registry", "atlas_v2_ingest_action_items"):
            try:
                columns = [row[1] for row in conn.execute(f"PRAGMA table_info({table})")]
            except sqlite3.OperationalError:
                continue
            if "source_id" not in columns:
                continue
            rows = conn.execute(f"SELECT * FROM {table} WHERE source_id = ?", (sid,)).fetchall()
            for values in rows:
                record = dict(zip(columns, values, strict=True))
                print(f"  {table}: " + json.dumps(record, sort_keys=True, default=str)[:1500], flush=True)
        rows = conn.execute(
            "SELECT stage, status, output_ref FROM atlas_v2_stage_receipts WHERE source_id = ? ORDER BY created_at",
            (sid,),
        ).fetchall()
        print(f"  receipts: {len(rows)}", flush=True)
        for stage, status, output_ref in rows:
            ref = json.loads(output_ref) if isinstance(output_ref, str) else (output_ref or {})
            selected = {key: ref[key] for key in KEYS if key in ref}
            print(f"   {stage} {status} " + json.dumps(selected, sort_keys=True)[:1200], flush=True)
    conn.close()


if __name__ == "__main__":
    main()
