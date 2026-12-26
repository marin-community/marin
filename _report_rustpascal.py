#!/usr/bin/env python3
"""Report the RustEvo2/Pascal wave's registry rows and stage receipts from the results DB, in-region."""

from __future__ import annotations

import json
import sqlite3
import tempfile
from pathlib import Path

import fsspec

DB = "s3://marin-us-east-02a/marin/scratch/atlas-manager/lang-gap/results/rust-pascal/rustpascal/atlas_v2.db"
STATUS = "s3://marin-us-east-02a/marin/scratch/atlas-manager/lang-gap/results/rust-pascal/rustpascal/status.json"
SOURCES = (
    "Tankoha:pascal-dialects-sft-v1/train",
    "Tankoha:pascal-dialects-sft-v1/valid",
    "SYSUSELab:RustEvo2",
)


def fetch(uri: str) -> Path:
    fs, path = fsspec.core.url_to_fs(uri)
    dest = Path(tempfile.mkdtemp()) / "object"
    with fs.open(path, "rb") as src, dest.open("wb") as dst:
        dst.write(src.read())
    return dest


def main() -> None:
    print("=== status.json", flush=True)
    print(fetch(STATUS).read_text()[:6000], flush=True)
    conn = sqlite3.connect(fetch(DB))
    registry = [row[1] for row in conn.execute("PRAGMA table_info(atlas_v2_source_registry)")]
    for source_id in SOURCES:
        row = dict(
            zip(
                registry,
                conn.execute(
                    f"SELECT {', '.join(registry)} FROM atlas_v2_source_registry WHERE source_id = ?", (source_id,)
                ).fetchone(),
                strict=True,
            )
        )
        print(
            f"=== {source_id}: status={row.get('status')} tasks={row.get('final_task_count')} "
            f"exclusion={row.get('exclusion_reason')} artifact={row.get('final_tasks_uri')}",
            flush=True,
        )
        for stage, status, ref, pin in conn.execute(
            "SELECT stage, status, output_ref, input_pin FROM atlas_v2_stage_receipts "
            "WHERE source_id = ? AND status = 'valid' ORDER BY created_at",
            (source_id,),
        ):
            print(f"  [{stage}] {status}", flush=True)
            print(f"    output_ref={str(ref)[:2500]}", flush=True)
    conn.close()


if __name__ == "__main__":
    main()
