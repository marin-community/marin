#!/usr/bin/env python3
"""Print every stage receipt for named sources from a wave's `atlas_v2.db`, in-region.

`_harvest_waves.py` reports which stages carry a `valid` receipt; a stage that recorded an exclusion
or an infrastructure action item needs its `output_ref` read directly, and that is what this prints.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import tempfile
from pathlib import Path
from typing import Any

import fsspec

PREFIX = "s3://marin-us-east-02a/marin/scratch/atlas-manager/pending-lineage-73"


def fetch(uri: str) -> Path:
    fs, path = fsspec.core.url_to_fs(uri)
    dest = Path(tempfile.mkdtemp()) / "object"
    with fs.open(path, "rb") as src, dest.open("wb") as dst:
        dst.write(src.read())
    return dest


def receipts(db_path: Path, source_id: str) -> list[dict[str, Any]]:
    conn = sqlite3.connect(db_path)
    columns = [row[1] for row in conn.execute("PRAGMA table_info(atlas_v2_stage_receipts)")]
    rows = conn.execute(
        f"SELECT {', '.join(columns)} FROM atlas_v2_stage_receipts WHERE source_id = ? ORDER BY created_at",
        (source_id,),
    ).fetchall()
    out = []
    for values in rows:
        record = dict(zip(columns, values, strict=True))
        ref = record.get("output_ref")
        if isinstance(ref, str):
            try:
                record["output_ref"] = json.loads(ref)
            except json.JSONDecodeError:
                pass
        out.append(record)
    conn.close()
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--db-uri", required=True)
    parser.add_argument("--sources", nargs="+", required=True)
    args = parser.parse_args()

    db = fetch(args.db_uri)
    for sid in args.sources:
        print(f"=== {sid}", flush=True)
        rows = receipts(db, sid)
        if not rows:
            print("  (no receipts)", flush=True)
        for record in rows:
            print(
                f"  stage={record.get('stage')} status={record.get('status')} "
                f"revoked_at={record.get('revoked_at')} sha={str(record.get('stage_commit_sha'))[:12]}",
                flush=True,
            )
            print(f"    output_ref={json.dumps(record.get('output_ref'), sort_keys=True)[:4000]}", flush=True)


if __name__ == "__main__":
    main()
