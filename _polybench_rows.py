#!/usr/bin/env python3
"""In-region: inspect specific SWE-PolyBench raw rows from an archived staging catalog."""

from __future__ import annotations

import io
import json
import sqlite3
import tempfile
from pathlib import Path

import click
import fsspec
import pyarrow.csv as pacsv
from rigging.filesystem.storage_path import StoragePath

from experiments.post_training.atlas_v2.adapters.s3_store import open_object_store

CSV_BLOCK_BYTES = 1 << 25


@click.command()
@click.option("--db-uri", required=True)
@click.option("--source-id", required=True)
@click.option("--rows", required=True, help="Comma-separated raw CSV row indices.")
def main(db_uri: str, source_id: str, rows: str) -> None:
    local = Path(tempfile.mkdtemp()) / "atlas.db"
    fs, path = fsspec.core.url_to_fs(db_uri)
    with fs.open(path, "rb") as src:
        local.write_bytes(src.read())
    with sqlite3.connect(local) as conn:
        conn.row_factory = sqlite3.Row
        receipt = conn.execute(
            "select output_ref from atlas_v2_stage_receipts where source_id=? and stage='archive' and status='valid'",
            (source_id,),
        ).fetchone()
    if receipt is None:
        raise SystemExit("no valid archive receipt")
    out = json.loads(receipt["output_ref"]) if isinstance(receipt["output_ref"], str) else receipt["output_ref"]
    manifest_uri = out["manifest_uri"]
    storage_root = "s3://marin-us-east-02a/marin/scratch/atlas-manager/promote-0102-a/storage"
    store = open_object_store(storage_root)
    manifest = store.read_json_verified(manifest_uri, expected_sha256=out["manifest_sha256"])
    files = manifest.get("files") or []
    print("[rows] manifest files:", [f.get("relpath") for f in files], flush=True)
    entry = next(f for f in files if str(f["relpath"]).endswith(".csv"))
    raw = store.read_bytes_verified(str(entry["s3_uri"]), expected_sha256=str(entry["sha256"]))
    table = pacsv.read_csv(
        io.BytesIO(raw),
        read_options=pacsv.ReadOptions(block_size=CSV_BLOCK_BYTES),
        parse_options=pacsv.ParseOptions(newlines_in_values=True),
    )
    records = table.to_pylist()
    print(f"[rows] total={len(records)}", flush=True)
    wanted = {int(v) for v in rows.split(",") if v.strip()}
    for index in sorted(wanted):
        row = records[index]
        keep = {
            key: row.get(key)
            for key in (
                "instance_id",
                "repo",
                "language",
                "base_commit",
                "test_command",
                "F2P",
                "P2P",
                "task_category",
            )
        }
        keep["row_index"] = index
        print("[row] " + json.dumps(keep, sort_keys=True), flush=True)
        print(f"[row:{index}] patch_chars={len(str(row.get('patch') or ''))} test_patch_chars={len(str(row.get('test_patch') or ''))}", flush=True)


if __name__ == "__main__":
    main()
