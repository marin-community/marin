#!/usr/bin/env python3
"""Publish a retry base DB from a finished wave, so a retry resumes at the stage that failed.

A retry that starts from the lane's reopened base DB re-decides stages 1-4 for nothing. Copying the wave's
own `atlas_v2.db` keeps every valid receipt, so the worker runs only the stages that hold no receipt.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import tempfile
from pathlib import Path

import fsspec

STAGES = ("license_check", "archive", "convert", "dedup", "build_env", "runtime_check")


def s3_download(uri: str, dest: Path) -> None:
    fs, path = fsspec.core.url_to_fs(uri)
    with fs.open(path, "rb") as src, dest.open("wb") as dst:
        dst.write(src.read())


def s3_upload(uri: str, data: bytes) -> None:
    fs, path = fsspec.core.url_to_fs(uri)
    with fs.open(path, "wb") as f:
        f.write(data)


def receipt_state(db_path: Path, source_id: str) -> tuple[str | None, str | None, list[str]]:
    conn = sqlite3.connect(db_path)
    row = conn.execute(
        "SELECT status, exclusion_reason FROM atlas_v2_source_registry WHERE source_id = ?", (source_id,)
    ).fetchone()
    valid = [
        stage
        for stage, in conn.execute(
            "SELECT stage FROM atlas_v2_stage_receipts WHERE source_id = ? AND status = 'valid' "
            "AND revoked_at IS NULL ORDER BY created_at",
            (source_id,),
        )
    ]
    conn.close()
    return (None, None, []) if row is None else (row[0], row[1], valid)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--from-db-uri", required=True)
    parser.add_argument("--out-db-uri", required=True)
    parser.add_argument("--manifest-uri", required=True)
    parser.add_argument("--batch-name", required=True)
    parser.add_argument("--sources", nargs="+", required=True)
    args = parser.parse_args()

    local = Path(tempfile.mkdtemp()) / "retry_base.db"
    print(f"[retry] downloading {args.from_db_uri}", flush=True)
    s3_download(args.from_db_uri, local)

    for sid in args.sources:
        status, reason, valid = receipt_state(local, sid)
        cleared = [stage for stage in STAGES if stage in valid]
        print(f"[retry] {sid} status={status} reason={reason} cleared={cleared}", flush=True)
        if status != "Pending":
            raise RuntimeError(f"{sid} is {status} (reason={reason}); a retry cannot resume a closed row")
        if "runtime_check" in cleared:
            raise RuntimeError(f"{sid} already holds a valid runtime_check receipt; drop it from the retry")

    s3_upload(args.out_db_uri, local.read_bytes())
    s3_upload(args.manifest_uri, json.dumps({"batches": {args.batch_name: args.sources}}, indent=2).encode("utf-8"))
    print(f"[retry] wrote {args.out_db_uri} and {args.manifest_uri} ({len(args.sources)} sources)", flush=True)


if __name__ == "__main__":
    main()
