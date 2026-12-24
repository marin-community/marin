#!/usr/bin/env python3
"""Publish a retry base DB from a finished wave, so a retry resumes at the stage that failed.

A retry that starts from the lane's reopened base DB re-decides stages 1-4 for nothing. Copying the wave's
own `atlas_v2.db` keeps every valid receipt, so the worker runs only the stages that hold no receipt. A row
the wave excluded is reopened: its excluding stage receipt is revoked with its downstream cascade and the row
returns to `Pending`, because a retry of an excluded row is otherwise skipped.
"""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import fsspec

from experiments.post_training.atlas_v2.db import LocalAtlasDb
from experiments.post_training.atlas_v2.models import SourceStatus, StageName

STAGES = ("license_check", "archive", "convert", "dedup", "build_env", "runtime_check")


def s3_download(uri: str, dest: Path) -> None:
    fs, path = fsspec.core.url_to_fs(uri)
    with fs.open(path, "rb") as src, dest.open("wb") as dst:
        dst.write(src.read())


def s3_upload(uri: str, data: bytes) -> None:
    fs, path = fsspec.core.url_to_fs(uri)
    with fs.open(path, "wb") as f:
        f.write(data)


def cleared_stages(db: LocalAtlasDb, source_id: str) -> list[str]:
    valid = db.get_valid_receipts(source_id)
    return [stage for stage in STAGES if StageName(stage) in valid]


def reopen(db: LocalAtlasDb, source_id: str, stage: StageName, reason: str) -> None:
    with db.transaction() as tx:
        tx.revoke_stages(
            source_id=source_id,
            stages=[stage],
            revoked_by_stage=stage.value,
            revoked_reason=reason,
        )
        tx.admit_registry_pending(source_id=source_id)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--from-db-uri", required=True)
    parser.add_argument("--out-db-uri", required=True)
    parser.add_argument("--manifest-uri", required=True)
    parser.add_argument("--batch-name", required=True)
    parser.add_argument("--sources", nargs="+", required=True)
    parser.add_argument(
        "--reopen-stage",
        action="append",
        default=[],
        choices=[stage for stage in STAGES],
        help="Revoke this stage (and its downstream cascade) for an excluded row and reopen it as Pending.",
    )
    parser.add_argument("--reopen-reason", default="retry after the recorded pre-QC failure")
    args = parser.parse_args()

    local = Path(tempfile.mkdtemp()) / "retry_base.db"
    print(f"[retry] downloading {args.from_db_uri}", flush=True)
    s3_download(args.from_db_uri, local)
    db = LocalAtlasDb(str(local))

    for sid in args.sources:
        row = db.get_registry_row(sid)
        if row is None:
            raise RuntimeError(f"{sid} is absent from {args.from_db_uri}")
        cleared = cleared_stages(db, sid)
        print(f"[retry] {sid} status={row.status} reason={row.exclusion_reason} cleared={cleared}", flush=True)
        if row.status is SourceStatus.EXCLUDED:
            if not args.reopen_stage:
                raise RuntimeError(f"{sid} is Excluded (reason={row.exclusion_reason}); pass --reopen-stage")
            for stage_value in args.reopen_stage:
                reopen(db, sid, StageName(stage_value), args.reopen_reason)
            row = db.get_registry_row(sid)
            cleared = cleared_stages(db, sid)
            print(f"[retry] {sid} reopened -> status={row.status} cleared={cleared}", flush=True)
        if row.status is not SourceStatus.PENDING:
            raise RuntimeError(f"{sid} is {row.status}; a retry cannot resume a closed row")
        if "runtime_check" in cleared:
            raise RuntimeError(f"{sid} already holds a valid runtime_check receipt; drop it from the retry")

    s3_upload(args.out_db_uri, local.read_bytes())
    s3_upload(args.manifest_uri, json.dumps({"batches": {args.batch_name: args.sources}}, indent=2).encode("utf-8"))
    print(f"[retry] wrote {args.out_db_uri} and {args.manifest_uri} ({len(args.sources)} sources)", flush=True)


if __name__ == "__main__":
    main()
