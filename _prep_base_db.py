#!/usr/bin/env python3
"""Derive the pending-lineage-73 read-only base DB: reopen the 73 rows and revoke their stale receipts.

The live catalog holds a `license_check` ruling receipt for each of these rows (`exclude /
license-missing`, "Pinned license evidence is missing"), and `run_license_check` returns an existing
valid receipt unchanged. The rows are reopened as `Pending` and every receipt from `license_check`
downstream is revoked, so a wave re-decides all six pre-QC stages on the new upstream pins.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import fsspec

from experiments.post_training.atlas_v2.db import LocalAtlasDb
from experiments.post_training.atlas_v2.models import SourceStatus, StageName

REVOKE_REASON = "lineage-73: the row now follows a verified upstream license pin; re-decide stage 1"


def s3_download(uri: str, dest: Path) -> None:
    fs, path = fsspec.core.url_to_fs(uri)
    with fs.open(path, "rb") as src, dest.open("wb") as dst:
        dst.write(src.read())


def s3_upload(uri: str, data: bytes, *, attempts: int = 4) -> None:
    for attempt in range(1, attempts + 1):
        try:
            fs, path = fsspec.core.url_to_fs(uri)
            with fs.open(path, "wb") as f:
                f.write(data)
            return
        except OSError as exc:
            if attempt == attempts:
                raise
            print(f"[prep] upload of {uri} failed ({type(exc).__name__}), retrying ({attempt}/{attempts})", flush=True)
            time.sleep(2**attempt)


def reopen(db: LocalAtlasDb, source_ids: list[str]) -> dict[str, Any]:
    report: dict[str, Any] = {}
    with db.transaction() as tx:
        for sid in source_ids:
            event = tx.revoke_stages(
                source_id=sid,
                stages=[StageName.LICENSE_CHECK],
                revoked_by_stage=StageName.LICENSE_CHECK.value,
                revoked_reason=REVOKE_REASON,
            )
            tx.admit_registry_pending(source_id=sid)
            report[sid] = {"revoked_stages": [stage.value for stage in event.revoked_stages]}
    return report


def verify(db: LocalAtlasDb, source_ids: list[str], report: dict[str, Any]) -> None:
    residual: list[str] = []
    for sid in source_ids:
        row = db.get_registry_row(sid)
        if row is None or row.status is not SourceStatus.PENDING or row.exclusion_reason is not None:
            residual.append(f"{sid}: status={None if row is None else row.status} reason={None if row is None else row.exclusion_reason}")
        held = db.get_valid_receipts(sid)
        if held:
            residual.append(f"{sid}: still holds valid receipts {[stage.value for stage in held]}")
        report[sid]["status"] = None if row is None else row.status.value
        report[sid]["exclusion_reason"] = None if row is None else row.exclusion_reason
    if residual:
        raise RuntimeError("base DB was not reopened cleanly:\n" + "\n".join(residual))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-db-uri", required=True)
    parser.add_argument("--out-uri", required=True)
    parser.add_argument("--report-uri", required=True)
    parser.add_argument("--plan", required=True)
    parser.add_argument("--batches-prefix", required=True)
    args = parser.parse_args()

    plan: dict[str, list[str]] = json.loads(Path(args.plan).read_text())
    source_ids = [sid for wave in plan.values() for sid in wave]
    if len(set(source_ids)) != len(source_ids):
        raise ValueError("a source is assigned to two waves")
    local = Path("/tmp/pending_lineage_73_base.db")
    print(f"[prep] downloading {args.base_db_uri}", flush=True)
    s3_download(args.base_db_uri, local)
    db = LocalAtlasDb(str(local))
    report = reopen(db, source_ids)
    verify(db, source_ids, report)
    revoked = sum(len(row["revoked_stages"]) for row in report.values())
    print(f"[prep] reopened {len(source_ids)} rows as Pending; revoked {revoked} stage receipts", flush=True)
    s3_upload(args.out_uri, local.read_bytes())
    s3_upload(args.report_uri, json.dumps(report, indent=2, sort_keys=True).encode("utf-8"))
    for wave, ids in plan.items():
        manifest = {"batches": {wave: ids}}
        s3_upload(f"{args.batches_prefix.rstrip('/')}/{wave}.json", json.dumps(manifest, indent=2).encode("utf-8"))
    print(f"[prep] wrote {args.out_uri} and {len(plan)} wave manifests under {args.batches_prefix}", flush=True)


if __name__ == "__main__":
    main()
