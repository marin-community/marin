#!/usr/bin/env python3
"""Harvest the repin wave DBs into one compact receipt table for STATUS.md."""

from __future__ import annotations

import argparse
import json
import sqlite3
import tempfile
from pathlib import Path
from typing import Any

from rigging.filesystem.transfer import copy

STAGES = [
    "license_check",
    "archive",
    "convert",
    "dedup",
    "build_env",
    "runtime_check",
    "qc_review",
    "decontaminate",
    "commit_db",
]


def decode(value: Any) -> Any:
    if isinstance(value, str):
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            return value
    return value


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--db-uri", nargs="+", required=True)
    parser.add_argument("--sources", default="", help="Comma-separated source ids to keep.")
    args = parser.parse_args()
    keep = {sid.strip() for sid in args.sources.split(",") if sid.strip()}

    for uri in args.db_uri:
        local = Path(tempfile.mkdtemp()) / "atlas_v2.db"
        copy(uri, str(local))
        conn = sqlite3.connect(local)
        print(f"### {uri}", flush=True)
        rows = conn.execute(
            "SELECT source_id, status, final_task_count, final_tasks_sha256, final_tasks_uri, upstream_json"
            " FROM atlas_v2_source_registry ORDER BY source_id"
        ).fetchall()
        for sid, status, count, sha, tasks_uri, upstream in rows:
            if keep and sid not in keep:
                continue
            pin = decode(upstream) or {}
            receipts = conn.execute(
                "SELECT stage, status, revoked_at, receipt_id, output_ref FROM atlas_v2_stage_receipts"
                " WHERE source_id = ? ORDER BY created_at",
                (sid,),
            ).fetchall()
            valid = {}
            for stage, rstatus, revoked_at, receipt_id, output_ref in receipts:
                if rstatus == "valid" and revoked_at is None:
                    valid[stage] = {"receipt_id": receipt_id, "output_ref": decode(output_ref)}
            missing = [stage for stage in STAGES if stage not in valid]
            qc = valid.get("qc_review", {}).get("output_ref", {})
            decon = valid.get("decontaminate", {}).get("output_ref", {})
            print(
                "REPINHARVEST"
                f" | {sid}"
                f" | status={status}"
                f" | tasks={count}"
                f" | sha={(sha or '')[:16]}"
                f" | pin={pin.get('repo')}@{pin.get('revision')}"
                f" | qc={qc.get('verdict')}/{qc.get('judge_model')}/{(qc.get('panel_uri') or '')[-60:]}"
                f" | decon={decon.get('contaminated_tasks')}->{decon.get('retained_tasks')}"
                f" | missing={','.join(missing) if missing else 'none'}",
                flush=True,
            )
            print(f"   receipts | {sid} | " + " ".join(f"{stage}={valid[stage]['receipt_id']}" for stage in STAGES if stage in valid), flush=True)
            print(f"   final    | {sid} | {tasks_uri}", flush=True)


if __name__ == "__main__":
    main()
