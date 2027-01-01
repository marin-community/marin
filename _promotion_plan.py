#!/usr/bin/env python3
"""In-region: emit the live-Postgres promotion plan for the promoted wave catalogs.

Reads each finished wave catalog, collects the ``Available`` registry rows and every valid stage
receipt that the row's ``commit_db`` receipt pins, and prints one base64/zlib payload per source so
the plan can be applied through the Marina SQL role from the workstation.
"""

from __future__ import annotations

import base64
import json
import sqlite3
import sys
import tempfile
import zlib
from datetime import UTC, datetime
from pathlib import Path

import fsspec

PREFIX = "s3://marin-us-east-02a/marin/scratch/atlas-manager/burndown-pending-0101/shard-5/results"

DEFAULT_WAVES = [
    "pilot-multipl-e-go",
]

STAGES = (
    "license_check",
    "archive",
    "convert",
    "dedup",
    "build_env",
    "runtime_check",
    "qc_review",
    "decontaminate",
    "commit_db",
)


def plan_for(db_uri: str) -> list[dict[str, object]]:
    local = Path(tempfile.mkdtemp()) / "atlas_v2.db"
    fs, path = fsspec.core.url_to_fs(db_uri)
    with fs.open(path, "rb") as reader, local.open("wb") as writer:
        writer.write(reader.read())
    rows: list[dict[str, object]] = []
    with sqlite3.connect(f"file:{local}?mode=ro", uri=True) as conn:
        conn.row_factory = sqlite3.Row
        available = conn.execute(
            "select * from atlas_v2_source_registry where status = 'Available' order by source_id"
        ).fetchall()
        for registry in available:
            source_id = registry["source_id"]
            receipts = []
            for receipt in conn.execute(
                "select receipt_id, stage, status, stage_commit_sha, input_pin, output_ref, created_at "
                "from atlas_v2_stage_receipts where source_id = ? and status = 'valid' order by stage",
                (source_id,),
            ):
                output = receipt["output_ref"]
                pin = receipt["input_pin"]
                receipts.append(
                    {
                        "receipt_id": receipt["receipt_id"],
                        "stage": receipt["stage"],
                        "status": receipt["status"],
                        "stage_commit_sha": receipt["stage_commit_sha"],
                        "input_pin": json.loads(pin) if isinstance(pin, str) else pin,
                        "output_ref": json.loads(output) if isinstance(output, str) else output,
                        "created_at": receipt["created_at"],
                    }
                )
            row = dict(registry)
            rows.append(
                {
                    "source_id": source_id,
                    "registry": dict(row),
                    "receipts": receipts,
                }
            )
    return rows


def promoted_sources(wave: str) -> list[str]:
    """The sources the wave finished as ``Available`` (from its own status.json)."""
    status_uri = f"{PREFIX}/{wave}/status.json"
    fs, path = fsspec.core.url_to_fs(status_uri)
    status = json.loads(fs.cat(path))
    return sorted(
        source_id for source_id, entry in status.get("done", {}).items() if entry.get("status") == "Available"
    )


def main() -> int:
    waves = sys.argv[1:] or DEFAULT_WAVES
    for wave in waves:
        db_uri = f"{PREFIX}/{wave}/atlas_v2.db"
        try:
            rows = plan_for(db_uri)
            wanted = set(promoted_sources(wave))
        except Exception as error:  # noqa: BLE001 - report and continue with the other waves
            print(f"[plan] {wave}: {type(error).__name__}: {error}", flush=True)
            continue
        rows = [row for row in rows if row["source_id"] in wanted]
        print(f"[plan] {wave}: {len(rows)} promoted sources", flush=True)
        for row in rows:
            stages = ",".join(receipt["stage"] for receipt in row["receipts"])
            print(
                f"[summary] {row['source_id']} | {row['registry']['final_task_count']} tasks | "
                f"commit={row['registry']['commit_receipt_id']} | stages={stages}",
                flush=True,
            )
            payload = json.dumps(
                {"wave": wave, "promoted_at": datetime.now(UTC).isoformat(), **row},
                sort_keys=True,
                default=str,
            ).encode()
            print(f"[payload] {base64.b64encode(zlib.compress(payload, 9)).decode()}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
