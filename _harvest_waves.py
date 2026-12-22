#!/usr/bin/env python3
"""Read finished waves' `atlas_v2.db` files in-region and report what each source actually cleared.

`status.json` lists a stage in `executed_stages` even when the stage recorded an infrastructure action
item instead of a receipt, so every claim comes from `atlas_v2_stage_receipts`.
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
STAGES = ("license_check", "archive", "convert", "dedup", "build_env", "runtime_check")


def fetch(uri: str) -> Path:
    fs, path = fsspec.core.url_to_fs(uri)
    dest = Path(tempfile.mkdtemp()) / "object"
    with fs.open(path, "rb") as src, dest.open("wb") as dst:
        dst.write(src.read())
    return dest


def wave_sources(wave: str) -> list[str]:
    return json.loads(fetch(f"{PREFIX}/batches/{wave}.json").read_text())["batches"][wave]


def report(db_path: Path, source_ids: list[str]) -> dict[str, Any]:
    conn = sqlite3.connect(db_path)
    out: dict[str, Any] = {}
    for sid in source_ids:
        rows = conn.execute(
            "SELECT stage, status, output_ref, revoked_at FROM atlas_v2_stage_receipts WHERE source_id = ? ORDER BY created_at",
            (sid,),
        ).fetchall()
        row = conn.execute("SELECT status, exclusion_reason FROM atlas_v2_source_registry WHERE source_id = ?", (sid,)).fetchone()
        kept: dict[str, Any] = {}
        for stage, status, output_ref, revoked_at in rows:
            if status != "valid" or revoked_at:
                continue
            ref = json.loads(output_ref) if isinstance(output_ref, str) else (output_ref or {})
            kept[stage] = {
                "disposition": ref.get("disposition"),
                "rule_id": ref.get("rule_id"),
                "reason": ref.get("reason"),
            }
        out[sid] = {
            "registry_status": None if row is None else row[0],
            "exclusion_reason": None if row is None else row[1],
            "cleared": [stage for stage in STAGES if stage in kept],
            "details": kept,
            "runtime_check_valid": "runtime_check" in kept,
        }
    conn.close()
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--waves", nargs="+", required=True)
    args = parser.parse_args()

    for wave in args.waves:
        source_ids = wave_sources(wave)
        db = fetch(f"{PREFIX}/results-{wave}/{wave}/atlas_v2.db")
        rows = report(db, source_ids)
        ready = [sid for sid, row in rows.items() if row["runtime_check_valid"]]
        print(f"=== {wave}: {len(ready)}/{len(source_ids)} cleared runtime_check", flush=True)
        for sid, row in sorted(rows.items()):
            licence = row["details"].get("license_check", {})
            print(
                f"  {'OK ' if row['runtime_check_valid'] else 'NO '} {sid} "
                f"status={row['registry_status']} reason={row['exclusion_reason']} "
                f"licence={licence.get('disposition')}/{licence.get('rule_id')} cleared={row['cleared']}",
                flush=True,
            )
        fs, path = fsspec.core.url_to_fs(f"{PREFIX}/harvest/{wave}.json")
        with fs.open(path, "wb") as f:
            f.write(json.dumps(rows, indent=2, sort_keys=True).encode("utf-8"))


if __name__ == "__main__":
    main()
