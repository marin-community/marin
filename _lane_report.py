#!/usr/bin/env python3
"""Report the whole lane in one pass: every source's registry status and cleared stages, per wave.

The lane's handoff is a source-by-source claim, and a source can appear in an original wave and again in a
retry. This reads each wave's `atlas_v2.db` in-region, keeps the strongest evidence for each source, and
prints one `cleared / not cleared` verdict plus the wave DB that holds it.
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
WAVES = (
    "bbh1",
    "bbh2",
    "bbh3",
    "bbh4",
    "bbh5",
    "eval1",
    "eval2",
    "harbor1",
    "harbor2",
    "harbor3",
    "harbor1-retry",
    "harbor2-retry",
    "harbor3-retry",
)


def fetch(uri: str) -> Path | None:
    fs, path = fsspec.core.url_to_fs(uri)
    if not fs.exists(path):
        return None
    dest = Path(tempfile.mkdtemp()) / "object"
    with fs.open(path, "rb") as src, dest.open("wb") as dst:
        dst.write(src.read())
    return dest


def wave_sources(wave: str) -> list[str] | None:
    manifest = fetch(f"{PREFIX}/batches/{wave}.json")
    if manifest is None:
        return None
    return list(json.loads(manifest.read_text())["batches"][wave])


def source_state(db_path: Path, source_id: str) -> dict[str, Any]:
    conn = sqlite3.connect(db_path)
    row = conn.execute(
        "SELECT status, exclusion_reason FROM atlas_v2_source_registry WHERE source_id = ?", (source_id,)
    ).fetchone()
    rows = conn.execute(
        "SELECT stage, status, output_ref, revoked_at FROM atlas_v2_stage_receipts "
        "WHERE source_id = ? ORDER BY created_at",
        (source_id,),
    ).fetchall()
    conn.close()
    cleared: list[str] = []
    licence: dict[str, Any] = {}
    for stage, status, output_ref, revoked_at in rows:
        if status != "valid" or revoked_at:
            continue
        ref = json.loads(output_ref) if isinstance(output_ref, str) else (output_ref or {})
        if stage == "license_check":
            licence = {"disposition": ref.get("disposition"), "rule_id": ref.get("rule_id")}
        if ref.get("disposition") in ("pass", "permit"):
            cleared.append(stage)
    return {
        "registry_status": None if row is None else row[0],
        "exclusion_reason": None if row is None else row[1],
        "cleared": [stage for stage in STAGES if stage in cleared],
        "licence": licence,
        "runtime_check_valid": "runtime_check" in cleared,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--waves", nargs="+", default=list(WAVES))
    parser.add_argument("--upload-uri", default=f"{PREFIX}/harvest/lane-report.json")
    args = parser.parse_args()

    report: dict[str, Any] = {}
    for wave in args.waves:
        source_ids = wave_sources(wave)
        if source_ids is None:
            print(f"=== {wave}: no batch manifest", flush=True)
            continue
        db = fetch(f"{PREFIX}/results-{wave}/{wave}/atlas_v2.db")
        if db is None:
            print(f"=== {wave}: no wave DB yet ({len(source_ids)} sources)", flush=True)
            continue
        ready = 0
        for sid in source_ids:
            state = source_state(db, sid)
            state["wave"] = wave
            report[sid] = state if sid not in report else _stronger(report[sid], state)
            ready += state["runtime_check_valid"]
        print(f"=== {wave}: {ready}/{len(source_ids)} cleared runtime_check in this wave", flush=True)

    cleared = sorted(sid for sid, state in report.items() if state["runtime_check_valid"])
    blocked = {sid: state for sid, state in sorted(report.items()) if not state["runtime_check_valid"]}
    print(f"\nTOTAL {len(cleared)}/{len(report)} sources cleared", flush=True)
    for sid in cleared:
        print(f"  OK  {sid}  [{report[sid]['wave']}]", flush=True)
    for sid, state in blocked.items():
        print(
            f"  NO  {sid}  wave={state['wave']} status={state['registry_status']} "
            f"reason={state['exclusion_reason']} cleared={state['cleared']}",
            flush=True,
        )

    fs, path = fsspec.core.url_to_fs(args.upload_uri)
    with fs.open(path, "wb") as writer:
        writer.write(json.dumps(report, indent=2, sort_keys=True).encode("utf-8"))
    print(f"\nwrote {args.upload_uri}", flush=True)


def _stronger(existing: dict[str, Any], new: dict[str, Any]) -> dict[str, Any]:
    """Keep the entry with the most cleared stages, so a retry that clears wins over its original wave."""
    return new if len(new["cleared"]) > len(existing["cleared"]) else existing


if __name__ == "__main__":
    main()
