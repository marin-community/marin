#!/usr/bin/env python3
"""Compare each stale pin's served content receipts with main's declared release, in-region.

For every stale source this prints the declared upstream pin, the registry's recorded pin, and each
valid stage receipt's served revision, so a lane can tell a real content re-ingest apart from a
metadata-only repin before spending a stage wave.
"""

from __future__ import annotations

import json
import sqlite3
import tempfile
from pathlib import Path
from typing import Any

import fsspec

from experiments.post_training.atlas_v2.adapters.source_specs import convert_rl_data_source
from experiments.post_training.task_curation.sources import all_sources

STALE = [
    "AI-Institute-BSC:SystemVerilog-RL-12k",
    "GoedelLM:RL_dataset_V2/lean4_completion",
    "GoedelLM:RL_dataset_V2/lean4_revision",
    "Nvidia:Nemotron-RL-Agentic-Conversational-Tool-Use-Seed-v1",
    "PrincetonPLI:Goedel-Prover-V3-train/v3-repaired",
    "Tiger-lab:WebInstruct-verified",
    "alea-institute:alea-web-svg",
    "ccore:ThreeJS-3D-Scenes-v2",
    "dattasid:draftforge-cad-engineering-drawings",
    "piyushgupta53:english-to-latex-notation-sft",
    "vinod-anbalagan:chart-reasoning-verified",
    "Praha-Labs:tikz-qwen4-datikz-422k",
    "FACET-Terminal:FACET-Terminal/FACET-Terminal-Tasks-6k",
    "SWE-rebench:ibragim-bad/SWE-rebench-V2.1@sealed-20261124",
    "TaskTrove:DCAgent__exp_rpt_curriculum-easy",
    "TaskTrove:GAIR__OpenSWE__openswe_oss",
    "TaskTrove:smartie-calibforge-rebuilt-v1",
    "POLARIS-Project:Polaris-Dataset-53K",
    "Nemotron:nemotron_ultra_rlvr1/ultra_sft_step3200_reasoning_gym",
]


def fetch(uri: str) -> Path:
    fs, path = fsspec.core.url_to_fs(uri)
    dest = Path(tempfile.mkdtemp()) / "atlas.db"
    with fs.open(path, "rb") as src, dest.open("wb") as dst:
        dst.write(src.read())
    return dest


def decode(value: Any) -> Any:
    if isinstance(value, str):
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            return value
    return value


def receipts(conn: sqlite3.Connection, source_id: str) -> dict[str, dict[str, Any]]:
    rows = conn.execute(
        "SELECT stage, status, revoked_at, stage_commit_sha, output_ref FROM atlas_v2_stage_receipts"
        " WHERE source_id = ? ORDER BY created_at",
        (source_id,),
    ).fetchall()
    valid: dict[str, dict[str, Any]] = {}
    for stage, status, revoked_at, commit_sha, output_ref in rows:
        if status != "valid" or revoked_at is not None:
            continue
        valid[stage] = {"stage_commit_sha": commit_sha, "output_ref": decode(output_ref)}
    return valid


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--db-uri", required=True)
    parser.add_argument("--spec-commit-sha", required=True)
    args = parser.parse_args()

    db = fetch(args.db_uri)
    conn = sqlite3.connect(db)
    sources = all_sources()
    for sid in STALE:
        spec = convert_rl_data_source(sources[sid], spec_commit_sha=args.spec_commit_sha)
        declared = spec.upstream.to_dict()
        row = conn.execute(
            "SELECT status, final_task_count, final_tasks_uri, upstream_json FROM atlas_v2_source_registry"
            " WHERE source_id = ?",
            (sid,),
        ).fetchone()
        held = receipts(conn, sid)
        archive = held.get("archive", {}).get("output_ref", {})
        dedup = held.get("dedup", {}).get("output_ref", {})
        decon = held.get("decontaminate", {}).get("output_ref", {})
        served = archive.get("resolved_revision") or archive.get("repo")
        registry = None if row is None else decode(row[3])
        commits = ",".join(f"{stage}:{info['stage_commit_sha']}" for stage, info in sorted(held.items()))
        print(
            "REPIN"
            f" | {sid}"
            f" | declared={declared.get('repo')}@{declared.get('revision')}"
            f" | served={served}"
            f" | match={served == declared.get('revision')}"
            f" | registry_status={None if row is None else row[0]}"
            f" | registry_pin={(registry or {}).get('revision')}"
            f" | live_tasks={None if row is None else row[1]}"
            f" | dedup_tasks={dedup.get('input_tasks')}"
            f" | decon_retained={decon.get('retained_tasks')}"
            f" | valid={','.join(sorted(held))}"
            f" | commits={commits}",
            flush=True,
        )


if __name__ == "__main__":
    main()
