#!/usr/bin/env python3
"""In-region: emit the insert-only Pending registration plan for ScienceCUA."""

from __future__ import annotations

import json
import sqlite3
import tempfile
from pathlib import Path

import click

from experiments.post_training.atlas_v2.adapters.source_specs import convert_rl_data_source
from experiments.post_training.atlas_v2.db import LocalAtlasDb
from experiments.post_training.atlas_v2.stages.spec_sync import run_spec_sync
from experiments.post_training.task_curation.sources import all_sources

SOURCE_ID = "DeepAutonomy:ScienceCUA"


@click.command()
@click.option("--spec-commit-sha", required=True)
def main(spec_commit_sha: str) -> None:
    raw_map = all_sources()
    raw = raw_map[SOURCE_ID]
    spec = convert_rl_data_source(raw, spec_commit_sha=spec_commit_sha)
    print(
        f"[sciencecua] source_id={spec.source_id} intended_use={spec.intended_use} "
        f"source_type={spec.resolve_source_type().value} tags={sorted(spec.tags)}",
        flush=True,
    )
    with tempfile.TemporaryDirectory() as tmp:
        db_path = Path(tmp) / "atlas_v2.db"
        db = LocalAtlasDb(str(db_path))
        events = run_spec_sync(db=db, specs=[spec], git_commit_sha=spec_commit_sha, on_main=True)
        print(f"[sciencecua] spec_sync_events={len(events)}", flush=True)
        with sqlite3.connect(db_path) as conn:
            conn.row_factory = sqlite3.Row
            row = dict(
                conn.execute("select * from atlas_v2_source_registry where source_id = ?", (SOURCE_ID,)).fetchone()
            )
        registry = {
            "source_id": row["source_id"],
            "status": row["status"],
            "exclusion_reason": row["exclusion_reason"],
            "replacement_source_id": row["replacement_source_id"],
            "parent_source_id": row["parent_source_id"],
            "spec_digest": row["spec_digest"],
            "upstream_digest": row["upstream_digest"],
            "converter_digest": row["converter_digest"],
            "env_digest": row["env_digest"],
            "grader_digest": row["grader_digest"],
            "modes_digest": row["modes_digest"],
            "modes_json": row["modes_json"],
            "spec_commit_sha": row["spec_commit_sha"],
            "on_main": bool(row["on_main"]),
            "upstream_json": row["upstream_json"],
            "updated_at": row["updated_at"],
            "intended_use": row["intended_use"],
            "declared_tags_json": row["declared_tags_json"],
            "final_tasks_uri": row["final_tasks_uri"],
            "final_tasks_sha256": row["final_tasks_sha256"],
            "final_task_count": row["final_task_count"],
            "commit_receipt_id": row["commit_receipt_id"],
        }
        payload = {
            "source_id": SOURCE_ID,
            "registry": registry,
            "receipts": [],
            "promotion": None,
            "promoted_at": row["updated_at"],
        }
        print("PLAN-JSONL " + json.dumps(payload, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
