#!/usr/bin/env python3
"""Print the r5 wave's final stage outcomes for the SWE-smith sources, in region.

Reads the uploaded results DB and the stage reports it points at, so the release record names
the dispositions, row counts and control results without any local data access.
"""

from __future__ import annotations

import json
import sqlite3
import sys
import tempfile
from pathlib import Path

from rigging.filesystem.storage_path import StoragePath

from experiments.post_training.atlas_v2.models import StageName, slug

DEFAULT_DB = "s3://marin-us-east-02a/marin/scratch/atlas-manager/lang-gap/results/swesmith/atlas_v2.db"
STORAGE = "s3://marin-us-east-02a/marin/scratch/atlas-manager/lang-gap/storage"
SOURCES = ("SWE-bench:SWE-smith-java/train", "SWE-bench:SWE-smith-go/train")
RECEIPT_KEYS = (
    "disposition",
    "converted_rows",
    "rejected_rows",
    "retained_tasks",
    "dropped_tasks",
    "dropped_task_ids",
    "start_probes_checked",
    "start_probes_failed",
    "controls_tested",
    "noop_false_positives",
    "oracle_status",
    "oracle_pass_rate",
    "runtime_mode",
    "concurrency_limit",
    "report_uri",
)


def newest_report(source_id: str) -> dict | None:
    reports = sorted(
        ((path.mtime(), path) for path in (StoragePath.parse(STORAGE) / "runtime" / slug(source_id) / "*.json").glob()),
        reverse=True,
    )
    if not reports:
        return None
    _, path = reports[0]
    return json.loads(path.read_text())


def main() -> int:
    db_uri = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_DB
    local = Path(tempfile.mkdtemp()) / "atlas_v2.db"
    StoragePath.parse(db_uri).download_to(str(local))
    conn = sqlite3.connect(local)
    print(f"db={db_uri}", flush=True)
    for source_id in SOURCES:
        row = conn.execute(
            "SELECT status, exclusion_reason, updated_at FROM atlas_v2_source_registry WHERE source_id = ?",
            (source_id,),
        ).fetchone()
        print(f"\n=== {source_id}\nregistry: {row}", flush=True)
        receipts = conn.execute(
            "SELECT stage, output_ref FROM atlas_v2_stage_receipts WHERE source_id = ? ORDER BY created_at",
            (source_id,),
        ).fetchall()
        stages = [stage for stage, _ in receipts]
        expected = [
            stage.value
            for stage in StageName
            if stage.value in ("license_check", "archive", "convert", "dedup", "build_env", "runtime_check")
        ]
        print(f"stages: {', '.join(stages) or '(none)'}", flush=True)
        absent = [stage for stage in expected if stage not in stages]
        if absent:
            print(f"missing: {absent}", flush=True)
        for stage, output_ref in receipts:
            ref = json.loads(output_ref) if isinstance(output_ref, str) else (output_ref or {})
            selected = {key: ref[key] for key in RECEIPT_KEYS if key in ref}
            print(f"  {stage}: " + json.dumps(selected, sort_keys=True, default=str)[:1500], flush=True)
        items = conn.execute(
            "SELECT stage, signature, affected_task_count, diagnosis FROM atlas_v2_ingest_action_items"
            " WHERE source_id = ? AND resolved_at IS NULL",
            (source_id,),
        ).fetchall()
        for stage, signature, count, diagnosis in items:
            print(f"  open action item [{stage}] {signature} x{count}: {diagnosis}"[:1500], flush=True)
        report = newest_report(source_id)
        if report is None:
            print("  runtime report: (none)", flush=True)
            continue
        controls = report["controls"]
        summary = {key: value for key, value in controls.items() if key != "failures"}
        print(f"  runtime report: {json.dumps(summary, sort_keys=True)}", flush=True)
        kinds: dict[str, int] = {}
        for failure in controls["failures"]:
            kinds[failure["control_kind"]] = kinds.get(failure["control_kind"], 0) + 1
        print(f"  runtime failures: {kinds or '{}'}", flush=True)
        for decision in report["triage"]["decisions"][:5]:
            print(f"    triage {decision['classification']} {decision['task_id']}: {decision['diagnosis']}"[:800], flush=True)
    conn.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
