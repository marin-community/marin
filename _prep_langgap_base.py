#!/usr/bin/env python3
"""Prepare the SWE-smith base DB and wave manifest in-region.

Seeds from the newest daily live catalog, runs ``spec_sync`` for the two declared sources so each starts
``Pending`` with no valid receipts, then uploads the base SQLite DB and a single-batch manifest.
"""

import json
import sys
from pathlib import Path

from rigging.filesystem.storage_path import StoragePath

from experiments.post_training.atlas_v2.adapters.source_specs import convert_rl_data_source
from experiments.post_training.atlas_v2.db import LocalAtlasDb
from experiments.post_training.atlas_v2.models import SourceStatus
from experiments.post_training.atlas_v2.stages.spec_sync import run_spec_sync
from experiments.post_training.task_curation.sources import all_sources

SCRATCH = "s3://marin-us-east-02a/marin/scratch/atlas-manager/lang-gap"
DAILY = "s3://marin-us-east-02a/marin/scratch/atlas-manager/daily"
BATCH = "swesmith"
SOURCES = ("SWE-bench:SWE-smith-java/train", "SWE-bench:SWE-smith-go/train")


def newest_live_db() -> str:
    matches = sorted(str(path) for path in (StoragePath.parse(DAILY) / "*" / "atlas_v2_live.db").glob())
    if not matches:
        raise RuntimeError(f"No live catalog under {DAILY}")
    return matches[-1]


def main() -> int:
    commit = sys.argv[1]
    live_db = sys.argv[2] if len(sys.argv) > 2 else newest_live_db()
    print(f"[prep] live={live_db} commit={commit}", flush=True)
    local = Path("/tmp/swesmith_base.db")
    StoragePath.parse(live_db).download_to(str(local))
    db = LocalAtlasDb(str(local))
    raw = all_sources()
    missing = [source_id for source_id in SOURCES if source_id not in raw]
    if missing:
        raise RuntimeError(f"Undeclared sources: {missing}")
    specs = [convert_rl_data_source(raw[source_id], spec_commit_sha=commit) for source_id in SOURCES]
    events = run_spec_sync(db, specs, git_commit_sha=commit, on_main=True)
    print(f"[prep] spec_sync events={len(events)}", flush=True)
    for source_id in SOURCES:
        row = db.get_registry_row(source_id)
        if row is None or row.status is not SourceStatus.PENDING or row.exclusion_reason is not None:
            raise RuntimeError(f"{source_id} is not Pending: {row}")
        if db.get_valid_receipts(source_id):
            raise RuntimeError(f"{source_id} unexpectedly holds valid receipts")
    print("[prep] both rows are Pending with no valid receipts", flush=True)
    base_uri = f"{SCRATCH}/base/atlas_v2_base_{BATCH}.db"
    StoragePath.parse(base_uri).upload_from(str(local))
    StoragePath.parse(f"{SCRATCH}/batches/{BATCH}.json").write_text(
        json.dumps({"batches": {BATCH: list(SOURCES)}}, indent=2)
    )
    print(f"[prep] base={base_uri}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
