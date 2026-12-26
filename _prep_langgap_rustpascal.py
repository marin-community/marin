#!/usr/bin/env python3
"""Prepare the RustEvo2/Pascal base DB and wave manifest in-region.

Seeds from the newest daily live catalog, runs ``spec_sync`` for the three declared sources so each
starts ``Pending`` with no valid receipts, then uploads the base SQLite DB and a single-batch
manifest.
"""

import json
import sys
from pathlib import Path

import fsspec

from experiments.post_training.atlas_v2.adapters.source_specs import convert_rl_data_source
from experiments.post_training.atlas_v2.db import LocalAtlasDb
from experiments.post_training.atlas_v2.models import SourceStatus
from experiments.post_training.atlas_v2.stages.spec_sync import run_spec_sync
from experiments.post_training.task_curation.sources import all_sources

SCRATCH = "s3://marin-us-east-02a/marin/scratch/atlas-manager/lang-gap"
DAILY = "s3://marin-us-east-02a/marin/scratch/atlas-manager/daily"
BATCH = "rustpascal"
SOURCES = (
    "Tankoha:pascal-dialects-sft-v1/train",
    "Tankoha:pascal-dialects-sft-v1/valid",
    "SYSUSELab:RustEvo2",
)


def download(uri: str, dest: Path) -> None:
    fs, path = fsspec.core.url_to_fs(uri)
    with fs.open(path, "rb") as reader, dest.open("wb") as writer:
        while chunk := reader.read(1 << 22):
            writer.write(chunk)


def upload(uri: str, data: bytes) -> None:
    fs, path = fsspec.core.url_to_fs(uri)
    with fs.open(path, "wb") as writer:
        writer.write(data)


def newest_live_db() -> str:
    fs, path = fsspec.core.url_to_fs(DAILY)
    matches = sorted(fs.glob(path.rstrip("/") + "/*/atlas_v2_live.db"))
    if not matches:
        raise RuntimeError(f"No live catalog under {DAILY}")
    return fs.unstrip_protocol(matches[-1])


def main() -> int:
    commit = sys.argv[1]
    live_db = sys.argv[2] if len(sys.argv) > 2 else newest_live_db()
    print(f"[prep] live={live_db} commit={commit}", flush=True)
    local = Path("/tmp/rustpascal_base.db")
    download(live_db, local)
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
        print(f"[prep] {source_id} Pending", flush=True)
    base_uri = f"{SCRATCH}/base/atlas_v2_base_{BATCH}.db"
    upload(base_uri, local.read_bytes())
    upload(f"{SCRATCH}/batches/{BATCH}.json", json.dumps({"batches": {BATCH: list(SOURCES)}}, indent=2).encode())
    print(f"[prep] base={base_uri}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
