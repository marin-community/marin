# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Audit the published teacher plans: shard counts, task sizes, held sources, FACET admission."""

import json
import statistics
import sys

from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath

QUEUE = "s3://marin-rno2a/marin/users/benfeuer/seedtasks/rollouts-20261222-autobalance"
ROOT = "s3://marin-rno2a/marin/users/benfeuer/seedtasks/rollouts-20261222-agentic-v2"
BASE = "s3://marin-rno2a/marin/users/benfeuer/seedtasks/rollouts-20261222"
RECEIPT = f"{BASE}/held_sources/approved-facet-atlas.v95.json"


def summarize(rows) -> dict:
    sizes = sorted(len(row["task_keys"]) for row in rows)
    return {
        "shards": len(rows),
        "tasks_mean": round(statistics.mean(sizes), 1) if sizes else 0,
        "tasks_p50": sizes[len(sizes) // 2] if sizes else 0,
        "tasks_max": sizes[-1] if sizes else 0,
    }


def read_plan(teacher: str) -> list[dict]:
    path = StoragePath(f"{QUEUE}/queue/{teacher}/plan.jsonl")
    if not path.exists():
        return []
    with path.open("r") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def main() -> None:
    configure_coreweave_s3()
    report: dict[str, dict] = {}
    for teacher in sys.argv[1:]:
        rows = read_plan(teacher)
        entry = summarize(rows) if rows else {"shards": 0}
        entry["facet_v95"] = sum(1 for row in rows if str(row["shard_id"]).startswith("v95-facet-atlas-v1"))
        sources: dict[str, int] = {}
        for row in rows:
            sources[row["source"]] = sources.get(row["source"], 0) + 1
        entry["top_sources"] = sorted(sources.items(), key=lambda item: -item[1])[:3]
        report[teacher] = entry
    manifests = {entry.name for entry in StoragePath(ROOT).ls() if "manifest" in entry.name}
    report["__manifests"] = sorted(manifests)[:12]
    report["__receipt_exists"] = StoragePath(RECEIPT).exists()
    held_dir = sorted(entry.name for entry in StoragePath(f"{BASE}/held_sources").ls())[:12]
    report["__held_sources_dir"] = held_dir
    print(json.dumps(report, default=str, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
