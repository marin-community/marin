#!/usr/bin/env python3
"""Print one stored SWE-smith task's instruction, ids and mutation patch."""

from __future__ import annotations

import base64
import json
import tempfile
from pathlib import Path

import pyarrow.parquet as pq
from rigging.filesystem.storage_path import StoragePath

TASKS = (
    "s3://marin-us-east-02a/marin/scratch/atlas-manager/lang-gap/storage/deduped/"
    "swe-bench-swe-smith-go-train/0639aae5072f/v2/tasks.parquet"
)
TASK_ID = "1140"


def main() -> None:
    local = Path(tempfile.mkdtemp()) / "tasks.parquet"
    StoragePath.parse(TASKS).download_to(str(local))
    for row in pq.read_table(local).to_pylist():
        if str(row["task_id"]) != TASK_ID:
            continue
        task = json.loads(row["task_json"])
        config = {}
        for resource in task["resources"]["verifier"]:
            if resource["path"] == "config.json":
                config = json.loads(base64.b64decode(resource["source"]["content_base64"]))
        print("instance:", task.get("labels", {}).get("instance"), flush=True)
        print("has_golden_control:", row["has_golden_control"], flush=True)
        print("workdir:", config.get("workdir"), flush=True)
        print("patch:", flush=True)
        print(config.get("bug_patch"), flush=True)
        print("instruction:", flush=True)
        print(task["context"]["events"][0]["content"][-600:], flush=True)
        break


if __name__ == "__main__":
    main()
