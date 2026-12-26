#!/usr/bin/env python3
"""Print one stored SWE-smith task's instruction, ids and mutation patch."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import fsspec
import pyarrow.parquet as pq

TASKS = (
    "s3://marin-us-east-02a/marin/scratch/atlas-manager/lang-gap/storage/deduped/"
    "swe-bench-swe-smith-go-train/0639aae5072f/v2/tasks.parquet"
)


def fetch(uri: str) -> Path:
    fs, path = fsspec.core.url_to_fs(uri)
    dest = Path(tempfile.mkdtemp()) / "tasks.parquet"
    with fs.open(path, "rb") as src, dest.open("wb") as dst:
        dst.write(src.read())
    return dest


def main() -> None:
    table = pq.read_table(fetch(TASKS))
    for row in table.to_pylist():
        if str(row["task_id"]) != "1140":
            continue
        task = json.loads(row["task_json"])
        config = {}
        for resource in task["resources"]["verifier"]:
            if resource["path"] == "config.json":
                import base64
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
