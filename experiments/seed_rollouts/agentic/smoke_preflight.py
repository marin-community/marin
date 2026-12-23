# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Print what the harness smoke's tasks are: their instruction, environment and setup files, in-region."""

import argparse
import json

import pyarrow.parquet as pq
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.evaluation.corpus import parquet_rows

MANIFEST = "s3://marin-rno2a/marin/users/benfeuer/seedtasks/rollouts-20261222-agentic-smoke/manifest.parquet"
POOL = "s3://marin-rno2a/marin/users/benfeuer/seedtasks/rollouts-20261222/seed_tasks.filtered.v2.parquet"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default=MANIFEST)
    parser.add_argument("--pool", default=POOL)
    parser.add_argument("--characters", type=int, default=400)
    arguments = parser.parse_args()
    configure_coreweave_s3()
    with StoragePath(arguments.manifest).open("rb") as handle:
        rows = pq.read_table(handle).to_pylist()
    wanted = {key for row in rows for key in row["task_keys"]}
    summary = {}
    columns = ("POOL_TASK_KEY", "TASK", "ENVIRONMENT", "ENVIRONMENT_FILES", "WORKDIR")
    for row in parquet_rows(StoragePath(arguments.pool), columns=columns):
        key = row["POOL_TASK_KEY"]
        if key not in wanted or key in summary:
            continue
        files = json.loads(row["ENVIRONMENT_FILES"]) if row["ENVIRONMENT_FILES"] else {}
        summary[key] = {
            "task": (row["TASK"] or "")[: arguments.characters],
            "environment": (row["ENVIRONMENT"] or "")[: arguments.characters],
            "workdir": row["WORKDIR"],
            "setup_files": sorted(files)[:8],
            "setup_file_count": len(files),
        }
    print(json.dumps({row["shard_id"]: [summary.get(key) for key in row["task_keys"]] for row in rows}, indent=1))


if __name__ == "__main__":
    main()
