# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Count the pool shard manifest by harness, teacher, runner and source, in-region."""

import argparse
import collections
import json

from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.evaluation.corpus import parquet_rows

SHARDS = "s3://marin-rno2a/marin/users/benfeuer/seedtasks/rollouts-20261222/shards.parquet"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shards", default=SHARDS)
    parser.add_argument("--only", action="store_true", help="Count the agentic shards of the standard runner only.")
    arguments = parser.parse_args()
    configure_coreweave_s3()
    counts: collections.Counter = collections.Counter()
    tasks: collections.Counter = collections.Counter()
    columns = ("harness", "teacher", "agentic", "runner", "source", "task_keys")
    for row in parquet_rows(StoragePath(arguments.shards), columns=columns):
        if arguments.only and not (row["agentic"] and row["runner"] == "shard"):
            continue
        key = (row["harness"], row["teacher"], row["runner"])
        counts[key] += 1
        tasks[key] += len(row["task_keys"])
    print(
        json.dumps(
            {" ".join(key): {"shards": value, "tasks": tasks[key]} for key, value in sorted(counts.items())},
            indent=1,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
