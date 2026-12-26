# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Count the approved queue's finished and unfinished shards per teacher.

Read-only. Prints one row per teacher from the approved agentic and chat manifests plus the shared
ledger and rollout listings, so a driver lane can see how much volume is left before queueing any.

    uv run iris --cluster=marin job run --target-cluster cw-rno2a --job-name shard-census \
      --cpu 2 --memory 8GB --priority interactive --no-wait \
      -- uv run --no-sync python experiments/seed_rollouts/agentic/shard_census.py
"""

import json
from collections import Counter, defaultdict

import pyarrow.parquet as pq
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath

BASE = "s3://marin-rno2a/marin/users/benfeuer/seedtasks/rollouts-20261222"
AGENTIC_ROOT = f"{BASE}-agentic-v2"
CHAT_ROOT = f"{BASE}/nonagentic_chat"
AGENTIC = f"{AGENTIC_ROOT}/manifest.v72.parquet"
CHAT = f"{CHAT_ROOT}/shards.chat.graded.v64.parquet"


def names(directory: str, suffix: str) -> set[str]:
    path = StoragePath(directory)
    return {entry.name.removesuffix(suffix) for entry in path.ls()} if path.exists() else set()


def census(manifest: str, root: str, mode: str) -> None:
    with StoragePath(manifest).open("rb") as stream:
        rows = pq.read_table(stream, columns=["shard_id", "teacher", "task_keys", "pass"]).to_pylist()
    finished = names(f"{root}/rollouts", ".parquet")
    receipts = names(f"{root}/ledger", ".json") if mode == "agentic" else set()
    per_teacher = defaultdict(lambda: Counter(shards=0, tasks=0, passed=0, with_output=0, with_ledger=0))
    for row in rows:
        count = per_teacher[row["teacher"]]
        count["shards"] += 1
        count["tasks"] += len(row["task_keys"])
        count["with_output"] += int(row["shard_id"] in finished)
        count["with_ledger"] += int(row["shard_id"] in receipts)
        count["passed"] += int(row["pass"] == 0)
    for teacher, count in sorted(per_teacher.items()):
        untouched = count["shards"] - count["with_output"]
        print(json.dumps({"mode": mode, "teacher": teacher, **count, "untouched": untouched}), flush=True)


def main() -> None:
    configure_coreweave_s3()
    census(AGENTIC, AGENTIC_ROOT, "agentic")
    census(CHAT, CHAT_ROOT, "chat")


if __name__ == "__main__":
    main()
