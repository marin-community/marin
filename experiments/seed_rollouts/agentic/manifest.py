# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Publish the dispatchable agentic shard manifest: pi-harness shards with their region, account and stream.

The pool's shard manifest covers both harnesses and all three runners. Main's rollout path builds the pi
harness only, so the opencode-harness shards wait for the Harbor package path, and the two special runners
(Open-DeepResearch live search and SysBench) need harnesses the driver does not have. The rows whose setup
files stay external are held by the pool filter, so this drops their task keys from every shard and keeps a
shard only while it has tasks left.

Each remaining shard is dealt onto its teacher's placement slot, which fixes the region it runs in, the
Daytona account that holds its sandbox and the runner stream that owns it. The deal follows (pass,
queue_position) order, so a runner's shards are in pass order.

    uv run --no-sync python experiments/seed_rollouts/agentic/manifest.py \
      --out s3://marin-rno2a/.../rollouts-20261222-agentic/manifest.parquet
"""

import argparse
import json
from collections import Counter, defaultdict

import pyarrow as pa
import pyarrow.parquet as pq
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.evaluation.corpus import parquet_rows

from experiments.seed_rollouts.agentic.placement import Slot, placements
from experiments.seed_rollouts.agentic.setup_paths import stages_its_context
from experiments.seed_rollouts.agentic.teachers import teachers
from experiments.seed_rollouts.modes import source_tools_enabled
from experiments.seed_rollouts.source_holds import AGGREGATE_ONLY_SOURCES

SHARDS = "s3://marin-rno2a/marin/users/benfeuer/seedtasks/rollouts-20261222/shards.parquet"
HELD = "s3://marin-rno2a/marin/users/benfeuer/seedtasks/rollouts-20261222/env_inline_unresolved.parquet"
POOL = "s3://marin-rno2a/marin/users/benfeuer/seedtasks/rollouts-20261222/seed_tasks.filtered.mode.graded.all.v2.parquet"
HARNESSES = ("pi", "opencode", "shell")
RUNNER = "shard"
SHARD_FIELDS = (
    "shard_id",
    "source",
    "teacher",
    "teacher_repo",
    "teacher_revision",
    "teacher_license",
    "region",
    "agentic",
    "harness",
    "atlas_source_id",
    "license_lineage",
    "pool",
    "pool_revision",
)


def held_keys(path: str) -> frozenset[str]:
    """The task keys whose setup files stay external, which the driver cannot stage."""
    return frozenset(row["pool_task_key"] for row in parquet_rows(StoragePath(path), columns=("pool_task_key",)))


def unstageable_keys(pool: str, wanted: frozenset[str]) -> frozenset[str]:
    """Task keys whose setup files do not land where their Dockerfile copies from, so their build always fails."""
    keys = set()
    columns = ("POOL_TASK_KEY", "ENVIRONMENT", "ENVIRONMENT_FILES")
    for row in parquet_rows(StoragePath(pool), columns=columns):
        if row["POOL_TASK_KEY"] not in wanted:
            continue
        if not stages_its_context(row["ENVIRONMENT"], row["ENVIRONMENT_FILES"]):
            keys.add(row["POOL_TASK_KEY"])
    return frozenset(keys)


def dispatchable(
    shards_path: str,
    held: frozenset[str],
    *,
    sources: frozenset[str] | None = None,
    pool_path: str | None = None,
    pool_revision: str | None = None,
    valid_task_keys: frozenset[str] | None = None,
) -> list[dict]:
    """Every standard-runner agentic manifest row of a harness this lane can run, minus held tasks."""
    rows = []
    for row in parquet_rows(StoragePath(shards_path)):
        if row["source"] in AGGREGATE_ONLY_SOURCES:
            continue
        if not row["agentic"] or row["harness"] not in HARNESSES or row["runner"] != RUNNER:
            continue
        if sources is not None and row["source"] not in sources:
            continue
        kept = [
            (task_id, task_key)
            for task_id, task_key in zip(row["task_ids"], row["task_keys"], strict=True)
            if task_key not in held and (valid_task_keys is None or task_key in valid_task_keys)
        ]
        if not kept:
            continue
        record = {
            **{field: row[field] for field in SHARD_FIELDS},
            "tools_enabled": source_tools_enabled(row["source"], agentic=row["agentic"]),
            "task_ids": [task_id for task_id, _ in kept],
            "task_keys": [task_key for _, task_key in kept],
            "pass": int(row["pass"]),
            "queue_position": int(row["queue_position"]),
        }
        if pool_path is not None:
            record["pool"] = pool_path
        if pool_revision is not None:
            record["pool_revision"] = pool_revision
        rows.append(record)
    rows.sort(key=lambda row: (row["pass"], row["queue_position"]))
    return rows


def place(rows: list[dict]) -> list[dict]:
    """Deal each teacher's shards, in queue order, onto its slots and record where each one runs."""
    identities = teachers()
    known = placements()
    if set(known) != set(identities):
        raise KeyError(
            f"The placement and the teacher identities name different teachers: {sorted(set(known) ^ set(identities))}"
        )
    counters: Counter = Counter()
    placed = []
    for row in rows:
        teacher = identities[row["teacher"]]
        if row["teacher_revision"] != teacher.revision:
            raise ValueError(
                f"Shard {row['shard_id']} carries revision {row['teacher_revision']}, not {teacher.revision}"
            )
        slot: Slot = known[row["teacher"]].slot_for(counters[row["teacher"]])
        counters[row["teacher"]] += 1
        placed.append({**row, "region": slot.region, "sandbox_org": slot.org, "runner_stream": slot.stream})
    return placed


def summarize(placed: list[dict]) -> dict:
    """Shards, tasks and streams per teacher, for the manifest build's log line."""
    summary: dict[str, dict] = {}
    for row in placed:
        entry = summary.setdefault(row["teacher"], {"shards": 0, "tasks": 0, "by_stream": defaultdict(lambda: [0, 0])})
        entry["shards"] += 1
        entry["tasks"] += len(row["task_keys"])
        stream = entry["by_stream"][f"{row['region']}#{row['runner_stream']}"]
        stream[0] += 1
        stream[1] += len(row["task_keys"])
    return {
        teacher: {
            "shards": entry["shards"],
            "tasks": entry["tasks"],
            "by_stream": {
                key: {"shards": value[0], "tasks": value[1]} for key, value in sorted(entry["by_stream"].items())
            },
        }
        for teacher, entry in sorted(summary.items())
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shards", default=SHARDS, help="Pool shard manifest parquet.")
    parser.add_argument("--held", default=HELD, help="Task keys the pool held back.")
    parser.add_argument("--pool", default=POOL, help="The filtered pool the manifest's shards read.")
    parser.add_argument("--sources", default="", help="Optional comma-separated source allowlist.")
    parser.add_argument("--out", required=True, help="Where to publish the dispatchable manifest.")
    arguments = parser.parse_args()
    configure_coreweave_s3()
    sources = frozenset(s.strip() for s in arguments.sources.split(",") if s.strip()) or None
    base_held = held_keys(arguments.held)
    rows = dispatchable(arguments.shards, base_held, sources=sources)
    wanted = frozenset(key for row in rows for key in row["task_keys"])
    valid_keys: set[str] = set()
    unstageable: set[str] = set()
    pool_cols = ("POOL_TASK_KEY", "ENVIRONMENT", "ENVIRONMENT_FILES", "task_spec")
    for pool_row in parquet_rows(StoragePath(arguments.pool), columns=pool_cols):
        key = pool_row["POOL_TASK_KEY"]
        if key not in wanted:
            continue
        has_spec = bool(pool_row.get("task_spec"))
        if has_spec:
            valid_keys.add(key)
        elif not stages_its_context(pool_row["ENVIRONMENT"], pool_row["ENVIRONMENT_FILES"]):
            unstageable.add(key)
        else:
            valid_keys.add(key)
    held = base_held | unstageable
    placed = place(
        dispatchable(
            arguments.shards,
            held,
            sources=sources,
            pool_path=arguments.pool,
            pool_revision="seed_tasks.filtered.mode.graded.all",
            valid_task_keys=frozenset(valid_keys),
        )
    )
    destination = StoragePath(arguments.out)
    destination.parent.mkdirs()
    with destination.open("wb") as handle:
        pq.write_table(pa.Table.from_pylist(placed), handle)
    print(
        json.dumps({"rows": len(placed), "held_keys": len(held), "summary": summarize(placed)}, indent=1, sort_keys=True)
    )


if __name__ == "__main__":
    main()
