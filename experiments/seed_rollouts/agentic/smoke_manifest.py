# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Publish the harness smoke's manifest: one real shard per teacher family, cut to a few tasks.

The smoke proves a harness end to end on real pool rows: the shard's own source, teacher, region, sandbox
account and task environments, cut to a handful of tasks so the run is minutes rather than days. Each row is
dealt onto its teacher's first placement slot, so its region, sandbox account, endpoint and runner stream are
the ones the real dispatch would use.

    uv run --no-sync python experiments/seed_rollouts/agentic/smoke_manifest.py \
      --out s3://marin-rno2a/.../rollouts-20261222-agentic-smoke/manifest.parquet --tasks 3
"""

import argparse
import json

import pyarrow as pa
import pyarrow.parquet as pq
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.evaluation.corpus import parquet_rows

from experiments.seed_rollouts.agentic.manifest import HELD, POOL, SHARD_FIELDS, SHARDS, held_keys
from experiments.seed_rollouts.agentic.placement import placements
from experiments.seed_rollouts.agentic.setup_paths import stages_its_context
from experiments.seed_rollouts.agentic.teachers import teachers

RUNNER = "shard"
SMOKE_PAIRS: tuple[tuple[str, str], ...] = (
    # A small-context teacher on the opencode harness, and a large-context teacher on it.
    ("opencode", "hy4-nvfp4-h100"),
    ("opencode", "deepseek-v4.1-flash-1214"),
    # A teacher whose tokenizer mode rejects chat-template arguments, on the Pi harness.
    ("pi", "mistral-5-flash-preview"),
)


def stagers(pool: str, wanted: frozenset[str]) -> dict[str, bool]:
    """Whether each wanted task's setup files land where its Dockerfile copies from."""
    verdicts: dict[str, bool] = {}
    columns = ("POOL_TASK_KEY", "ENVIRONMENT", "ENVIRONMENT_FILES")
    for row in parquet_rows(StoragePath(pool), columns=columns):
        key = row["POOL_TASK_KEY"]
        if key in wanted and key not in verdicts:
            verdicts[key] = stages_its_context(row["ENVIRONMENT"], row["ENVIRONMENT_FILES"])
    return verdicts


def candidates(
    shard_row: dict, excluded: frozenset[str], count: int, stageable: dict[str, bool], offset: int
) -> list[tuple]:
    """``count`` tasks of a shard, from ``offset`` on, that are neither held nor unstageable, with their ids."""
    kept = []
    skipped = 0
    for task_id, task_key in zip(shard_row["task_ids"], shard_row["task_keys"], strict=True):
        if task_key in excluded or not stageable.get(task_key, False):
            continue
        if skipped < offset:
            skipped += 1
            continue
        kept.append((task_id, task_key))
        if len(kept) == count:
            break
    return kept


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, help="Where to publish the smoke manifest.")
    parser.add_argument("--tasks", type=int, default=3, help="Tasks per smoked shard.")
    parser.add_argument("--task-offset", type=int, default=0, help="Skip this many stageable tasks per shard.")
    parser.add_argument(
        "--region",
        default=None,
        help="Run every smoked shard in this region's slot of its teacher, when that region has one.",
    )
    arguments = parser.parse_args()
    configure_coreweave_s3()
    identities = teachers()
    held = held_keys(HELD)
    shards = list(parquet_rows(StoragePath(SHARDS)))
    chosen = []
    for harness, teacher in SMOKE_PAIRS:
        rows = [
            row
            for row in shards
            if row["agentic"] and row["harness"] == harness and row["teacher"] == teacher and row["runner"] == RUNNER
        ]
        if not rows:
            raise KeyError(f"No {harness} shard for {teacher}")
        rows.sort(key=lambda row: (int(row["pass"]), int(row["queue_position"])))
        for row in rows:
            wanted = frozenset(key for key in row["task_keys"] if key not in held)
            kept = candidates(row, held, arguments.tasks, stagers(POOL, wanted), arguments.task_offset)
            if len(kept) == arguments.tasks:
                chosen.append((row, kept))
                break
        else:
            raise KeyError(f"No {harness} shard for {teacher} had {arguments.tasks} stageable tasks")
    placed = []
    for shard_row, kept in chosen:
        placement = placements()[shard_row["teacher"]]
        slots = [slot for slot in placement.slots if arguments.region in (None, slot.region)]
        if not slots:
            raise KeyError(f"{shard_row['teacher']} has no slot in {arguments.region}")
        slot = slots[0]
        teacher = identities[shard_row["teacher"]]
        if shard_row["teacher_revision"] != teacher.revision:
            raise ValueError(f"Shard {shard_row['shard_id']} carries a different {teacher.label} revision")
        placed.append(
            {
                **{field: shard_row[field] for field in SHARD_FIELDS},
                "task_ids": [task_id for task_id, _ in kept],
                "task_keys": [task_key for _, task_key in kept],
                "pass": int(shard_row["pass"]),
                "queue_position": int(shard_row["queue_position"]),
                "region": slot.region,
                "sandbox_org": slot.org,
                "runner_stream": slot.stream,
                "endpoint": slot.endpoint,
            }
        )
    destination = StoragePath(arguments.out)
    destination.parent.mkdirs()
    with destination.open("wb") as handle:
        pq.write_table(pa.Table.from_pylist(placed), handle)
    print(
        json.dumps(
            [
                {
                    "shard_id": row["shard_id"],
                    "harness": row["harness"],
                    "teacher": row["teacher"],
                    "source": row["source"],
                    "endpoint": row["endpoint"],
                    "region": row["region"],
                    "org": row["sandbox_org"],
                    "stream": row["runner_stream"],
                    "tasks": row["task_keys"],
                }
                for row in placed
            ],
            indent=1,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
