# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Take a small untouched head out of another lane's live queue and give it to new streams.

The coordinator's rebalance rule needs untouched work for a teacher whose replicas run under eight,
after this lane's own queues are spent. A shard qualifies when it is in the approved manifest, absent
from every manifest this lane already published, not written, and not one of the held sources. The
release prints every shard id so the owning lane can reconcile its queue.

    uv run iris --cluster=marin job run --target-cluster cw-rno2a --job-name priority-shift \
      --cpu 2 --memory 8GB --priority interactive --no-wait --enable-extra-resources \
      -- uv run --no-sync python experiments/seed_rollouts/agentic/priority_shift.py \
         mistral-5-flash-preview mistral-shift-v1 40 --streams 2 --first-stream 12 \
         --endpoint /serve/teacher-mistral
"""

import hashlib
import json
import sys

import pyarrow as pa
import pyarrow.parquet as pq
from marin.rollouts.shard_sizing import (
    TARGET_TASKS_PER_SHARD,
    check_shard_sizes,
    check_split_coverage,
    split_shard_rows,
)
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath

BASE = "s3://marin-rno2a/marin/users/benfeuer/seedtasks/rollouts-20261222"
ROOT = f"{BASE}-agentic-v2"
APPROVED = f"{ROOT}/manifest.v75.parquet"
# FACET is held at the pre-repair pin only: the Atlas-repaired v95 release carries new shard ids and is allowed.
FACET_SOURCE = "FACET-Terminal:FACET-Terminal/FACET-Terminal-Tasks-6k"
FACET_READMITTED_PREFIX = "v95-facet-atlas-v2-"

# The TikZ repair keeps the source name, the task ids and the shard ids, so a repaired row cannot be told
# from a broken one by anything except the pool it was built from. A row is held until it carries a pool
# revision this lane has accepted; adding the repaired digest here is the only way a TikZ row passes.
TIKZ_SOURCE = "Praha-Labs/tikz-qwen4-datikz-422k"
TIKZ_REPAIRED_POOL_REVISIONS: frozenset[str] = frozenset()


def held(row) -> bool:
    """True when a plan row must not enter a manifest this lane publishes."""
    source = row["source"]
    if source == FACET_SOURCE:
        return not str(row["shard_id"]).startswith(FACET_READMITTED_PREFIX)
    if source == TIKZ_SOURCE:
        return str(row.get("pool_revision") or "") not in TIKZ_REPAIRED_POOL_REVISIONS
    return source in HELD_SOURCES


IMAGE_SOURCES = frozenset(
    {
        "vinod-anbalagan/chart-reasoning-verified",
        "FineEnvs/geoguesser-tasks",
        "dattasid/draftforge-cad-engineering-drawings",
        "extreme1228/ScaleCUA",
        "xlangai/CUA-Gym",
    }
)
HELD_SOURCES = frozenset(
    {
        "FACET-Terminal:FACET-Terminal/FACET-Terminal-Tasks-6k",
        "nvidia/Nemotron-Math-Proofs-v3-RL",
        "nvidia/Nemotron-RL-Agentic-Conversational-Tool-Use-Seed-v1",
    }
)
# Every manifest this lane published before a shift is already claimed by one of its roots.
OWN = (
    "redeal-driver-v4",
    "tail-v1",
    "tail-v2",
    "tail-v2b",
    "tail-v3",
    "glm-streams-v1",
    "muse-streams-v1",
    "hy4-priority-v1",
)


def shard_ids(release: str) -> set[str]:
    path = StoragePath(f"{ROOT}/manifest.{release}.parquet")
    if not path.exists():
        return set()
    with path.open("rb") as handle:
        return set(pq.read_table(handle, columns=["shard_id"]).column("shard_id").to_pylist())


def main(teacher: str, version: str, count: str, *arguments: str) -> None:
    configure_coreweave_s3()
    streams, first, region, wanted = 1, 12, "cw-rno2a", set()
    index = 0
    while index < len(arguments):
        argument = arguments[index]
        if argument == "--streams":
            streams = int(arguments[index + 1])
            index += 2
            continue
        if argument == "--first-stream":
            first = int(arguments[index + 1])
            index += 2
            continue
        if argument == "--source":
            wanted.add(arguments[index + 1])
            index += 2
            continue
        if argument == "--region":
            region = arguments[index + 1]
            index += 2
            continue
        index += 1
    with StoragePath(APPROVED).open("rb") as handle:
        table = pq.read_table(handle)
    written = {entry.name.removesuffix(".parquet") for entry in StoragePath(f"{ROOT}/rollouts").ls()}
    written |= {entry.name.removesuffix(".json") for entry in StoragePath(f"{ROOT}/ledger").ls()}
    claimed = set()
    for release in OWN:
        claimed |= shard_ids(release)
    rows = [
        row
        for row in table.to_pylist()
        if row["teacher"] == teacher
        and row["source"] not in IMAGE_SOURCES
        and not held(row)
        and (not wanted or row["source"] in wanted)
        and row["shard_id"] not in written
        and row["shard_id"] not in claimed
    ]
    rows.sort(key=lambda row: (row["pass"], row["queue_position"], row["shard_id"]))
    head = rows[: int(count)]
    if not head:
        raise RuntimeError("No untouched shard outside this lane's own queues qualifies")
    dealt = []
    summary = {}
    split_summary = {}
    for chunk in range(streams):
        piece = head[chunk::streams]
        children, by_parent, piece_split = split_shard_rows(piece, target=TARGET_TASKS_PER_SHARD)
        check_split_coverage(piece, by_parent)
        stream = first + chunk
        for row in children:
            dealt.append({**row, "region": region, "runner_stream": stream, "sandbox_org": "rl"})
        summary[f"s{stream}"] = {
            "shards": len(children),
            "tasks": sum(len(row["task_keys"]) for row in children),
            "shard_ids": sorted(row["shard_id"] for row in children),
        }
        split_summary[f"s{stream}"] = piece_split
    check_shard_sizes(dealt)
    path = f"{ROOT}/manifest.{version}.parquet"
    with StoragePath(path).open("wb") as destination:
        pq.write_table(pa.Table.from_pylist(dealt, schema=table.schema), destination)
    digest = hashlib.sha256("\n".join(sorted(row["shard_id"] for row in dealt)).encode()).hexdigest()
    print(
        json.dumps(
            {
                "version": version,
                "manifest": path,
                "teacher": teacher,
                "region": region,
                "shard_ids_sha256": digest,
                "streams": summary,
                "split": split_summary,
                "sources": sorted({row["source"] for row in dealt}),
            },
            sort_keys=True,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
