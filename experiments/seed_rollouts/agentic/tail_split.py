# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Give a teacher's untouched queue tail to several new streams, one chunk per stream and region.

A runner works its slice in order and holds one shard at a time, so the tail is not started. Copying
that tail across more streams desynchronises shard completion: while one stream writes a shard, the
others keep the replicas fed. Shards already published to another split are dropped so the same tail
is never handed out twice.

    uv run iris --cluster=marin job run --target-cluster cw-rno2a --job-name glm-streams \
      --cpu 2 --memory 8GB --priority interactive --no-wait --enable-extra-resources \
      -- uv run --no-sync python experiments/seed_rollouts/agentic/tail_split.py \
         redeal-driver-v4 glm-streams-v1 glm=90 --streams 2 --exclude-manifest manifest.tail-v1.parquet
"""

import hashlib
import json
import sys
from collections import defaultdict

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
FIRST_STREAM = 6
# Sources a new stream must not take while they are held: Math Proofs is at 77.7% length stops (coordinator
# 07:05), and the conversational tool-use schemas carry format: datetime/date, which the endpoint's
# guided-decoding compiler rejects with HTTP 400 so every shard fails before writing a row.
HELD_SOURCES = frozenset(
    {
        "FACET-Terminal:FACET-Terminal/FACET-Terminal-Tasks-6k",
        "nvidia/Nemotron-Math-Proofs-v3-RL",
        "nvidia/Nemotron-RL-Agentic-Conversational-Tool-Use-Seed-v1",
    }
)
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


ALIASES = {
    "deepseek": "deepseek-v4.1-flash-1214",
    "mistral": "mistral-5-flash-preview",
    "glm": "glm-5.3-awq-int4",
    "hy4": "hy4-nvfp4-h100",
    "inkling": "inkling-2-small-h100",
    "muse": "muse-spark-open-816b-a42b-nvfp4-h100",
    "ergo": "amazon-ergo-1.0",
}


def existing(release: str) -> set[str]:
    with StoragePath(f"{ROOT}/manifest.{release}.parquet").open("rb") as handle:
        return set(pq.read_table(handle, columns=["shard_id"]).column("shard_id").to_pylist())


def main(source: str, version: str, *arguments: str) -> None:
    configure_coreweave_s3()
    plans, streams, excludes, sources_out, first = [], 1, [], set(), FIRST_STREAM
    index = 0
    while index < len(arguments):
        argument = arguments[index]
        if argument == "--streams":
            streams = int(arguments[index + 1])
            index += 2
            continue
        if argument == "--exclude-source":
            sources_out.add(arguments[index + 1])
            index += 2
            continue
        if argument == "--first-stream":
            first = int(arguments[index + 1])
            index += 2
            continue
        if argument == "--exclude-manifest":
            excludes.append(arguments[index + 1])
            index += 2
            continue
        alias, _, count = argument.partition("=")
        plans.append((ALIASES[alias], int(count)))
        index += 1
    with StoragePath(f"{ROOT}/manifest.{source}.parquet").open("rb") as handle:
        table = pq.read_table(handle)
    written = {entry.name.removesuffix(".parquet") for entry in StoragePath(f"{ROOT}/rollouts").ls()}
    written |= {entry.name.removesuffix(".json") for entry in StoragePath(f"{ROOT}/ledger").ls()}
    already = set()
    for release in excludes:
        already |= existing(release)
    chosen = []
    for teacher, count in plans:
        rows = [
            row
            for row in table.to_pylist()
            if row["teacher"] == teacher
            and not held(row)
            and row["source"] not in sources_out
            and row["shard_id"] not in written
            and row["shard_id"] not in already
        ]
        rows.sort(key=lambda row: (row["pass"], row["queue_position"], row["shard_id"]))
        tail = rows[-count:]
        by_region = defaultdict(list)
        for row in tail:
            by_region[row["region"]].append(row)
        for region, region_rows in sorted(by_region.items()):
            for chunk in range(streams):
                piece = region_rows[chunk::streams]
                for row in piece:
                    chosen.append({**row, "region": region, "runner_stream": first + chunk})
    if not chosen:
        raise RuntimeError("No tail shard qualifies")
    parents = chosen
    chosen, by_parent, split_summary = split_shard_rows(parents, target=TARGET_TASKS_PER_SHARD)
    check_split_coverage(parents, by_parent)
    check_shard_sizes(chosen)
    summary = {}
    grouped = defaultdict(list)
    for row in chosen:
        grouped[(row["teacher"], row["region"], row["runner_stream"])].append(row)
    for (teacher, region, stream), piece in sorted(grouped.items()):
        summary[f"{teacher}/{region}/s{stream}"] = {
            "shards": len(piece),
            "tasks": sum(len(row["task_keys"]) for row in piece),
            "shard_ids_sha256": hashlib.sha256("\n".join(sorted(row["shard_id"] for row in piece)).encode()).hexdigest(),
        }
    target = f"{ROOT}/manifest.{version}.parquet"
    with StoragePath(target).open("wb") as destination:
        pq.write_table(pa.Table.from_pylist(chosen, schema=table.schema), destination)
    print(
        json.dumps(
            {"version": version, "manifest": target, "streams": streams, "queues": summary, "split": split_summary},
            sort_keys=True,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
