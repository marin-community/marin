# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Re-deal each teacher's free approved shards onto new runner streams.

Free means: present in the approved agentic manifest, assigned by no running root's manifest, not
written in the shared rollout or ledger prefixes, and not one of the approved exclusions. The new
rows keep their approved shard, pool and task identity and only change ``runner_stream``, so stream 0
and stream 1 owners are untouched and the new roots cannot collide with them. Selected rows longer
than the target are refined by the shared shard-size policy before they are dealt.

Each slot in the slots file is ``(manifest, teacher, stream, root)``; only the first three fields are
read, so the live slot map this lane publishes can be passed unchanged.

    uv run iris --cluster=marin job run --target-cluster cw-rno2a --job-name redeal-driver \
      --cpu 2 --memory 8GB --priority interactive --no-wait --enable-extra-resources \
      -- uv run --no-sync python experiments/seed_rollouts/agentic/redeal_streams.py \
         experiments/seed_rollouts/agentic/active-slots.json v1
"""

import hashlib
import json
import sys
from collections import Counter, defaultdict
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor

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

from experiments.seed_rollouts.agentic.teachers import is_retired_teacher

BASE = "s3://marin-rno2a/marin/users/benfeuer/seedtasks/rollouts-20261222"
ROOT = f"{BASE}-agentic-v2"
EXCLUSIONS = (
    (f"{BASE}/held_sources/lean-exclusions.parquet", 484),
    (f"{BASE}/held_sources/systemverilog-exclusions.parquet", 1337),
)
IMAGE_SOURCES = frozenset(
    {
        "vinod-anbalagan/chart-reasoning-verified",
        "FineEnvs/geoguesser-tasks",
        "dattasid/draftforge-cad-engineering-drawings",
        "extreme1228/ScaleCUA",
        "xlangai/CUA-Gym",
    }
)
# Sources whose proof roots live in another lane's hands right now.
LOCAL_PROOF_SOURCES = frozenset({"ProgramGym/programgym-1648", "Goedel v3"})
# Ambiguous owners: manifests published by gap repairs, whose root names do not decode to a path.
AMBIGUOUS_PREFIXES = ("manifest.gaps-", "manifest.front-", "manifest.local-gaps-")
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


FIRST_NEW_STREAM = 2
# Verified replicas per teacher, from the fleet lane's receipts and the per-replica load probe:
# every rno2a and 02a teacher named here has three verified registrations under its production name.
REPLICAS = {
    "deepseek-v4.1-flash-1214": 3,
    "mistral-5-flash-preview": 3,
    "amazon-ergo-1.0": 3,
    "inkling-2-small-h100": 3,
    "muse-spark-open-816b-a42b-nvfp4-h100": 3,
    "glm-5.3-awq-int4": 3,
    "kimi-k3.1-pro-reap50-h100": 5,
}


def assigned(slot: Sequence[str]) -> frozenset[str]:
    """The shards one live slot's manifest assigns to its teacher and stream."""
    if len(slot) < 3:
        raise ValueError(f"A live slot needs a manifest, a teacher and a stream, got {slot!r}")
    manifest, teacher, stream = slot[0], slot[1], slot[2]
    filters = [("teacher", "=", teacher), ("runner_stream", "=", int(stream))]
    with StoragePath(manifest).open("rb") as source:
        return frozenset(pq.read_table(source, filters=filters, columns=["shard_id"]).column("shard_id").to_pylist())


def approved_manifest() -> str:
    versions = []
    for entry in StoragePath(ROOT).ls():
        name = entry.name
        if name.startswith("manifest.v") and name.endswith(".parquet"):
            tail = name.removeprefix("manifest.v").removesuffix(".parquet")
            if tail.isdigit():
                versions.append((int(tail), name))
    if not versions:
        raise FileNotFoundError("No approved agentic manifest")
    return f"{ROOT}/{max(versions)[1]}"


def excluded_keys() -> frozenset[str]:
    keys = set()
    for path, expected in EXCLUSIONS:
        with StoragePath(path).open("rb") as source:
            found = set(pq.read_table(source, columns=["POOL_TASK_KEY"]).column("POOL_TASK_KEY").to_pylist())
        if len(found) != expected or keys & found:
            raise ValueError(f"Invalid exclusion receipt {path}")
        keys |= found
    return frozenset(keys)


def ambiguous(teachers: list[str]) -> dict[str, set[str]]:
    owned: dict[str, set[str]] = defaultdict(set)
    for entry in StoragePath(ROOT).ls():
        if not entry.name.startswith(AMBIGUOUS_PREFIXES) or not entry.name.endswith(".parquet"):
            continue
        with entry.open("rb") as source:
            rows = pq.read_table(source, columns=["shard_id", "teacher"]).to_pylist()
        for row in rows:
            if row["teacher"] in teachers:
                owned[row["teacher"]].add(row["shard_id"])
    return owned


def stream_for(shard_id: str, replicas: int) -> int:
    """A stable stream in ``FIRST_NEW_STREAM..replicas`` so a rerun deals the same shard the same way."""
    width = max(replicas - FIRST_NEW_STREAM + 1, 1)
    return FIRST_NEW_STREAM + int(hashlib.sha256(shard_id.encode()).hexdigest()[:8], 16) % width


def main(slots: str, version: str, *moves: str) -> None:
    configure_coreweave_s3()
    moved = {}
    for move in moves:
        teacher, _, region = move.rpartition("=")
        if not teacher or region not in ("cw-rno2a", "cw-us-east-02a"):
            raise ValueError(f"Invalid move {move!r}")
        moved[teacher] = region
    manifest = approved_manifest()
    live_slots = [tuple(entry) for entry in json.loads(StoragePath(slots).read_text())]
    forbidden = excluded_keys()
    with ThreadPoolExecutor(max_workers=16) as workers:
        owned: dict[str, set[str]] = defaultdict(set)
        for slot, shards in zip(live_slots, workers.map(assigned, live_slots), strict=True):
            teacher = slot[1]
            owned[teacher].update(shards)
    teachers = sorted({entry[1] for entry in live_slots if not is_retired_teacher(entry[1])})
    for teacher, shards in ambiguous(teachers).items():
        owned[teacher].update(shards)
    with StoragePath(manifest).open("rb") as source:
        table = pq.read_table(source)
    written = {entry.name.removesuffix(".parquet") for entry in StoragePath(f"{ROOT}/rollouts").ls()}
    written |= {entry.name.removesuffix(".json") for entry in StoragePath(f"{ROOT}/ledger").ls()}
    dealt = []
    summary: dict[str, dict] = {}
    for row in table.to_pylist():
        teacher = row["teacher"]
        if teacher not in REPLICAS:
            continue
        if row["source"] in IMAGE_SOURCES or row["source"] in LOCAL_PROOF_SOURCES or held(row):
            continue
        if row["shard_id"] in owned[teacher] or row["shard_id"] in written:
            continue
        if forbidden.intersection(row["task_keys"]):
            raise ValueError(f"An approved exclusion is still queued in {row['shard_id']}")
        stream = stream_for(row["shard_id"], REPLICAS[teacher])
        if stream <= 1:
            raise ValueError("A new stream must be >= 2 so existing owners are untouched")
        children, by_parent, _ = split_shard_rows([row], target=TARGET_TASKS_PER_SHARD)
        check_split_coverage([row], by_parent)
        per_teacher = summary.setdefault(
            teacher,
            {"replicas": REPLICAS[teacher], "streams": {}, "shards": 0, "tasks": 0, "sources": Counter()},
        )
        for child in children:
            if teacher in moved:
                child = {**child, "region": moved[teacher], "sandbox_org": "rl"}
            dealt.append({**child, "runner_stream": stream})
            per_teacher["shards"] += 1
            per_teacher["tasks"] += len(child["task_keys"])
            per_teacher["streams"][stream] = per_teacher["streams"].get(stream, 0) + 1
            per_teacher["sources"][child["source"]] += 1
    if not dealt:
        raise RuntimeError("No free shard qualifies for a new stream")
    check_shard_sizes(dealt)
    target = f"{ROOT}/manifest.redeal-driver-{version}.parquet"
    with StoragePath(target).open("wb") as destination:
        pq.write_table(pa.Table.from_pylist(dealt, schema=table.schema), destination)
    index = [
        {
            "teacher": row["teacher"],
            "region": row["region"],
            "runner_stream": row["runner_stream"],
            "shard_id": row["shard_id"],
        }
        for row in dealt
    ]
    index_path = f"{ROOT}/redeal-driver-{version}-shards.parquet"
    with StoragePath(index_path).open("wb") as destination:
        pq.write_table(
            pa.Table.from_pylist(
                index,
                schema=pa.schema(
                    [
                        ("teacher", pa.string()),
                        ("region", pa.string()),
                        ("runner_stream", pa.int64()),
                        ("shard_id", pa.string()),
                    ]
                ),
            ),
            destination,
        )
    for teacher, entry in summary.items():
        entry["sources"] = dict(entry["sources"])
        entry["streams"] = {str(key): value for key, value in sorted(entry["streams"].items())}
        entry["shard_ids_sha256"] = hashlib.sha256(
            "\n".join(sorted(row["shard_id"] for row in dealt if row["teacher"] == teacher)).encode()
        ).hexdigest()
    print(
        json.dumps(
            {
                "version": version,
                "approved_manifest": manifest,
                "manifest": target,
                "index": index_path,
                "teachers": summary,
            },
            sort_keys=True,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
