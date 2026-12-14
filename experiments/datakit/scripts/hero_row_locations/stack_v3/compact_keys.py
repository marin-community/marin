# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Bind all-cluster Stack v3 selections to their frozen repository identities."""

import argparse
import json
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow as pa
import pyarrow.parquet as pq
from iris.cluster.client.job_info import get_job_info
from rigging.filesystem.buckets import filesystem_for

from experiments.datakit.scripts.hero_row_locations import original_rows
from experiments.datakit.scripts.hero_row_locations.compact_selection_keys import load_source_index, read_ledger
from experiments.datakit.scripts.hero_row_locations.nemotron_code.project import provider_snapshot
from experiments.datakit.scripts.hero_row_locations.nemotron_v21.uuid_index import (
    MIB,
    publish_marker,
    require,
    sha256,
    stable_json,
)
from experiments.datakit.scripts.hero_row_locations.partitioned_projection import write_partitioned_tables
from experiments.datakit.scripts.hero_row_locations.software_heritage.replay import read_projected
from experiments.datakit.scripts.hero_row_locations.stack_v3.frozen_selection import IDENTITY_COLUMNS
from experiments.datakit.scripts.hero_row_locations.stack_v3.reduce import SOURCE

PARTITIONS = 256
MAX_PART_BYTES = 256 * MIB
SCHEMA = "hero-stack-v3-all-cluster-key-task-v1"
KEYS = pa.schema(
    [
        pa.field("id", pa.binary(16), nullable=False),
        pa.field("repo_id", pa.int64(), nullable=False),
        pa.field("commit_id", pa.string()),
        pa.field("ledger_index", pa.int32(), nullable=False),
        pa.field("normalized_row", pa.int64(), nullable=False),
        pa.field("cluster_id", pa.uint8(), nullable=False),
        pa.field("quality_bucket", pa.int32(), nullable=False),
    ]
)


def extract_identities(parquet: pq.ParquetFile, selection: pa.Table) -> pa.Table:
    """Recover provider identities at the exact frozen normalized positions."""
    positions = selection["normalized_row"]
    require(
        0 <= positions[0].as_py() <= positions[-1].as_py() < parquet.metadata.num_rows,
        "Stack v3 normalized row lies outside its pinned shard",
    )
    identities = parquet.read(columns=IDENTITY_COLUMNS, use_threads=False).take(positions)
    require(
        identities["id"].to_pylist() == [value.hex() for value in selection["id"].to_pylist()],
        "Stack v3 canonical ID differs at a frozen normalized coordinate",
    )
    require(
        pa.types.is_int64(identities["source_id"].type) and identities["source_id"].null_count == 0,
        "Stack v3 normalized repository IDs must be complete integers",
    )
    require(
        all(value is None or value.strip() for value in identities["commit_id"].to_pylist()),
        "Empty Stack v3 commit IDs cannot stand in for an unknown frozen commit",
    )
    return identities


def bind_shard(normalized: str, ledger_index: int, selection: pa.Table) -> tuple[pa.Table, dict | None]:
    """Retain every selected occurrence with its exact repository and nullable commit."""
    if not len(selection):
        return pa.Table.from_batches([], schema=KEYS), None
    snapshot = provider_snapshot(*filesystem_for(normalized))
    identities = read_projected(normalized, IDENTITY_COLUMNS, snapshot, partial(extract_identities, selection=selection))
    return (
        pa.Table.from_arrays(
            [
                selection["id"],
                identities["source_id"],
                identities["commit_id"],
                pa.repeat(pa.scalar(ledger_index, type=pa.int32()), len(selection)),
                selection["normalized_row"],
                selection["cluster_id"],
                selection["quality_bucket"].cast(pa.int32()),
            ],
            schema=KEYS,
        ),
        snapshot,
    )


def key_task(index: dict, binding: dict, rank: int, root: str, work: Path) -> dict:
    """Bind each assigned compact ledger once and retain its source evidence."""
    shards = index["shards"]
    tasks = binding["task_count"]
    require(0 <= rank < tasks <= len(shards), "Stack v3 key task does not belong to its selection")
    normalized_root = binding["normalized_root"].rstrip("/") + "/"
    members = []

    def tables():
        for ledger_index in range(rank, len(shards), tasks):
            entry = shards[ledger_index]
            normalized = entry["normalized_path"]
            require(
                normalized == normalized_root + entry["cluster_path"].rsplit("/", 1)[-1],
                "Stack v3 ledger belongs to another normalized source",
            )
            selected = read_ledger(entry)
            keys, snapshot = bind_shard(normalized, ledger_index, selected)
            require(len(keys) == len(selected), "Stack v3 key extraction changed frozen multiplicity")
            members.append(
                {
                    "ledger_index": ledger_index,
                    "marker_sha256": entry["marker_sha256"],
                    "ledger_sha256": entry["output"]["sha256"],
                    "normalized_snapshot": snapshot,
                    "rows": len(keys),
                    "selected_quality_counts": entry["selected_quality_counts"],
                }
            )
            yield keys

    task_root = f"{root}/task={rank:05d}"
    partitions = write_partitioned_tables(
        tables(), work, task_root, schema=KEYS, key_column="id", partitions=PARTITIONS, max_part_bytes=MAX_PART_BYTES
    )
    rows = sum(member["rows"] for member in members)
    require(sum(ref["rows"] for ref in partitions.values()) == rows, "Stack v3 partitioning lost selected occurrences")
    receipt = {"schema": SCHEMA, "binding": binding, "rank": rank, "rows": rows, "ledgers": members, "parts": partitions}
    publish_marker(f"{task_root}/_complete.json", receipt)
    return receipt


def main() -> None:
    """Project sealed selection identities with one deterministic assignment per Iris rank."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection-seal", required=True)
    parser.add_argument("--selection-seal-sha256", required=True)
    parser.add_argument("--normalized-root", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--task-count", type=int, required=True)
    args = parser.parse_args()
    require(args.output_root.startswith(original_rows.PRIVATE), "Stack v3 keys need private east-region storage")
    pin, index = load_source_index(args.selection_seal, args.selection_seal_sha256, SOURCE)
    binding = {
        "selection_seal": {"uri": args.selection_seal, "sha256": args.selection_seal_sha256},
        "source_index": pin,
        "normalized_root": args.normalized_root,
        "task_count": args.task_count,
        "worker_sha256": sha256(Path(__file__).read_bytes()),
    }
    root = f"{args.output_root.rstrip('/')}/binding={sha256(stable_json(binding))}"
    job = get_job_info()
    require(job is not None and job.num_tasks == args.task_count, "Iris ranks differ from the pinned Stack v3 key task")
    assert job is not None
    with TemporaryDirectory(prefix="stack-v3-compact-keys-") as work:
        receipt = key_task(index, binding, job.task_index, root, Path(work))
    print(json.dumps({"output": root, "rank": job.task_index, "rows": receipt["rows"]}))


if __name__ == "__main__":
    main()
