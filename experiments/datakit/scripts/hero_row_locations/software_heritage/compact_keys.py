# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Bind the compact all-cluster selection to retained Software Heritage blob IDs."""

import argparse
import json
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow as pa
import pyarrow.parquet as pq
from iris.cluster.client.job_info import get_job_info
from rigging.filesystem.buckets import filesystem_for
from rigging.filesystem.storage_path import prefix_join

from experiments.datakit.scripts.hero_row_locations.compact_selection_keys import load_source_index, read_ledger
from experiments.datakit.scripts.hero_row_locations.nemotron_code.project import provider_snapshot
from experiments.datakit.scripts.hero_row_locations.nemotron_v21.uuid_index import (
    MIB,
    pinned_json,
    publish_marker,
    require,
    sha256,
    stable_json,
)
from experiments.datakit.scripts.hero_row_locations.partitioned_projection import write_partitioned_tables
from experiments.datakit.scripts.hero_row_locations.software_heritage.project_carriers import (
    PARTITIONS,
    validate_reference,
)
from experiments.datakit.scripts.hero_row_locations.software_heritage.replay import (
    MAX_PLAN,
    NORMALIZED_COLUMNS,
    SELECTION_FIELDS,
    read_projected,
)

SCHEMA = "hero-software-heritage-all-cluster-key-task-v1"
KEYS = pa.schema([*SELECTION_FIELDS, pa.field("cluster_id", pa.uint8())])
MAX_PART_BYTES = 256 * MIB


def extract_ids(parquet: pq.ParquetFile, selection: pa.Table) -> list[bytes]:
    """Recover original blob keys from the selected normalized row positions."""
    positions = selection["normalized_row"]
    require(
        0 <= positions[0].as_py() <= positions[-1].as_py() < parquet.metadata.num_rows, "Invalid normalized position"
    )
    actual = parquet.read(columns=NORMALIZED_COLUMNS, use_threads=False).take(positions)
    require(
        actual["id"].to_pylist() == [value.hex() for value in selection["id"].to_pylist()],
        "Compact selection ID differs from its normalized occurrence",
    )
    return [bytes.fromhex(value) for value in actual["source_id"].to_pylist()]


def bind_shard(normalized: str, index: int, selection: pa.Table) -> tuple[pa.Table, dict | None]:
    """Read the selected source IDs once and retain every cluster occurrence."""
    if not len(selection):
        return pa.Table.from_batches([], schema=KEYS), None
    snapshot = provider_snapshot(*filesystem_for(normalized))
    blobs = read_projected(normalized, NORMALIZED_COLUMNS, snapshot, partial(extract_ids, selection=selection))
    rows = len(selection)
    return (
        pa.Table.from_arrays(
            [
                selection["id"],
                pa.array(blobs, type=pa.binary(20)),
                pa.array([index] * rows, type=pa.int32()),
                selection["normalized_row"],
                selection["quality_bucket"].cast(pa.int32()),
                selection["cluster_id"],
            ],
            schema=KEYS,
        ),
        snapshot,
    )


def key_task(plan: dict, binding: dict, root: str, rank: int, work: Path) -> dict:
    """Build one checked partitioned input for the all-cluster carrier join."""
    source = plan["source"]
    seal = binding["selection_seal"]
    index_pin, index = load_source_index(seal["uri"], seal["sha256"], source)
    tasks = binding["task_count"]
    entries = index["shards"]
    require(0 <= rank < tasks <= len(entries), "Invalid carrier key rank")
    members = []

    def tables():
        for ledger_index in range(rank, len(entries), tasks):
            entry = entries[ledger_index]
            normalized = entry["normalized_path"]
            require(
                prefix_join(plan["normalized_main"], entry["cluster_path"].rsplit("/", 1)[-1]) == normalized,
                "Compact shard is outside the frozen normalized carrier source",
            )
            keys, snapshot = bind_shard(normalized, ledger_index, read_ledger(entry))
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

    prefix = prefix_join(root, f"task={rank:05d}")
    parts = write_partitioned_tables(
        tables(),
        work,
        prefix,
        schema=KEYS,
        key_column="sha1_git",
        partitions=PARTITIONS,
        max_part_bytes=MAX_PART_BYTES,
    )
    require(sum(item["rows"] for item in members) == sum(ref["rows"] for ref in parts.values()), "Lost carrier keys")
    report = {
        "schema": SCHEMA,
        "binding": binding,
        "source_index": index_pin,
        "task_index": rank,
        "ledgers": members,
        "parts": parts,
    }
    publish_marker(prefix_join(prefix, "_complete.json"), report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-plan", required=True)
    parser.add_argument("--reference-sha256", required=True)
    parser.add_argument("--selection-seal", required=True)
    parser.add_argument("--selection-sha256", required=True)
    parser.add_argument("--output-prefix", required=True)
    parser.add_argument("--task-count", required=True, type=int)
    parser.add_argument("--task-index", type=int)
    args = parser.parse_args()
    require(args.output_prefix.startswith("s3://marin-us-east-02a/marin/user/"), "Use a private regional output")
    plan = pinned_json(args.reference_plan, args.reference_sha256, MAX_PLAN)
    validate_reference(plan, 1)
    index = args.task_index
    if index is None:
        job = get_job_info()
        if job is None or job.num_tasks != args.task_count:
            parser.error("Task count must equal the enclosing Iris job or supply a task index")
        index = job.task_index
    binding = {
        "selection_seal": {"uri": args.selection_seal, "sha256": args.selection_sha256},
        "reference_plan_sha256": args.reference_sha256,
        "source": plan["source"],
        "task_count": args.task_count,
        "partitions": PARTITIONS,
    }
    pa.set_cpu_count(2)
    pa.set_io_thread_count(2)
    with TemporaryDirectory(prefix="hero-swh-all-cluster-keys-") as temporary:
        report = key_task(plan, binding, args.output_prefix, index, Path(temporary))
    print(json.dumps({"source": plan["source"], "task": index, "sha256": sha256(stable_json(report))}))


if __name__ == "__main__":
    main()
