# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Bind compact Hero selections to original lookup keys in one pass per shard."""

import argparse
import gzip
import hashlib
import io
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from iris.cluster.client.job_info import get_job_info

from experiments.datakit.scripts.hero_row_locations import original_rows, partitioned_projection
from experiments.datakit.scripts.hero_row_locations.nemotron_code.join_partition import BINDING_FIELDS
from experiments.datakit.scripts.hero_row_locations.nemotron_v21.uuid_index import (
    MIB,
    pinned_json,
    publish_marker,
    read_bytes,
    require,
    sha256,
    stable_json,
)
from experiments.datakit.scripts.hero_row_locations.source_provider_projection import PARTITIONS, load_carrier
from experiments.datakit.scripts.metadata_all_cluster_selection import LEDGER_SCHEMA, MAX_LEDGER_BYTES, SHARD_SCHEMA
from experiments.datakit.scripts.metadata_all_cluster_verification import INDEX_SCHEMA, SEAL_SCHEMA, SUMMARY_SCHEMA
from experiments.datakit.store.normalized_provider_uuids import read_normalized_provider_uuids

KEY_SCHEMA = pa.schema([*BINDING_FIELDS.items(), ("cluster_id", pa.uint8())])
SCHEMA = "hero-compact-selection-key-task-v1"
MAX_INDEX_BYTES = 64 * MIB
MAX_INDEX_EXPANDED_BYTES = 256 * MIB
MAX_BINDING_BYTES = 512 * MIB


def read_artifact(pin: dict, limit: int) -> bytes:
    """Check the referenced path, size, and SHA-256 before consuming its data."""
    require(0 < pin["size"] <= limit, "Compact selection artifact exceeds its read allowance")
    raw = read_bytes(pin["path"], pin["size"])
    require(len(raw) == pin["size"] and sha256(raw) == pin["sha256"], "Compact selection artifact changed")
    return raw


def load_source_index(seal_uri: str, seal_sha: str, source: str) -> tuple[dict, dict]:
    """Read the independently verified index for one source of the frozen store."""
    seal = pinned_json(seal_uri, seal_sha)
    require(seal["schema"] == SEAL_SCHEMA and seal["complete"] is True, "Expected an independently verified selection")
    summary = json.loads(read_artifact(seal["selection_summary"], MAX_INDEX_BYTES))
    require(
        summary["schema"] == SUMMARY_SCHEMA
        and summary["selected_occurrences"] == seal["selected_occurrences"]
        and summary["verified_shards"] == seal["verified_shards"],
        "Selection summary differs from verified seal",
    )
    entry = summary["sources"][source]
    raw = read_artifact(entry["index"], MAX_INDEX_BYTES)
    with gzip.GzipFile(fileobj=io.BytesIO(raw)) as stream:
        decoded = stream.read(MAX_INDEX_EXPANDED_BYTES + 1)
    require(len(decoded) <= MAX_INDEX_EXPANDED_BYTES, "Source index exceeds the decompression allowance")
    index = json.loads(decoded)
    shards = index["shards"]
    indices = [item["index"] for item in shards]
    quality: Counter[tuple[str, str]] = Counter()
    for item in shards:
        quality.update(
            {
                (cluster, bucket): count
                for cluster, counts in item["selected_quality_counts"].items()
                for bucket, count in counts.items()
            }
        )
    expected_quality = {
        (cluster, bucket): count
        for cluster, counts in entry["quality_counts_by_cluster"].items()
        for bucket, count in counts.items()
    }
    require(
        index["schema"] == INDEX_SCHEMA
        and index["source"] == source
        and index["inventory_sha256"] == summary["inventory_sha256"]
        and index["census_sha256"] == summary["census_sha256"]
        and indices == sorted(set(indices))
        and len({item["normalized_path"] for item in shards}) == len(shards) > 0
        and all(item["source"] == source for item in shards)
        and dict(quality) == expected_quality
        and sum(quality.values()) == entry["selected_occurrences"],
        "Compact source index differs from independently verified selection",
    )
    return entry["index"], index


def read_ledger(entry: dict) -> pa.Table:
    """Read one digest-pinned compact shard and reconcile its exact bucket counts."""
    marker = pinned_json(entry["marker"], entry["marker_sha256"])
    manifest = marker["manifest"]
    require(
        marker["schema"] == SHARD_SCHEMA
        and manifest["marin_source"] == entry["source"]
        and manifest["normalized"] == entry["normalized_path"]
        and manifest["cluster"] == entry["cluster_path"]
        and marker["output"] == entry["output"]
        and marker["selected_quality_counts"] == entry["selected_quality_counts"],
        "Selection shard marker differs from the verified source index",
    )
    raw = read_artifact(entry["output"], MAX_LEDGER_BYTES)
    table = pq.read_table(pa.BufferReader(raw), use_threads=False)
    require(table.schema.equals(LEDGER_SCHEMA), "Unexpected compact selection ledger schema")
    require(all(table[field].null_count == 0 for field in table.column_names), "Compact selection contains nulls")
    positions = table["normalized_row"]
    n = len(positions)
    require(
        (not n or positions[0].as_py() >= 0)
        and (n < 2 or pc.all(pc.greater(positions.slice(1), positions.slice(0, n - 1))).as_py()),
        "Compact selection does not preserve exact normalized row order",
    )
    observed: dict[str, dict[str, int]] = {}
    for row in table.group_by(["cluster_id", "quality_bucket"]).aggregate([("id", "count")]).to_pylist():
        observed.setdefault(str(row["cluster_id"]), {})[str(row["quality_bucket"])] = row["id_count"]
    require(observed == entry["selected_quality_counts"], "Compact shard data differs from its frozen bucket counts")
    return table


def bind_shard(carrier: dict, entry: dict, ledger_index: int, compact: pa.Table) -> tuple[pa.Table, dict | None]:
    """Resolve main and alternate UUIDs for all clusters with a single normalized read."""
    normalized = entry["normalized_path"]
    base = carrier["normalized_main_output_dir"].rstrip("/") + "/"
    require(
        entry["source"] == carrier["source"]
        and normalized.startswith(base)
        and normalized.rsplit("/", 1)[-1] == entry["cluster_path"].rsplit("/", 1)[-1],
        "Compact shard belongs to another normalization",
    )
    occurrence = compact.append_column("ledger_index", pa.repeat(pa.scalar(ledger_index, type=pa.int32()), len(compact)))
    occurrence = occurrence.set_column(
        occurrence.schema.get_field_index("quality_bucket"),
        "quality_bucket",
        occurrence["quality_bucket"].cast(pa.int32()),
    )
    if carrier["kind"] == "canonical-content":
        bindings = (
            occurrence.append_column("provider_uuid", compact["id"])
            .append_column("is_main", pa.repeat(pa.scalar(True), len(compact)))
            .select(KEY_SCHEMA.names)
            .cast(KEY_SCHEMA)
        )
        return bindings, None
    if not len(compact):
        return pa.Table.from_batches([], schema=KEY_SCHEMA), None
    ids = [value.hex() for value in compact["id"].to_pylist()]
    digest = hashlib.sha256()
    for canonical, row in zip(ids, compact["normalized_row"].to_pylist(), strict=True):
        digest.update(stable_json([canonical, row]))
    selected = pa.table(
        {
            "id": pa.array(ids, type=pa.string()),
            "normalized_row": compact["normalized_row"],
            "normalized_shard": pa.repeat(pa.scalar(normalized), len(compact)),
        }
    )
    duplicate = carrier["normalized_duplicate_output_dir"].rstrip("/") + "/" + normalized.removeprefix(base)
    identities, evidence = read_normalized_provider_uuids(
        selected,
        normalized,
        duplicate,
        carrier["normalized_field"],
        expected_order_sha256=digest.hexdigest(),
        max_read_bytes=original_rows.MAX_NORMALIZED_SHARD,
    )
    keys = identities.select(["id", "provider_uuid"]).append_column(
        "is_main", pc.equal(identities["normalized_branch"], "main")
    )
    keys = (
        keys.group_by(["id", "provider_uuid"])
        .aggregate([("is_main", "any")])
        .rename_columns(["id", "provider_uuid", "is_main"])
    )
    bindings = occurrence.join(keys, keys="id", join_type="left outer").select(KEY_SCHEMA.names).cast(KEY_SCHEMA)
    mains = bindings.filter(bindings["is_main"])
    require(
        len(mains) == len(mains.group_by(["normalized_row"]).aggregate([])) == len(compact)
        and all(bindings[field].null_count == 0 for field in KEY_SCHEMA.names),
        "Compact occurrences do not reproduce exactly one main lookup key",
    )
    return bindings, {
        key: evidence[key] for key in ("normalized_snapshot", "duplicate_snapshot", "ordered_bindings_sha256")
    }


def extract_task(
    carrier: dict, index: dict, index_pin: dict, run_binding: dict, root: str, rank: int, work: Path
) -> dict:
    """Write packed lookup-key partitions with independently addressable cluster rows."""
    task_count = run_binding["task_count"]
    require(0 <= rank < task_count <= len(index["shards"]), "Invalid compact selection rank")
    records = []

    def projections():
        for ledger_index in range(rank, len(index["shards"]), task_count):
            entry = index["shards"][ledger_index]
            compact = read_ledger(entry)
            bindings, evidence = bind_shard(carrier, entry, ledger_index, compact)
            records.append(
                {
                    "ledger": ledger_index,
                    "manifest_shard_index": entry["index"],
                    "marker_sha256": entry["marker_sha256"],
                    "ledger_sha256": entry["output"]["sha256"],
                    "selected_quality_counts": entry["selected_quality_counts"],
                    "selected_occurrences": len(compact),
                    "binding_rows": len(bindings),
                    "normalized_binding": evidence,
                }
            )
            yield bindings

    path = f"{root}/task={rank:05d}"
    parts = partitioned_projection.write_partitioned_tables(
        projections(),
        work,
        path,
        schema=KEY_SCHEMA,
        key_column="provider_uuid",
        partitions=PARTITIONS,
        max_part_bytes=MAX_BINDING_BYTES,
    )
    receipt = {
        "schema": SCHEMA,
        "run_binding": run_binding,
        "source_index": index_pin,
        "rank": rank,
        "ledgers": records,
        "parts": parts,
    }
    publish_marker(path + "/_complete.json", receipt)
    return receipt


def main() -> None:
    """Run the bounded compact selection key extraction stage."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection-seal", required=True)
    parser.add_argument("--selection-seal-sha256", required=True)
    parser.add_argument("--provider-plan", required=True)
    parser.add_argument("--provider-plan-sha256", required=True)
    parser.add_argument("--legacy-config", type=Path)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--task-count", type=int, required=True)
    parser.add_argument("--rank", type=int)
    args = parser.parse_args()
    require(args.output_root.startswith(original_rows.PRIVATE), "Compact lookup keys require a private output root")
    carrier = load_carrier(args.provider_plan, args.provider_plan_sha256, args.legacy_config)
    index_pin, index = load_source_index(args.selection_seal, args.selection_seal_sha256, carrier["source"])
    rank = args.rank
    if rank is None:
        job = get_job_info()
        require(job is not None and job.num_tasks == args.task_count, "Iris tasks differ from the compact assignment")
        assert job is not None
        rank = job.task_index
    run_binding = {
        "provider_plan_sha256": args.provider_plan_sha256,
        "selection_seal_sha256": args.selection_seal_sha256,
        "source_index_sha256": index_pin["sha256"],
        "worker_sha256": sha256(Path(__file__).read_bytes()),
        "task_count": args.task_count,
    }
    output = f"{args.output_root.rstrip('/')}/binding={sha256(stable_json(run_binding))}"
    pa.set_cpu_count(2)
    pa.set_io_thread_count(2)
    with TemporaryDirectory(prefix="hero-compact-keys-") as temp:
        receipt = extract_task(carrier, index, index_pin, run_binding, output, rank, Path(temp))
    print(json.dumps({"path": f"{output}/task={rank:05d}/_complete.json", "sha256": sha256(stable_json(receipt))}))


if __name__ == "__main__":
    main()
