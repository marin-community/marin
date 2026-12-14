# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Independently read back compact selection ledgers and reconcile the frozen store."""

import argparse
import dataclasses
import gzip
import json
import logging
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from io import TextIOWrapper
from itertools import batched
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from iris.cluster.client.job_info import get_job_info
from rigging.filesystem.buckets import filesystem_for
from rigging.filesystem.storage_path import StoragePath, prefix_join

from experiments.datakit.scripts.hero_row_locations.catalogue import read_pinned_bytes, read_pinned_json, verify_digest
from experiments.datakit.scripts.hero_row_locations.nemotron_v21.uuid_index import (
    MIB,
    publish_marker,
    read_bytes,
    require,
    sha256,
    stable_json,
    upload_content,
)
from experiments.datakit.scripts.metadata_all_cluster_selection import (
    LEDGER_SCHEMA,
    MAX_LEDGER_BYTES,
    SHARD_SCHEMA,
    TASK_SCHEMA,
    read_inputs,
)
from experiments.datakit.scripts.metadata_cluster_census import ClusterShard, inventory_shards
from experiments.datakit.scripts.metadata_cluster_selection import shard_manifest, source_bindings

PROOF_SCHEMA = "hero-all-cluster-selection-proof-v1"
INDEX_SCHEMA = "hero-all-cluster-selection-source-index-v1"
SUMMARY_SCHEMA = "hero-all-cluster-selection-summary-v1"
SEAL_SCHEMA = "hero-all-cluster-selection-seal-v1"
REPORT_CAP = 32 * MIB
INDEX_CAP = 128 * MIB
REPORTS_PER_READ = 8
LOGGER = logging.getLogger(__name__)


def task_config(
    inventory_sha256: str,
    census_sha256: str,
    exact_catalog_root: str,
    fuzzy_catalog_root: str,
    task_index: int,
    task_count: int,
) -> dict:
    """Bind a proof to one rank of the selector's immutable input scope."""
    require(0 <= task_index < task_count, "Invalid all-cluster task assignment")
    return {
        "inventory_sha256": inventory_sha256,
        "census_sha256": census_sha256,
        "exact_catalog_root": exact_catalog_root,
        "fuzzy_catalog_root": fuzzy_catalog_root,
        "task_index": task_index,
        "task_count": task_count,
    }


def task_report_path(prefix: str, config: dict) -> str:
    return prefix_join(prefix, f"task-{config['task_index']:05d}-of-{config['task_count']:05d}.json")


def publish_report(path: str, raw: bytes) -> None:
    """Write immutable verification metadata, allowing a byte-identical resume."""
    require(len(raw) <= REPORT_CAP, f"Selection report exceeds the read cap: {path}")
    fs, key = filesystem_for(path)
    if not fs.exists(key):
        fs.makedirs(key.rsplit("/", 1)[0], exist_ok=True)
        with fs.open(key, "wb") as stream:
            stream.write(raw)
    require(read_bytes(path, REPORT_CAP) == raw, f"Selection report readback differs: {path}")


def task_members(
    report: dict, config: dict, shards: list[ClusterShard], selection_prefix: str
) -> list[tuple[dict, ClusterShard]]:
    """Check that a finished task report covers exactly its expected shards."""
    require(
        report["schema"] == TASK_SCHEMA and report["config"] == config and report["complete"] is True,
        "Selection report is incomplete or bound to different frozen inputs",
    )
    rank, tasks = config["task_index"], config["task_count"]
    members = report["completed"]
    indexes = range(rank, len(shards), tasks)
    require(len(members) == len(indexes), "Selection task omitted or repeated a shard")
    pairs = []
    for item, index in zip(members, indexes, strict=True):
        shard = shards[index]
        marker = prefix_join(selection_prefix, f"task={rank:05d}/shard={index:08d}/_complete.json")
        require(
            type(item["index"]) is int
            and item["index"] == index
            and item["source"] == shard.source
            and item["cluster_path"] == shard.path
            and item["marker"] == marker,
            f"Selection task member differs from frozen shard {index}",
        )
        verify_digest(item["marker_sha256"])
        pairs.append((item, shard))
    return pairs


def ledger_shape(inventory: dict) -> tuple[int, int]:
    clusters = inventory["store_config"]["cluster_view"]
    edges = inventory["bucket_edges"]
    qualities = len(edges["default"]) + 1 if edges else 5
    require(
        type(clusters) is int and 0 < clusters <= 256 and 0 < qualities <= 256,
        "Frozen cluster and quality domains must fit uint8",
    )
    return clusters, qualities


def observed_counts(raw: bytes, expected_rows: int, clusters: int, qualities: int) -> dict:
    """Check the decoded coordinates and count every retained occurrence."""
    parquet = pq.ParquetFile(pa.BufferReader(raw))
    require(parquet.schema_arrow.equals(LEDGER_SCHEMA), "Unexpected compact ledger Parquet schema")
    previous = -1
    counts = np.zeros(clusters * qualities, dtype=np.int64)
    for batch in parquet.iter_batches(batch_size=65_536, use_threads=False):
        require(all(not array.null_count for array in batch.columns), "Null in compact selection ledger")
        if not len(batch):
            continue
        rows = batch.column("normalized_row").to_numpy()
        assigned = batch.column("cluster_id").to_numpy().astype(np.int64)
        quality = batch.column("quality_bucket").to_numpy()
        require(
            rows[0] > previous
            and rows[-1] < expected_rows
            and np.all(rows[1:] > rows[:-1])
            and np.all(assigned < clusters)
            and np.all(quality < qualities),
            "Compact ledger has a repeated or out-of-range coordinate, cluster or quality bucket",
        )
        previous = int(rows[-1])
        counts += np.bincount(assigned * qualities + quality, minlength=len(counts))
    require(int(counts.sum()) == parquet.metadata.num_rows, "Incomplete compact ledger readback")
    result: dict[str, dict[str, int]] = {}
    for tag in np.flatnonzero(counts):
        cluster, quality = divmod(int(tag), qualities)
        result.setdefault(str(cluster), {})[str(quality)] = int(counts[tag])
    return result


def check_quality_counts(selected: dict, assignments: dict[str, int], bucket_domain: set[str]) -> None:
    for cluster, buckets in selected.items():
        require(
            cluster in assignments
            and isinstance(buckets, dict)
            and bool(buckets)
            and buckets.keys() <= bucket_domain
            and all(type(count) is int and count > 0 for count in buckets.values())
            and sum(buckets.values()) <= assignments[cluster],
            f"Selected {cluster} quality counts exceed or differ from the pinned census domain",
        )


def check_output_pin(marker_path: str, pin: dict) -> None:
    digest = verify_digest(pin["sha256"])
    root = marker_path.rsplit("/", 1)[0]
    require(
        type(pin["size"]) is int
        and 0 < pin["size"] <= MAX_LEDGER_BYTES
        and pin["path"] == prefix_join(root, f"sha256={digest}/selection.parquet"),
        "Compact ledger is outside its shard's content-addressed output",
    )


def verify_shard(item: dict, manifest: dict, assignments: dict[str, int], clusters: int, qualities: int) -> dict:
    marker = read_pinned_json(item["marker"], item["marker_sha256"])
    pin = marker["output"]
    require(
        marker["schema"] == SHARD_SCHEMA
        and marker["manifest"] == manifest
        and marker["assignment_counts"] == assignments,
        f"Compact ledger marker differs from frozen shard {item['index']}",
    )
    check_output_pin(item["marker"], pin)
    raw = read_pinned_bytes(pin["path"], pin["sha256"], limit=pin["size"])
    require(len(raw) == pin["size"], f"Compact ledger size differs for shard {item['index']}")
    quality = observed_counts(raw, sum(assignments.values()), clusters, qualities)
    check_quality_counts(marker["selected_quality_counts"], assignments, {str(i) for i in range(qualities)})
    require(
        quality == marker["selected_quality_counts"],
        f"Compact ledger bucket counts differ for shard {item['index']}",
    )
    return {
        **item,
        "normalized_path": manifest["normalized"],
        "normalized_rows": sum(assignments.values()),
        "output": pin,
        "selected_quality_counts": quality,
    }


def verify_task(
    inventory: dict,
    census: dict,
    config: dict,
    selection_prefix: str,
    output_prefix: str,
    workers: int,
) -> dict:
    """Read every byte from a finished selection task and seal its detailed proof."""
    report_path = task_report_path(selection_prefix, config)
    raw_report = read_bytes(report_path, REPORT_CAP)
    pairs = task_members(json.loads(raw_report), config, inventory_shards(inventory, None), selection_prefix)
    bindings = source_bindings(inventory, config["exact_catalog_root"], config["fuzzy_catalog_root"])
    sources = {item["marin_source"]: item for item in inventory["sources"]}
    clusters, qualities = ledger_shape(inventory)

    def read_shard(pair: tuple[dict, ClusterShard]) -> dict:
        item, shard = pair
        manifest = shard_manifest(inventory, sources[shard.source], shard.path, bindings[shard.source])
        return verify_shard(item, dataclasses.asdict(manifest), census[shard.path], clusters, qualities)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        verified = list(pool.map(read_shard, pairs))
    proof = {
        "schema": PROOF_SCHEMA,
        "config": config,
        "selection_task": {"path": report_path, "sha256": sha256(raw_report), "size": len(raw_report)},
        "verified_shards": verified,
    }
    publish_report(task_report_path(output_prefix, config), stable_json(proof))
    return proof


def frozen_totals(inventory: dict, artifact: dict) -> tuple[dict, dict]:
    """Read independent expected region-wide counts from the pinned frozen store."""
    result = artifact["result"]
    require(
        artifact["output_path"] == inventory["store_uri"]
        and result["cluster_view"] == inventory["store_config"]["cluster_view"]
        and result["split"] == inventory["store_config"]["split"]
        and result["bucket_edges"] == inventory["bucket_edges"]
        and artifact["provenance"]["tree_hash"] == inventory["store_provenance"]["tree_hash"],
        "Store artifact does not describe the frozen selection inputs",
    )
    clusters, qualities = ledger_shape(inventory)
    quality: dict[str, dict[str, int]] = defaultdict(dict)
    for bucket in result["buckets"]:
        cluster, index, count = bucket["cluster_id"], bucket["quality_bucket"], bucket["total_elements"]
        require(
            type(cluster) is int
            and 0 <= cluster < clusters
            and type(index) is int
            and 0 <= index < qualities
            and type(count) is int
            and count >= 0
            and str(index) not in quality[str(cluster)],
            "Invalid or duplicated cluster bucket in the frozen store",
        )
        quality[str(cluster)][str(index)] = count
    require(set(quality) == {str(cluster) for cluster in range(clusters)}, "Frozen store omitted a cluster")
    sources = {}
    for source in result["sources"]:
        name, total = source["source_name"], source["records_out"]
        require(name not in sources and type(total) is int and total >= 0, "Invalid frozen store source total")
        sources[name] = total
    require(
        set(sources) == {item["marin_source"] for item in inventory["sources"]},
        "Frozen store sources differ from the selection inventory",
    )
    return {
        cluster: {key: count for key, count in buckets.items() if count} for cluster, buckets in quality.items()
    }, sources


def verify_task_proof(
    config: dict, shards: list[ClusterShard], selection_prefix: str, proof_prefix: str
) -> tuple[dict, bytes]:
    """Recheck the proof's exact selection-task and member boundaries."""
    raw_proof = read_bytes(task_report_path(proof_prefix, config), REPORT_CAP)
    proof = json.loads(raw_proof)
    require(
        proof["schema"] == PROOF_SCHEMA and proof["config"] == config and raw_proof == stable_json(proof),
        "Malformed or differently scoped independent selection proof",
    )
    pin = proof["selection_task"]
    require(pin["path"] == task_report_path(selection_prefix, config), "Proof references another selection task")
    report = read_pinned_json(pin["path"], pin["sha256"], size=pin["size"], limit=REPORT_CAP)
    pairs = task_members(report, config, shards, selection_prefix)
    require(len(proof["verified_shards"]) == len(pairs), "Selection proof omitted or repeated a task member")
    for verified, (item, _) in zip(proof["verified_shards"], pairs, strict=True):
        require(all(verified[key] == value for key, value in item.items()), "Shard marker pin changed after readback")
        check_output_pin(item["marker"], verified["output"])
    return proof, raw_proof


def write_source_index(source: str, records: list[dict], binding: dict, output_prefix: str, temporary: Path) -> dict:
    path = temporary / "index.json.gz"
    records.sort(key=lambda item: item["index"])
    with path.open("wb") as raw, gzip.GzipFile(fileobj=raw, filename="", mode="wb", mtime=0) as stream:
        with TextIOWrapper(stream, encoding="utf-8") as writer:
            json.dump(
                {"schema": INDEX_SCHEMA, "source": source, **binding, "shards": records},
                writer,
                sort_keys=True,
                separators=(",", ":"),
            )
    source_prefix = prefix_join(output_prefix, f"sources/source={sha256(source.encode())}")
    return upload_content(path, source_prefix, path.name, INDEX_CAP)


def aggregate(
    inventory: dict,
    census: dict,
    config: dict,
    selection_prefix: str,
    proof_prefix: str,
    output_prefix: str,
    store_path: str,
    store_sha256: str,
) -> dict:
    """Publish complete ordered source indices after all proofs reconcile."""
    store = read_pinned_json(store_path, store_sha256, limit=REPORT_CAP)
    expected_quality, expected_sources = frozen_totals(inventory, store)
    shards = inventory_shards(inventory, None)
    _, qualities = ledger_shape(inventory)
    bucket_domain = {str(i) for i in range(qualities)}
    bindings = source_bindings(inventory, config["exact_catalog_root"], config["fuzzy_catalog_root"])
    groups: dict[str, list[dict]] = defaultdict(list)
    by_source: dict[str, dict[str, Counter]] = defaultdict(lambda: defaultdict(Counter))
    observed: dict[str, Counter] = {cluster: Counter() for cluster in expected_quality}
    task_pins = []
    common_config = {key: value for key, value in config.items() if key not in ("task_index", "task_count")}
    configs = ({**config, "task_index": rank} for rank in range(config["task_count"]))

    def read_proof(task: dict) -> tuple[dict, bytes]:
        return verify_task_proof(task, shards, selection_prefix, proof_prefix)

    with ThreadPoolExecutor(max_workers=REPORTS_PER_READ) as pool:
        for chunk in batched(configs, REPORTS_PER_READ):
            for proof, raw in pool.map(read_proof, chunk):
                path = task_report_path(proof_prefix, proof["config"])
                task_pins.append({"path": path, "sha256": sha256(raw), "size": len(raw)})
                for member in proof["verified_shards"]:
                    name = member["source"]
                    selected = member["selected_quality_counts"]
                    cluster_path = member["cluster_path"]
                    require(
                        member["normalized_path"]
                        == prefix_join(bindings[name].normalized_dir, StoragePath(cluster_path).name)
                        and member["normalized_rows"] == sum(census[cluster_path].values()),
                        f"Verified normalized shard scope differs from frozen source {name}",
                    )
                    check_quality_counts(selected, census[cluster_path], bucket_domain)
                    for cluster, buckets in selected.items():
                        observed[cluster].update(buckets)
                        by_source[name][cluster].update(buckets)
                    groups[name].append(member)

    require(observed == expected_quality, "Verified selection differs from frozen cluster and quality totals")
    coverage = {
        source: sum(sum(buckets.values()) for buckets in by_source[source].values()) for source in expected_sources
    }
    require(coverage == expected_sources, "Verified selection differs from frozen source occurrence totals")
    source_summaries = {}
    with TemporaryDirectory(prefix="all-cluster-selection-indices-") as directory:
        for source in sorted(groups):
            records = groups[source]
            binding = {"inventory_sha256": config["inventory_sha256"], "census_sha256": config["census_sha256"]}
            source_summaries[source] = {
                "selected_occurrences": coverage[source],
                "quality_counts_by_cluster": by_source[source],
                "index": write_source_index(source, records, binding, output_prefix, Path(directory)),
            }
    summary = {
        "schema": SUMMARY_SCHEMA,
        **common_config,
        "store_artifact": {"path": store_path, "sha256": store_sha256},
        "selected_occurrences": sum(coverage.values()),
        "quality_counts_by_cluster": expected_quality,
        "sources": source_summaries,
        "verified_shards": len(shards),
        "proof_tasks": task_pins,
    }
    summary_path = prefix_join(output_prefix, "selection-summary.json")
    raw = stable_json(summary)
    publish_report(summary_path, raw)
    seal = {
        "schema": SEAL_SCHEMA,
        "complete": True,
        "selection_summary": {"path": summary_path, "sha256": sha256(raw), "size": len(raw)},
        "selected_occurrences": summary["selected_occurrences"],
        "verified_shards": summary["verified_shards"],
    }
    publish_marker(prefix_join(output_prefix, "_complete.json"), seal)
    return seal


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = argparse.ArgumentParser(add_help=False)
    inputs.add_argument("--inventory", required=True)
    inputs.add_argument("--inventory-sha256", type=verify_digest, required=True)
    inputs.add_argument("--census", required=True)
    inputs.add_argument("--census-sha256", type=verify_digest, required=True)
    inputs.add_argument("--exact-catalog-root", required=True)
    inputs.add_argument("--fuzzy-catalog-root", required=True)
    inputs.add_argument("--selection-prefix", required=True)
    inputs.add_argument("--output-prefix", required=True)
    inputs.add_argument("--task-count", type=int)
    commands = parser.add_subparsers(dest="command", required=True)
    verifier = commands.add_parser("verify", parents=[inputs])
    verifier.add_argument("--task-index", type=int)
    verifier.add_argument("--task-index-offset", type=int, default=0)
    verifier.add_argument("--workers", type=int, default=4)
    reducer = commands.add_parser("aggregate", parents=[inputs])
    reducer.add_argument("--proof-prefix", required=True)
    reducer.add_argument("--store-artifact", required=True)
    reducer.add_argument("--store-artifact-sha256", type=verify_digest, required=True)
    args = parser.parse_args()
    info = get_job_info()
    if args.command == "verify":
        if args.task_index is None and info is None:
            parser.error("Supply --task-index outside Iris")
        if args.workers <= 0 or args.task_index_offset < 0:
            parser.error("Require a positive worker count and nonnegative task offset")
        index = (args.task_index if args.task_index is not None else info.task_index) + args.task_index_offset
        count = args.task_count if args.task_count is not None else info.num_tasks if info else None
    else:
        index, count = 0, args.task_count
    if count is None:
        parser.error("Supply --task-count outside Iris")
    config = task_config(
        args.inventory_sha256, args.census_sha256, args.exact_catalog_root, args.fuzzy_catalog_root, index, count
    )
    inventory, census = read_inputs(
        args.inventory,
        args.inventory_sha256,
        args.census,
        args.census_sha256,
        args.exact_catalog_root,
        args.fuzzy_catalog_root,
    )
    if args.command == "verify":
        proof = verify_task(inventory, census, config, args.selection_prefix, args.output_prefix, args.workers)
        LOGGER.info("Verified %d complete compact ledgers", len(proof["verified_shards"]))
    else:
        seal = aggregate(
            inventory,
            census,
            config,
            args.selection_prefix,
            args.proof_prefix,
            args.output_prefix,
            args.store_artifact,
            args.store_artifact_sha256,
        )
        LOGGER.info("Sealed %d occurrences across %d shards", seal["selected_occurrences"], seal["verified_shards"])


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
