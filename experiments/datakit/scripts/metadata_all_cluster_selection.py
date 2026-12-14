# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Select every frozen Hero cluster in a single pass over each normalized shard."""

import argparse
import dataclasses
import hashlib
import json
import logging
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow as pa
import pyarrow.parquet as pq
from iris.cluster.client.job_info import get_job_info
from rigging.filesystem.buckets import filesystem_for
from rigging.filesystem.storage_path import prefix_join

from experiments.datakit.scripts.hero_row_locations.nemotron_v21.uuid_index import (
    MIB,
    publish_marker,
    read_bytes,
    upload_content,
)
from experiments.datakit.scripts.metadata_cluster_census import inventory_shards
from experiments.datakit.scripts.metadata_cluster_selection import (
    _digest,
    _read_json,
    _write_json,
    shard_manifest,
    source_bindings,
)
from experiments.datakit.store.metadata import ShardManifest, SparseDuplicateSource, iter_cluster_rows

TASK_SCHEMA = "hero-all-cluster-selection-task-v1"
SHARD_SCHEMA = "hero-all-cluster-selection-shard-v1"
LEDGER_SCHEMA = pa.schema(
    [
        pa.field("normalized_row", pa.int64(), nullable=False),
        pa.field("id", pa.binary(16), nullable=False),
        pa.field("cluster_id", pa.uint8(), nullable=False),
        pa.field("quality_bucket", pa.uint8(), nullable=False),
    ]
)
MAX_LEDGER_BYTES = 512 * MIB
CHECKPOINT_INTERVAL = 60
logger = logging.getLogger(__name__)


def read_inputs(
    inventory_uri: str,
    inventory_sha256: str,
    census_uri: str,
    census_sha256: str,
    exact_catalog: str,
    fuzzy_catalog: str,
) -> tuple[dict, dict]:
    """Bind the complete assignment histograms to the frozen shard inventory."""
    inventory = _read_json(inventory_uri)
    if _digest(inventory) != inventory_sha256:
        raise ValueError("Normalized inventory semantic digest differs")
    fs, key = filesystem_for(census_uri)
    with fs.open(key, "rt", compression="infer") as stream:
        counts = json.load(stream)
    if _digest(counts) != census_sha256:
        raise ValueError("Census assignment histogram semantic digest differs")
    shards = inventory_shards(inventory, None)
    if set(counts) != {shard.path for shard in shards}:
        raise ValueError("Census must cover every frozen shard")
    view = inventory["store_config"]["cluster_view"]
    if not 0 < view <= 256 or any(
        not isinstance(row, dict)
        or any(
            str(int(cluster)) != cluster or not 0 <= int(cluster) < view or type(total) is not int or total <= 0
            for cluster, total in row.items()
        )
        for row in counts.values()
    ):
        raise ValueError("Invalid complete per-shard census")
    if exact_catalog not in inventory["records"] or fuzzy_catalog not in inventory["records"]:
        raise ValueError("Duplicate catalogs are absent from the frozen inventory")
    return inventory, counts


def export_shard(
    manifest: ShardManifest,
    binding: SparseDuplicateSource,
    *,
    output_root: str,
    assignments: dict[str, int],
    view: int,
    fuzzy_exempt: bool,
    batch_size: int,
) -> tuple[str, str]:
    """Select all clusters in one input pass and publish a digest-pinned compact ledger."""
    marker = prefix_join(output_root, "_complete.json")
    fs, marker_key = filesystem_for(marker)
    fields = {"schema": SHARD_SCHEMA, "manifest": dataclasses.asdict(manifest), "assignment_counts": assignments}
    if not fs.exists(marker_key):
        assignment_counts: Counter[int] = Counter()
        selected: dict[int, Counter[int]] = defaultdict(Counter)
        with TemporaryDirectory(prefix="hero-all-cluster-shard-") as temporary:
            path = Path(temporary) / "selection.parquet"
            rows = iter_cluster_rows(
                manifest,
                cluster_view=view,
                target_cluster=None,
                fuzzy_exempt=fuzzy_exempt,
                duplicate_source=binding,
                batch_size=batch_size,
                assignment_counts=assignment_counts,
            )
            with pq.ParquetWriter(path, LEDGER_SCHEMA, compression="zstd") as writer:
                while batch := list(islice(rows, batch_size)):
                    ids = [bytes.fromhex(row["id"]) for row in batch]
                    clusters = [row["cluster_id"] for row in batch]
                    qualities = [row["quality_bucket"] for row in batch]
                    positions = [row["normalized_row"] for row in batch]
                    for cluster, quality in zip(clusters, qualities, strict=True):
                        selected[cluster][quality] += 1
                    writer.write_table(pa.Table.from_arrays([positions, ids, clusters, qualities], schema=LEDGER_SCHEMA))
            if assignments != {str(cluster): count for cluster, count in assignment_counts.items()}:
                raise ValueError(f"Frozen census differs from row assignments for {manifest.cluster}")
            payload = upload_content(path, output_root, path.name, MAX_LEDGER_BYTES)
        publish_marker(marker, {**fields, "selected_quality_counts": dict(selected), "output": payload})
    raw = read_bytes(marker, MIB)
    receipt = json.loads(raw)
    output = receipt["output"]
    if any(receipt[key] != value for key, value in fields.items()) or output["path"] != prefix_join(
        output_root, f"sha256={output['sha256']}/selection.parquet"
    ):
        raise ValueError(f"Existing shard ledger belongs to another scope: {marker}")
    output_fs, output_key = filesystem_for(output["path"])
    if output_fs.size(output_key) != output["size"]:
        raise ValueError(f"Shard ledger size differs from its receipt: {output['path']}")
    return marker, hashlib.sha256(raw).hexdigest()


def run_task(
    inventory: dict,
    census: dict,
    *,
    inventory_sha256: str,
    census_sha256: str,
    exact_catalog_root: str,
    fuzzy_catalog_root: str,
    output_prefix: str,
    task_index: int,
    task_count: int,
    workers: int,
    batch_size: int,
    max_shards: int | None = None,
) -> dict:
    """Select the assigned shards and checkpoint completed outputs."""
    if not (0 <= task_index < task_count and workers > 0 and batch_size > 0):
        raise ValueError("Invalid selection task or batch dimensions")
    if max_shards is not None and max_shards <= 0:
        raise ValueError("A bounded selection must process at least one shard")
    shards = inventory_shards(inventory, None)
    sources = {source["marin_source"]: source for source in inventory["sources"]}
    bindings = source_bindings(inventory, exact_catalog_root, fuzzy_catalog_root)
    config = {
        "inventory_sha256": inventory_sha256,
        "census_sha256": census_sha256,
        "exact_catalog_root": exact_catalog_root,
        "fuzzy_catalog_root": fuzzy_catalog_root,
        "task_index": task_index,
        "task_count": task_count,
    }
    indices = range(task_index, len(shards), task_count)
    if max_shards is not None:
        config["max_shards"] = max_shards
        indices = indices[:max_shards]
    report_path = prefix_join(output_prefix, f"task-{task_index:05d}-of-{task_count:05d}.json")
    fs, key = filesystem_for(report_path)
    report: dict = (
        _read_json(report_path)
        if fs.exists(key)
        else {"schema": TASK_SCHEMA, "config": config, "complete": False, "completed": []}
    )
    if report["schema"] != TASK_SCHEMA or report["config"] != config:
        raise ValueError("Selection checkpoint scope differs")
    task_prefix = prefix_join(output_prefix, f"task={task_index:05d}")

    def export(index: int) -> dict:
        shard = shards[index]
        source = sources[shard.source]
        binding = bindings[shard.source]
        marker, digest = export_shard(
            shard_manifest(inventory, source, shard.path, binding),
            binding,
            output_root=prefix_join(task_prefix, f"shard={index:08d}"),
            assignments=census[shard.path],
            view=inventory["store_config"]["cluster_view"],
            fuzzy_exempt=source["fuzzy_exempt"],
            batch_size=batch_size,
        )
        return {
            "index": index,
            "source": shard.source,
            "cluster_path": shard.path,
            "marker": marker,
            "marker_sha256": digest,
        }

    completed = report["completed"]
    if [entry["index"] for entry in completed] != list(indices[: len(completed)]):
        raise ValueError("Selection checkpoint is not an ordered prefix of the shard assignment")
    for entry in completed:
        index = entry["index"]
        expected = prefix_join(task_prefix, f"shard={index:08d}/_complete.json")
        if (
            entry["marker"] != expected
            or entry["source"] != shards[index].source
            or entry["cluster_path"] != shards[index].path
            or hashlib.sha256(read_bytes(expected, MIB)).hexdigest() != entry["marker_sha256"]
        ):
            raise ValueError("Selection checkpoint does not reproduce its frozen shard receipt")

    last_checkpoint = time.monotonic()
    pending = iter(indices[len(completed) :])
    with ThreadPoolExecutor(max_workers=workers) as pool:
        while batch := list(islice(pending, workers)):
            try:
                completed.extend(pool.map(export, batch))
            except Exception:
                _write_json(report_path, report)
                raise
            if time.monotonic() - last_checkpoint >= CHECKPOINT_INTERVAL:
                _write_json(report_path, report)
                logger.info("Task %d selected %d/%d shards", task_index, len(completed), len(indices))
                last_checkpoint = time.monotonic()
    report["complete"] = True
    _write_json(report_path, report)
    logger.info("Task %d selected %d shards", task_index, len(completed))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "inventory",
        "inventory-sha256",
        "census",
        "census-sha256",
        "exact-catalog-root",
        "fuzzy-catalog-root",
        "output-prefix",
    ):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--task-index", type=int)
    parser.add_argument("--task-count", type=int, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=8192)
    parser.add_argument("--max-shards", type=int)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    index = args.task_index
    if index is None:
        job = get_job_info()
        if job is None or job.num_tasks != args.task_count:
            parser.error("Task count must equal the enclosing Iris job or supply a task index")
        index = job.task_index
    inventory, counts = read_inputs(
        args.inventory,
        args.inventory_sha256,
        args.census,
        args.census_sha256,
        args.exact_catalog_root,
        args.fuzzy_catalog_root,
    )
    run_task(
        inventory,
        counts,
        inventory_sha256=args.inventory_sha256,
        census_sha256=args.census_sha256,
        exact_catalog_root=args.exact_catalog_root,
        fuzzy_catalog_root=args.fuzzy_catalog_root,
        output_prefix=args.output_prefix,
        task_index=index,
        task_count=args.task_count,
        workers=args.workers,
        batch_size=args.batch_size,
        max_shards=args.max_shards,
    )


if __name__ == "__main__":
    main()
