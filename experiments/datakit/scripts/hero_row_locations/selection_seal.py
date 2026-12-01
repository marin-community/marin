# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Seal a frozen selection after independent ledger verification."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from rigging.filesystem.storage_path import prefix_join

from experiments.datakit.scripts.hero_row_locations.catalogue import read_pinned_bytes, read_pinned_json, verify_digest
from experiments.datakit.scripts.hero_row_locations.coverage import SELECTION_SCHEMA
from experiments.datakit.scripts.hero_row_locations.nemotron_v21.uuid_index import MIB, read_bytes, require, sha256
from experiments.datakit.scripts.metadata_cluster_selection import (
    _digest,
    aggregate_selection_reports,
    read_pinned_census_counts,
)
from experiments.datakit.scripts.metadata_cluster_verification import aggregate_verification_reports

REPORT_CAP = 8 * MIB
INVENTORY_CAP = 128 * MIB


def expected_quality_counts(inventory: dict, artifact: dict, cluster: int) -> dict:
    """Read authoritative frozen counts for the selected cluster and store."""
    store = artifact["result"]
    require(
        store["cluster_view"] == inventory["store_config"]["cluster_view"]
        and store["split"] == inventory["store_config"]["split"]
        and store["bucket_edges"] == inventory["bucket_edges"]
        and set(store["source_names"]) == {source["marin_source"] for source in inventory["sources"]}
        and artifact["provenance"]["tree_hash"] == inventory["store_provenance"]["tree_hash"],
        "Frozen store and selection inventory differ",
    )
    buckets = [bucket for bucket in store["buckets"] if bucket["cluster_id"] == cluster]
    result = {str(bucket["quality_bucket"]): bucket["total_elements"] for bucket in buckets}
    require(result and len(result) == len(buckets), "Expected distinct populated frozen-store quality buckets")
    return result


def task_reports(prefix: str, count: int) -> list[dict]:
    paths = [prefix_join(prefix, f"task-{index:05d}-of-{count:05d}.json") for index in range(count)]
    with ThreadPoolExecutor(max_workers=12) as pool:
        return list(pool.map(lambda path: json.loads(read_bytes(path, REPORT_CAP)), paths))


def verified_selection(
    manifest: dict, inventory: dict, census: dict, expected: dict, args: argparse.Namespace
) -> tuple[dict, dict]:
    count, cluster = manifest["task_count"], manifest["cluster"]
    require(count > 0 and manifest["selection_inventory_semantic_sha256"] == _digest(inventory), "Invalid frozen scope")
    reports = task_reports(args.selection_prefix, count)
    for index, report in enumerate(reports):
        scope = prefix_join(args.selection_prefix, f"task={index:05d}") + "/"
        require(
            report["config"]["task_index"] == index
            and all(item["output"].startswith(scope) for item in report["completed"] if item["status"] == "selected"),
            "Selection ledger lies outside its frozen task assignment",
        )
    summary = aggregate_selection_reports(
        inventory,
        reports,
        target_cluster=cluster,
        census_counts=census,
        exact_catalog_root=manifest["exact_catalog_root"],
        fuzzy_catalog_root=manifest["fuzzy_catalog_root"],
    )
    require(
        summary["task_count"] == count
        and summary["quality_counts"] == expected
        and summary["selected_occurrences"] == sum(expected.values())
        and summary["selection_shards"] == manifest["census_positive_shards"],
        "Aggregated selection differs from the frozen-store counts or census shard coverage",
    )
    verification = aggregate_verification_reports(
        inventory, reports, task_reports(args.verification_prefix, count), summary
    )
    return summary, verification


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("inputs", "inventory", "census-counts", "store-artifact", "selection-prefix", "verification-prefix"):
        parser.add_argument(f"--{name}", required=True)
    for name in ("inputs", "store-artifact"):
        parser.add_argument(f"--{name}-sha256", required=True, type=verify_digest)
    parser.add_argument("--seal-prefix", required=True, help="Destination for the sealed metadata files")
    parser.add_argument("--out", type=Path, required=True, help="New local directory for the sealed metadata files")
    args = parser.parse_args()

    inputs = read_pinned_bytes(args.inputs, args.inputs_sha256, limit=REPORT_CAP)
    manifest = json.loads(inputs)
    inventory = read_pinned_json(args.inventory, manifest["selection_inventory_byte_sha256"], limit=INVENTORY_CAP)
    read_pinned_bytes(args.census_counts, manifest["target_counts_compressed_sha256"], limit=REPORT_CAP)
    census = read_pinned_census_counts(args.census_counts, manifest["target_counts_semantic_sha256"])
    artifact = read_pinned_json(args.store_artifact, args.store_artifact_sha256, limit=INVENTORY_CAP)
    expected = expected_quality_counts(inventory, artifact, manifest["cluster"])
    summary, verification = verified_selection(manifest, inventory, census, expected, args)
    args.out.mkdir()
    objects = {}
    for name, raw in {
        "selection-inputs.json": inputs,
        "selection-summary.json": (json.dumps(summary, indent=2, sort_keys=True) + "\n").encode(),
        "verification-summary.json": (json.dumps(verification, indent=2, sort_keys=True) + "\n").encode(),
    }.items():
        (args.out / name).write_bytes(raw)
        objects[name] = {"uri": prefix_join(args.seal_prefix, name), "sha256": sha256(raw), "bytes": len(raw)}
    seal = {
        "schema": SELECTION_SCHEMA,
        "cluster_id": manifest["cluster"],
        "complete_frozen_selection": True,
        "selected_occurrences": verification["verified_occurrences"],
        "selected_sources": sum(item["selected_occurrences"] > 0 for item in summary["sources"].values()),
        "verified_ledgers": verification["verified_shards"],
        "verified_locator_occurrences": 0,
        "quality_counts": expected,
        "selection_semantic_sha256": verification["selection_summary_sha256"],
        "store_artifact": {"uri": args.store_artifact, "sha256": args.store_artifact_sha256},
        "objects": objects,
    }
    raw = (json.dumps(seal, indent=2, sort_keys=True) + "\n").encode()
    (args.out / "_complete.json").write_bytes(raw)
    print(json.dumps({"uri": prefix_join(args.seal_prefix, "_complete.json"), "sha256": sha256(raw), **seal}))


if __name__ == "__main__":
    main()
