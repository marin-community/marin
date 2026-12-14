# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Measure locator coverage against the independently audited frozen Hero selection."""

import argparse
import json
from collections import Counter
from collections.abc import Sequence

from experiments.datakit.scripts.hero_row_locations.catalogue import MAX_PLAN_BYTES, read_catalogue, read_pinned_json
from experiments.datakit.scripts.hero_row_locations.compact_selection_keys import MAX_INDEX_BYTES, read_artifact
from experiments.datakit.scripts.hero_row_locations.coverage import (
    COVERAGE_SCHEMA as LEGACY_COVERAGE_SCHEMA,
)
from experiments.datakit.scripts.hero_row_locations.coverage import (
    SELECTION_SCHEMA as LEGACY_SELECTION_SCHEMA,
)
from experiments.datakit.scripts.hero_row_locations.coverage import (
    pinned_object,
)
from experiments.datakit.scripts.hero_row_locations.nemotron_v21.uuid_index import pinned_json, require, stable_json
from experiments.datakit.scripts.metadata_all_cluster_verification import SEAL_SCHEMA, SUMMARY_SCHEMA

LOCATOR_SCHEMA = "hero-compact-source-locator-seal-v1"
COVERAGE_SCHEMA = "hero-all-cluster-row-location-coverage-v1"
TARGET_NUMERATOR = 199
TARGET_DENOMINATOR = 200


def bucket_counts(counts: dict) -> Counter[tuple[str, str]]:
    flattened = Counter()
    for cluster, buckets in counts.items():
        require(type(buckets) is dict and bool(buckets), "Invalid locator bucket counts")
        for bucket, count in buckets.items():
            require(type(count) is int and count > 0, "Locator bucket counts must be positive integers")
            flattened[cluster, bucket] = count
    return flattened


def load_verified_summary(selection: dict) -> dict:
    """Read the exact verified selection named by the coverage plan."""
    seal = pinned_json(selection["uri"], selection["sha256"])
    require(seal["schema"] == SEAL_SCHEMA and seal["complete"] is True, "Coverage requires a verified selection")
    summary = json.loads(read_artifact(seal["selection_summary"], MAX_INDEX_BYTES))
    require(
        summary["schema"] == SUMMARY_SCHEMA
        and summary["verified_shards"] == seal["verified_shards"]
        and summary["selected_occurrences"] == seal["selected_occurrences"],
        "Selection summary differs from the frozen selection seal",
    )
    return summary


def source_coverage(receipt: dict, selection: dict, expected_source: dict) -> Counter[tuple[str, str]]:
    """Require a complete audit of matched and missing portions for one frozen source."""
    binding = receipt["binding"]
    require(
        receipt["schema"] == LOCATOR_SCHEMA
        and receipt["complete_audit"] is True
        and binding["selection_seal"] == selection
        and binding["source_index"] == expected_source["index"]
        and receipt["quality_counts_by_cluster"] == expected_source["quality_counts_by_cluster"]
        and receipt["selected_occurrences"] == expected_source["selected_occurrences"],
        "Locator audit belongs to a different source index or frozen selection",
    )
    expected = bucket_counts(expected_source["quality_counts_by_cluster"])
    matched = bucket_counts(receipt["matched_quality_counts_by_cluster"])
    missing = bucket_counts(receipt["unmatched_quality_counts_by_cluster"])
    require(
        matched + missing == expected
        and matched.total() == receipt["matched_occurrences"]
        and missing.total() == receipt["unmatched_occurrences"]
        and expected.total() == receipt["selected_occurrences"]
        and receipt["complete_source_locators"] is (not missing),
        "Matched and missing locations do not close the frozen selection",
    )
    return matched


def load_legacy_coverage(pin: dict, summary: dict) -> tuple[str, dict[str, int]]:
    """Verify the earlier single-cluster proof against the same frozen selection."""
    report = pinned_json(pin["uri"], pin["sha256"], MAX_INDEX_BYTES)
    selection = report["selection_seal"]
    seal = pinned_json(selection["uri"], selection["sha256"], MAX_INDEX_BYTES)
    inputs = pinned_object(seal, "selection-inputs.json", MAX_INDEX_BYTES)
    original = pinned_object(seal, "selection-summary.json", MAX_INDEX_BYTES)
    cluster = str(report["cluster"])
    require(
        report["schema"] == LEGACY_COVERAGE_SCHEMA
        and seal["schema"] == LEGACY_SELECTION_SCHEMA
        and seal["complete_frozen_selection"] is True
        and original["complete_cluster"] is True
        and seal["cluster_id"] == original["target_cluster"] == report["cluster"] == inputs["cluster"]
        and inputs["selection_inventory_semantic_sha256"] == summary["inventory_sha256"]
        and inputs["exact_catalog_root"] == summary["exact_catalog_root"]
        and inputs["fuzzy_catalog_root"] == summary["fuzzy_catalog_root"]
        and inputs["store_uri"] + "/.artifact.json" == summary["store_artifact"]["path"]
        and original["quality_counts"] == summary["quality_counts_by_cluster"][cluster]
        and original["selected_occurrences"] == report["selected_occurrences"] == seal["selected_occurrences"],
        "Earlier coverage belongs to another frozen selection",
    )
    expected = {
        source: scope["quality_counts_by_cluster"][cluster]
        for source, scope in summary["sources"].items()
        if cluster in scope["quality_counts_by_cluster"]
    }
    older = {
        source: scope["quality_counts"] for source, scope in original["sources"].items() if scope["selected_occurrences"]
    }
    require(
        expected == older and report["remaining_by_source"].keys() <= expected.keys(), "Earlier source scope changed"
    )
    verified = {}
    for source, buckets in expected.items():
        selected = sum(buckets.values())
        remaining = report["remaining_by_source"].get(source, 0)
        require(type(remaining) is int and 0 <= remaining <= selected, "Invalid earlier coverage by source")
        verified[source] = selected - remaining
    require(
        sum(verified.values()) == report["verified_occurrences"]
        and report["selected_occurrences"] - sum(verified.values()) == report["remaining_occurrences"],
        "Earlier locator coverage by source does not reconcile",
    )
    return cluster, verified


def load_legacy_catalogue(pin: dict, summary: dict) -> tuple[str, dict[str, int]]:
    """Read the earlier locator catalogue and reconcile every source and bucket."""
    _, catalogue = read_catalogue(pin["uri"], pin["sha256"])
    plan = read_pinned_json(pin["frozen_plan"], catalogue["frozen_plan"]["sha256"], limit=MAX_PLAN_BYTES)
    cluster = str(catalogue["target_cluster"])
    require(
        plan["selection_inventory_sha256"] == summary["inventory_sha256"]
        and plan["target_cluster"] == catalogue["target_cluster"]
        and plan["selected_occurrences"] == catalogue["coverage"]["total_selected_occurrences"],
        "Earlier catalogue belongs to another frozen selection",
    )
    expected = {
        source: scope["quality_counts_by_cluster"][cluster]
        for source, scope in summary["sources"].items()
        if cluster in scope["quality_counts_by_cluster"]
    }
    gaps = catalogue["remaining_gaps"]
    verified = {}
    for source in plan["sources"]:
        name = source["marin_source"]
        quality = Counter()
        for ledger in source["ledgers"]:
            quality.update(ledger["quality_counts"])
        selected = source["selected_occurrences"]
        missing = gaps.get(name, {}).get("selected_occurrences", 0)
        require(
            quality == expected[name] and quality.total() == selected and 0 <= missing <= selected,
            f"Earlier catalogue does not cover the current frozen scope of {name}",
        )
        verified[name] = selected - missing
    require(
        verified.keys() == expected.keys()
        and len(verified) == len(plan["sources"]) == catalogue["coverage"]["total_sources"]
        and gaps.keys() <= verified.keys()
        and sum(verified.values()) == catalogue["coverage"]["verified_selected_occurrences"],
        "Earlier catalogue coverage does not close",
    )
    return cluster, verified


def coverage(
    selection: dict,
    summary: dict,
    locators: list[tuple[dict, dict]],
    legacy_pins: list[dict],
    legacy_catalogues: Sequence[dict] = (),
) -> dict:
    """Count a source once per bucket using the strongest independently audited lower bound."""
    sources = summary["sources"]
    observed: dict[str, Counter] = {}
    locator_pins: dict[str, list] = {}
    for pin, receipt in locators:
        source = receipt["binding"]["source"]
        matched = source_coverage(receipt, selection, sources[source])
        observed[source] = observed.get(source, Counter()) | matched
        locator_pins.setdefault(source, []).append(pin)
    legacy: dict[str, Counter] = {}
    for pin in legacy_pins:
        name, per_source = load_legacy_coverage(pin, summary)
        legacy[name] = legacy.get(name, Counter()) | Counter(per_source)
    for pin in legacy_catalogues:
        name, per_source = load_legacy_catalogue(pin, summary)
        legacy[name] = legacy.get(name, Counter()) | Counter(per_source)
    selected_buckets = bucket_counts(summary["quality_counts_by_cluster"])
    source_buckets = Counter()
    remaining_by_cluster: dict[str, dict[str, int]] = {cluster: {} for cluster, _ in selected_buckets}
    matched_clusters: Counter[str] = Counter()
    for source, scope in sources.items():
        selected = bucket_counts(scope["quality_counts_by_cluster"])
        matched = observed.get(source, Counter())
        source_buckets.update(selected)
        for cluster, buckets in scope["quality_counts_by_cluster"].items():
            occurrences = sum(buckets.values())
            located = max(sum(matched[cluster, bucket] for bucket in buckets), legacy.get(cluster, {}).get(source, 0))
            matched_clusters[cluster] += located
            if located < occurrences:
                remaining_by_cluster[cluster][source] = occurrences - located
    require(
        source_buckets == selected_buckets and selected_buckets.total() == summary["selected_occurrences"],
        "Cluster, source and bucket denominators disagree",
    )
    clusters = {}
    for cluster, gaps in sorted(remaining_by_cluster.items(), key=lambda item: int(item[0])):
        denominator = sum(count for (name, _), count in selected_buckets.items() if name == cluster)
        matched = matched_clusters[cluster]
        require(sum(gaps.values()) + matched == denominator, "Cluster coverage does not reconcile")
        threshold = (TARGET_NUMERATOR * denominator + TARGET_DENOMINATOR - 1) // TARGET_DENOMINATOR
        clusters[cluster] = {
            "selected_occurrences": denominator,
            "verified_occurrences": matched,
            "target_occurrences": threshold,
            "additional_needed": max(0, threshold - matched),
            "target_reached": matched >= threshold,
            "remaining_by_source": dict(sorted(gaps.items(), key=lambda item: (-item[1], item[0]))),
        }
    return {
        "schema": COVERAGE_SCHEMA,
        "selection_seal": selection,
        "selected_occurrences": source_buckets.total(),
        "verified_occurrences": matched_clusters.total(),
        "all_clusters_reached": all(row["target_reached"] for row in clusters.values()),
        "clusters": clusters,
        "locators": locator_pins,
        "legacy_coverage": legacy_pins,
        "legacy_catalogues": list(legacy_catalogues),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", required=True, nargs=2, metavar=("URI", "SHA256"))
    parser.add_argument("--receipt", action="append", default=[], nargs=2, metavar=("URI", "SHA256"))
    parser.add_argument("--legacy-coverage", action="append", default=[], nargs=2, metavar=("URI", "SHA256"))
    parser.add_argument("--legacy-catalogue", action="append", default=[], nargs=3, metavar=("URI", "SHA256", "PLAN"))
    args = parser.parse_args()
    selection = dict(zip(("uri", "sha256"), args.selection, strict=True))
    receipts = [
        ({"uri": uri, "sha256": digest}, pinned_json(uri, digest, MAX_INDEX_BYTES)) for uri, digest in args.receipt
    ]
    legacy = [{"uri": uri, "sha256": digest} for uri, digest in args.legacy_coverage]
    catalogues = [{"uri": uri, "sha256": digest, "frozen_plan": path} for uri, digest, path in args.legacy_catalogue]
    report = coverage(selection, load_verified_summary(selection), receipts, legacy, catalogues)
    print(stable_json(report).decode(), end="")


if __name__ == "__main__":
    main()
