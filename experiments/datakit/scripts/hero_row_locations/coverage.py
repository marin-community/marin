# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Reconcile verified locator receipts against a frozen cluster selection."""

import argparse
import csv
from collections import Counter
from fractions import Fraction
from pathlib import Path

from experiments.datakit.scripts.hero_row_locations.catalogue import (
    MAX_CONTROL_BYTES,
    read_pinned_bytes,
    read_pinned_json,
    verify_digest,
)
from experiments.datakit.scripts.hero_row_locations.nemotron_v21.uuid_index import require, sha256, stable_json

SELECTION_SCHEMA = "hero-cluster-selection-seal-v1"
COVERAGE_SCHEMA = "hero-row-location-coverage-v1"
SOURCE_SCHEMAS = frozenset(
    {
        "hero-cluster13-qa-audited-row-locations-v1",
        "hero-nemotron-code-audited-row-locations-v1",
        "hero-original-row-locations-v1",
    }
)
SUMMARY_CAP = 128 * MAX_CONTROL_BYTES


def pinned_object(seal: dict, name: str, cap: int = MAX_CONTROL_BYTES) -> dict:
    pin = seal["objects"][name]
    return read_pinned_json(pin["uri"], pin["sha256"], size=pin["bytes"], limit=cap)


def verified_baseline(seal: dict, sources: dict) -> dict[str, int]:
    """Read the verified pilot counts already bound by the selection seal."""
    pin = seal["objects"].get("source-coverage.csv")
    counts = {}
    if pin:
        raw = read_pinned_bytes(pin["uri"], pin["sha256"], limit=MAX_CONTROL_BYTES)
        require(len(raw) == pin["bytes"], "Frozen coverage baseline size differs")
        for row in csv.DictReader(raw.decode().splitlines()):
            source = row["source"]
            selected = int(row["selected_occurrences"])
            verified = int(row["verified_located_occurrences"])
            require(
                source not in counts
                and selected == sources.get(source, {}).get("selected_occurrences", 0)
                and 0 <= verified <= selected,
                f"Frozen pilot coverage differs for {source}",
            )
            counts[source] = verified
    require(sum(counts.values()) == seal.get("verified_locator_occurrences", 0), "Frozen pilot totals do not reconcile")
    return counts


def verify_native_replay_acceptance(receipt: dict) -> None:
    """Check the separate normalization placement proof for native replay."""
    links = {"source_locator_seal", "normalized_sidecar_placement"}
    require(links <= receipt.keys(), "Native replay receipt lacks a normalization sidecar placement audit")
    index = receipt["source_locator_seal"]
    sidecars = receipt["normalized_sidecar_placement"]
    audited = read_pinned_json(index["uri"], index["sha256"])
    placement = read_pinned_json(sidecars["uri"], sidecars["sha256"])
    require(
        audited == {key: value for key, value in receipt.items() if key not in links}
        and placement["schema"] == "hero-normalized-sidecar-placement-audit-v1"
        and placement["source"] == receipt["source"]
        and placement["cluster"] == receipt["cluster"]
        and placement["plan_sha256"] == receipt["plan_sha256"]
        and placement["selected_rows_audited"] == receipt["selected_occurrences"]
        and placement["all_sidecar_rows_in_exact_id_shard"] is True
        and placement["all_selected_rows_in_exact_id_shard"] is True,
        "Native replay placement proof does not reconcile to the audited coordinates",
    )


def build_coverage(selection: dict[str, str], pins: list[dict[str, str]], target: Fraction) -> dict:
    """Count full source seals once and include previously verified pilot coordinates."""
    seal = read_pinned_json(selection["uri"], selection["sha256"])
    summary = pinned_object(seal, "selection-summary.json", SUMMARY_CAP)
    cluster, total = seal["cluster_id"], seal["selected_occurrences"]
    sources = summary["sources"]
    selected = {name: item for name, item in sources.items() if item["selected_occurrences"]}
    quality = Counter()
    for item in selected.values():
        quality.update(item["quality_counts"])
    require(
        seal["schema"] == SELECTION_SCHEMA
        and seal["complete_frozen_selection"] is True
        and summary["complete_cluster"] is True
        and summary["target_cluster"] == cluster
        and len(selected) == seal["selected_sources"]
        and total == summary["selected_occurrences"] == sum(item["selected_occurrences"] for item in selected.values())
        and total == sum(quality.values()) > 0
        and quality == seal["quality_counts"] == summary["quality_counts"],
        "Source totals or quality buckets differ from the frozen selection",
    )
    require(0 < target <= 1, "Coverage target must be greater than 0% and at most 100%")
    baseline = verified_baseline(seal, sources)
    completed = {}
    for pin in pins:
        receipt = read_pinned_json(pin["uri"], pin["sha256"])
        source = receipt["source"]
        require(source in selected and source not in completed, f"Unknown or repeated source receipt: {source}")
        scope = selected[source]
        require(
            receipt["schema"] in SOURCE_SCHEMAS
            and receipt["cluster"] == cluster
            and receipt["selection_seal"] == selection
            and receipt["complete_source_locators"] is True
            and receipt["complete_cluster"] is False
            and receipt["provider_files"] > 0
            and receipt["selected_occurrences"]
            == receipt["counts"]["selected_main_occurrences"]
            == scope["selected_occurrences"]
            and receipt["quality_counts"] == scope["quality_counts"],
            f"Locator receipt does not reconcile to frozen source {source}",
        )
        if receipt["schema"] == "hero-original-row-locations-v1" and receipt["identity_proof"] == "native-uuid":
            verify_native_replay_acceptance(receipt)
        completed[source] = pin
    remaining = {}
    covered = 0
    for name, item in selected.items():
        occurrences = item["selected_occurrences"]
        located = occurrences if name in completed else baseline.get(name, 0)
        covered += located
        if located < occurrences:
            remaining[name] = occurrences - located
    threshold = -(-total * target.numerator // target.denominator)
    return {
        "schema": COVERAGE_SCHEMA,
        "cluster": cluster,
        "selection_seal": selection,
        "selected_occurrences": total,
        "verified_occurrences": covered,
        "remaining_occurrences": total - covered,
        "target_occurrences": threshold,
        "target_reached": covered >= threshold,
        "verified_source_receipts": completed,
        "remaining_by_source": remaining,
        "verified_pilot_occurrences_outside_sealed_sources": sum(
            count for name, count in baseline.items() if name not in completed
        ),
    }


def coverage(args: argparse.Namespace) -> dict:
    pin = {"uri": args.selection_seal, "sha256": args.selection_seal_sha256}
    sources = [{"uri": uri, "sha256": verify_digest(digest)} for uri, digest in args.receipt]
    result = build_coverage(pin, sources, args.minimum_percent / 100)
    if args.output is not None:
        raw = stable_json(result)
        with args.output.open("xb") as stream:
            stream.write(raw)
        result = {**result, "coverage_report": {"uri": str(args.output), "sha256": sha256(raw)}}
    return result


def add_cli(commands) -> None:
    """Register the frozen-cluster coverage compiler."""
    parser = commands.add_parser("coverage", help="Count audited source receipts against a sealed cluster selection")
    parser.add_argument("--selection-seal", required=True)
    parser.add_argument("--selection-seal-sha256", required=True, type=verify_digest)
    parser.add_argument("--receipt", nargs=2, metavar=("URI", "SHA256"), action="append", default=[])
    parser.add_argument("--minimum-percent", type=Fraction, required=True)
    parser.add_argument("--output", type=Path)
    parser.set_defaults(handler=coverage)
