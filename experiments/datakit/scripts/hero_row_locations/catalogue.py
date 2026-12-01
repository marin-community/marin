# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Verify a sealed locator catalogue or extend it with an audited CC Code index."""

import argparse
import hashlib
import json
from pathlib import Path

from rigging.filesystem.buckets import filesystem_for

MAX_CONTROL_BYTES = 1024**2
MAX_PLAN_BYTES = 128 * MAX_CONTROL_BYTES
SEAL_SCHEMA = "hero-cluster22-private-row-location-catalogue-seal-v2"
CATALOGUE_SCHEMA = "hero-cluster22-private-row-locations-v2"
CC_CODE = "nemotron_cc_code_v1/all"
CATALOGUE_NAME = "row-location-catalogue.json"


def verify_digest(value: str) -> str:
    """Accept a full SHA-256 hex digest as a CLI argument."""
    if len(value) != 64 or any(char not in "0123456789abcdef" for char in value):
        raise argparse.ArgumentTypeError("Expected a lowercase SHA-256 hex digest")
    return value


def read_pinned_bytes(uri: str, sha256: str, *, limit: int) -> bytes:
    """Read a bounded object and verify its immutable byte pin."""
    fs, path = filesystem_for(uri)
    with fs.open(path, "rb") as stream:
        raw = stream.read(limit + 1)
    if len(raw) > limit:
        raise ValueError(f"Unexpected control object size at {uri}")
    if hashlib.sha256(raw).hexdigest() != sha256:
        raise ValueError(f"SHA-256 mismatch at {uri}")
    return raw


def read_pinned_json(uri: str, sha256: str, *, size: int | None = None, limit: int = MAX_CONTROL_BYTES) -> dict:
    """Load a bounded, digest-pinned JSON object."""
    raw = read_pinned_bytes(uri, sha256, limit=limit)
    if size is not None and len(raw) != size:
        raise ValueError(f"Unexpected control object size at {uri}")
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object at {uri}")
    return data


def check_coverage(catalogue: dict) -> None:
    """Reconcile the catalogue's declared occurrence and source coverage."""
    coverage = catalogue["coverage"]
    gaps = catalogue["remaining_gaps"]
    if (
        coverage["remaining_sources"] != len(gaps)
        or coverage["remaining_selected_occurrences"] != sum(gap["selected_occurrences"] for gap in gaps.values())
        or coverage["verified_selected_occurrences"] + coverage["remaining_selected_occurrences"]
        != coverage["total_selected_occurrences"]
        or coverage["verified_sources"] + len(gaps) != coverage["total_sources"]
        or coverage["verified_sources"] + coverage["partial_sources"] != coverage["sources_with_verified_locators"]
    ):
        raise ValueError("Catalogue occurrence or source coverage does not reconcile")


def read_catalogue(seal_uri: str, seal_sha256: str, *, mirror: str | None = None) -> tuple[dict, dict]:
    """Reconcile a catalogue with the seal that binds its bytes."""
    seal = read_pinned_json(seal_uri, seal_sha256)
    pin = seal["catalogue"]
    catalogue = read_pinned_json(mirror or pin["uri"], pin["sha256"], size=pin["size"])
    if (
        seal["schema"] != SEAL_SCHEMA
        or catalogue["schema"] != CATALOGUE_SCHEMA
        or seal["cluster"] != catalogue["target_cluster"]
        or seal["coverage"] != catalogue["coverage"]
        or seal["previous_seal"] != catalogue["previous_row_location_seal"]
        or any(catalogue["prior_locator_sources"].get(k) != v for k, v in seal["new_source_indexes"].items())
    ):
        raise ValueError("Catalogue differs from its completion seal")
    check_coverage(catalogue)
    return seal, catalogue


def audited_cc_code(
    *,
    index_pin: dict,
    audit_pin: dict,
    projection_pin: dict,
    plan_sha256: str,
    expected_count: int,
) -> dict:
    """Bind the locator index to the independent audit and frozen projection."""
    index = read_pinned_json(index_pin["uri"], index_pin["sha256"])
    audit = read_pinned_json(audit_pin["uri"], audit_pin["sha256"])
    projection = read_pinned_json(projection_pin["uri"], projection_pin["sha256"])
    files = index["completed_provider_files"]
    if (
        not index["complete_index"]
        or not index["complete_source_locators"]
        or index["partial_provider_files"] != 0
        or index["documents_without_selected_main_row"] != 0
        or index["proof_type"] != "retained_provider_uuid"
        or index["plan_sha256"] != plan_sha256
        or index["source_sha256"] != index["binding"]["source_sha256"]
        or not projection["complete_provider_projections"]
        or not files == projection["files"] == projection["expected_files"] == audit["provider_files"]
        or files != len(set(projection["file_completions"]))
        or projection["source_manifest_sha256"] != index["binding"]["source_manifest_sha256"]
        or not projection["binding_sha256"] == index["uuid_binding_sha256"] == audit["binding_sha256"]
        or not audit["every_source_coordinate_and_main_flag_independently_checked"]
        or not audit["deterministic_primary_and_all_alternatives_checked"]
        or audit["index_completion_sha256"] != index_pin["sha256"]
        or audit["projection_completion_sha256"] != projection_pin["sha256"]
        or audit["index_sha256"] != index["index_sha256"]
        or audit["source_sha256"] != index["source_sha256"]
        or audit["plan_sha256"] != plan_sha256
        or audit["distinct_documents"] != expected_count
        or audit["main_physical_rows"] != expected_count
        or audit["physical_locations"] != expected_count
        or audit["alternate_locations"] != 0
        or projection["matching_provider_rows"] != expected_count
        or index["summary"]["distinct_documents"] != expected_count
        or index["summary"]["distinct_locations"] != expected_count
        or index["summary"]["alternate_locations"] != 0
    ):
        raise ValueError("CC Code audit, projection, and index do not describe the same complete selected rows")

    manifest_sha = index["binding"]["source_manifest_sha256"]
    raw_catalogue = read_pinned_bytes(index["source_catalog"], audit["index_catalog_sha256"], limit=MAX_CONTROL_BYTES)
    manifest = json.loads(raw_catalogue)[manifest_sha]
    if len(manifest["files"]) != files or manifest["offset_namespace"] != "source_manifest":
        raise ValueError("CC Code locator catalogue has a different provider inventory")
    return {
        "source": CC_CODE,
        "source_sha256": index["source_sha256"],
        "plan_sha256": plan_sha256,
        "provider_files": files,
        "selected_occurrences": expected_count,
        "physical_witnesses": expected_count,
        "alternate_physical_witnesses": 0,
        "complete_source_locators": True,
        "independent_check": "complete_native_locator_coordinate_audit",
        "marker": index_pin["uri"],
        "marker_sha256": index_pin["sha256"],
        "locator_index": {"path": index["index"], "sha256": index["index_sha256"], "size": index["index_bytes"]},
        "source_catalog": {
            "path": index["source_catalog"],
            "sha256": audit["index_catalog_sha256"],
            "size": len(raw_catalogue),
        },
        "source_manifest_sha256": manifest_sha,
        "projection_completion": projection_pin,
        "independent_audit": audit_pin,
    }


def verify(args: argparse.Namespace) -> dict:
    """Report sealed coverage and optionally reread the CC Code audit chain."""
    _, catalogue = read_catalogue(args.seal, args.sha256, mirror=args.catalogue_mirror)
    result = {
        "cluster": catalogue["target_cluster"],
        "coverage": catalogue["coverage"],
        "remaining_gaps": catalogue["remaining_gaps"],
    }
    if args.cc_audit:
        entry = catalogue["prior_locator_sources"][CC_CODE]
        verified = audited_cc_code(
            index_pin={"uri": entry["marker"], "sha256": entry["marker_sha256"]},
            audit_pin=entry["independent_audit"],
            projection_pin=entry["projection_completion"],
            plan_sha256=catalogue["frozen_plan"]["semantic_sha256"],
            expected_count=entry["selected_occurrences"],
        )
        if verified != entry:
            raise ValueError("The audited CC Code source entry differs from the sealed catalogue")
        result["cc_code_audit_verified"] = True
    return result


def extend_cc_code(args: argparse.Namespace) -> dict:
    """Write a successor catalogue and seal into a new local directory."""
    _, catalogue = read_catalogue(args.seal, args.sha256, mirror=args.catalogue_mirror)
    gaps = catalogue["remaining_gaps"]
    coverage = catalogue["coverage"]
    count = gaps[CC_CODE]["selected_occurrences"]
    verified = audited_cc_code(
        index_pin={"uri": args.index, "sha256": args.index_sha256},
        audit_pin={"uri": args.audit, "sha256": args.audit_sha256},
        projection_pin={"uri": args.projection, "sha256": args.projection_sha256},
        plan_sha256=catalogue["frozen_plan"]["semantic_sha256"],
        expected_count=count,
    )
    frozen_pin = catalogue["frozen_plan"]
    frozen = read_pinned_json(args.frozen_plan, frozen_pin["sha256"], limit=MAX_PLAN_BYTES)
    (source,) = (entry for entry in frozen["sources"] if entry["marin_source"] == CC_CODE)
    if (
        source["manifest_sha256"] != verified["source_sha256"]
        or source["selected_occurrences"] != count
        or len(source["provider_paths"]) != verified["provider_files"]
        or CC_CODE in catalogue["prior_locator_sources"]
    ):
        raise ValueError("The receipt does not describe the frozen CC Code source")

    predecessor = {"uri": args.seal, "sha256": args.sha256}
    catalogue["previous_row_location_seal"] = predecessor
    catalogue["prior_locator_sources"][CC_CODE] = verified
    del gaps[CC_CODE]
    coverage["verified_selected_occurrences"] += count
    coverage["remaining_selected_occurrences"] -= count
    coverage["verified_sources"] += 1
    coverage["sources_with_verified_locators"] += 1
    coverage["remaining_sources"] -= 1
    check_coverage(catalogue)

    raw = (json.dumps(catalogue, sort_keys=True, indent=2) + "\n").encode()
    output = args.output.resolve()
    output.mkdir()
    pin = {
        "uri": str(output / CATALOGUE_NAME),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "size": len(raw),
    }
    marker = {
        "schema": SEAL_SCHEMA,
        "cluster": catalogue["target_cluster"],
        "catalogue": pin,
        "previous_seal": predecessor,
        "coverage": coverage,
        "new_source_indexes": {CC_CODE: verified},
    }
    (output / CATALOGUE_NAME).write_bytes(raw)
    marker_raw = (json.dumps(marker, sort_keys=True, indent=2) + "\n").encode()
    (output / "_complete.json").write_bytes(marker_raw)
    return {
        "seal": str(output / "_complete.json"),
        "sha256": hashlib.sha256(marker_raw).hexdigest(),
        "coverage": coverage,
    }


def add_cli(commands) -> None:
    """Register read-only verification and local catalogue construction."""
    check = commands.add_parser("verify", help="Read back a pinned catalogue and reconcile its coverage")
    extend = commands.add_parser("extend-cc-code", help="Build a local successor catalogue from an audited CC Code run")
    for command in (check, extend):
        command.add_argument("--seal", required=True, help="Path or URI of the existing _complete.json")
        command.add_argument("--sha256", required=True, type=verify_digest, help="Expected SHA-256 of the seal")
        command.add_argument("--catalogue-mirror", help="Local copy of the catalogue bytes referenced by the seal")
    check.add_argument("--cc-audit", action="store_true", help="Reread the pinned CC Code projection, index, and audit")
    check.set_defaults(handler=verify)
    for pin in ("projection", "index", "audit"):
        extend.add_argument(f"--{pin}", required=True, help=f"Path or URI of the completed {pin} marker")
        extend.add_argument(f"--{pin}-sha256", required=True, type=verify_digest)
    extend.add_argument("--frozen-plan", required=True, help="Path or URI of the seal's digest-pinned frozen plan")
    extend.add_argument("--output", required=True, type=Path, help="New local directory for catalogue and seal")
    extend.set_defaults(handler=extend_cc_code)
