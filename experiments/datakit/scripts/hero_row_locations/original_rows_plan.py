# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Convert audited provider manifests and bind them to a frozen Hero selection."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from experiments.datakit.scripts.hero_row_locations import original_rows
from experiments.datakit.scripts.hero_row_locations.nemotron_v21.uuid_index import (
    MIB,
    pinned_json,
    require,
    sha256,
    stable_json,
)

INVENTORY_CAP = 48 * MIB
PROVIDER_SCHEMA = "hero-original-row-provider-inventory-v1"


def write_json(path: Path, value: dict) -> None:
    raw = stable_json(value)
    with path.open("xb") as stream:
        stream.write(raw)
    print(f"{path}: {sha256(raw)}")


def native_inventory(prior: dict, source: str) -> dict:
    """Import the metadata from an audited native UUID source inventory."""
    require(prior["source"] == source, "Native provider inventory belongs to another source")
    files = [
        {
            "index": entry["index"],
            "uri": entry["historical_provider_path"],
            "rows": entry["expected_provider_rows"],
            "pin": entry["historical_provider_snapshot"],
            "historical_marker_sha256": entry["historical_marker_sha256"],
            "origin": entry["uri"],
            "original_pin": {"sha256": entry["provider_sha256"], "size": entry["provider_size"]},
            "max_bytes": max(96 * MIB, 2 * entry["provisioned_uuid_column_bytes"]),
        }
        for entry in prior["files"]
    ]
    require(sum(file["rows"] for file in files) == prior["provider_rows"], "Native provider inventory has missing rows")
    return {"kind": "native-uuid", "provider_field": prior["provider_uuid_field"], "provider_files": files}


def canonical_inventory(prior: dict, source: str) -> dict:
    """Read pre-existing original-file scan receipts to pin text replay inputs."""
    (entry,) = [item for item in prior["sources"] if item["source"]["marin_source"] == source]
    original = entry["source"]
    paths = original["provider_paths"]
    require(len(entry["files"]) == len(paths) > 0, "Historical canonical path inventory is incomplete")

    def read_file(spec: dict) -> dict:
        index = spec["index"]
        marker = f"{entry['archive_root']}/candidates/file={index:06d}/_complete.json"
        digest = spec["archive_marker_sha256"]
        report = pinned_json(marker, digest)
        uri = paths[index]
        require(
            report["complete"]
            and report["scope"] == "provider_file_candidates"
            and report["binding"]
            == {
                "source_sha256": original["manifest_sha256"],
                "file_index": index,
                "provider_path": uri,
                "index_sha256": entry["index"]["index_sha256"],
            }
            and uri.endswith("/" + spec["hf"]["path"]),
            "Historical canonical receipt belongs to another original file",
        )
        return {
            "index": index,
            "uri": uri,
            "rows": report["raw_rows"],
            "pin": report["provider_snapshot"],
            "historical_marker_sha256": digest,
            "origin": spec["original_uri"],
            "original_pin": spec["original_pin"],
            "max_bytes": report["provider_snapshot"]["size"] + MIB,
        }

    with ThreadPoolExecutor(max_workers=16) as executor:
        files = list(executor.map(read_file, entry["files"]))
    return {"kind": "canonical-content", "recipe": original["recipe"], "provider_files": files}


def prepare_provider(args: argparse.Namespace) -> None:
    prior = pinned_json(args.historical_manifest, args.historical_manifest_sha256, INVENTORY_CAP)
    adapter = native_inventory if args.mode == "native-uuid" else canonical_inventory
    inventory = adapter(prior, args.source)
    files = inventory["provider_files"]
    require(
        [file["index"] for file in files] == list(range(len(files)))
        and len({file["uri"] for file in files}) == len(files) > 0
        and all(file["pin"]["size"] == file["original_pin"]["size"] > 0 for file in files),
        "Original provider inventory omits, repeats, or changes a pinned file",
    )
    write_json(
        args.out,
        {
            **inventory,
            "schema": PROVIDER_SCHEMA,
            "source": args.source,
            "historical_manifest_sha256": args.historical_manifest_sha256,
        },
    )


def bind_selection(args: argparse.Namespace) -> None:
    providers = pinned_json(args.providers, args.providers_sha256, INVENTORY_CAP)
    require(providers.pop("schema") == PROVIDER_SCHEMA, "Invalid original-file inventory")
    source_name = providers["source"]
    selection_dir = args.selection_dir
    seal = pinned_json(selection_dir / "_complete.json", args.selection_seal_sha256)
    summary_ref = seal["objects"]["selection-summary.json"]
    summary = pinned_json(selection_dir / "selection-summary.json", summary_ref["sha256"], 32 * MIB)
    config_ref = seal["objects"]["selection-inputs.json"]
    config = pinned_json(selection_dir / "selection-inputs.json", config_ref["sha256"])
    full_inventory = pinned_json(
        selection_dir / "inventory-v6.json", config["selection_inventory_byte_sha256"], INVENTORY_CAP
    )
    (source,) = [entry for entry in full_inventory["sources"] if entry["marin_source"] == source_name]
    selected = summary["sources"][source_name]
    outputs = source["normalized_outputs"]
    require(
        seal["complete_frozen_selection"]
        and seal["cluster_id"] == summary["target_cluster"]
        and outputs["counters"]["zephyr/records_in"] == sum(file["rows"] for file in providers["provider_files"])
        and sum(selected["quality_counts"].values()) == selected["selected_occurrences"]
        and 0 < args.key_tasks <= len(selected["ledgers"])
        and 0 < args.scan_tasks <= len(providers["provider_files"]),
        "Provider rows, selected occurrence scope, or stage assignment differs from the frozen inventory",
    )
    if providers["kind"] == "native-uuid":
        field = providers["provider_field"]
        providers["normalized_field"] = "source_id" if field == source["normalization_parameters"]["id_field"] else field
    write_json(
        args.out,
        {
            **providers,
            **selected,
            "schema": original_rows.PLAN_SCHEMA,
            "selection_seal": {
                "uri": summary_ref["uri"].rsplit("/", 1)[0] + "/_complete.json",
                "sha256": args.selection_seal_sha256,
            },
            "selection_summary": {"uri": summary_ref["uri"], "sha256": summary_ref["sha256"]},
            "target_cluster": seal["cluster_id"],
            "normalized_main_output_dir": outputs["main_output_dir"],
            "normalized_duplicate_output_dir": outputs["dup_output_dir"],
            "legacy_config_sha256": sha256(args.legacy_config.read_bytes()),
            "worker_sha256": sha256(Path(original_rows.__file__).read_bytes()),
            "output_root": args.output_root,
            "key_tasks": args.key_tasks,
            "scan_tasks": args.scan_tasks,
        },
    )


def main() -> None:
    """Generate the reusable original-file inventory or bind it to one cluster."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    inventory = commands.add_parser("inventory")
    inventory.add_argument("--source", required=True)
    inventory.add_argument("--mode", required=True, choices=("native-uuid", "canonical-content"))
    inventory.add_argument("--historical-manifest", required=True)
    inventory.add_argument("--historical-manifest-sha256", required=True)
    inventory.add_argument("--out", type=Path, required=True)
    bind = commands.add_parser("bind")
    bind.add_argument("--providers", required=True)
    bind.add_argument("--providers-sha256", required=True)
    bind.add_argument("--selection-dir", type=Path, required=True)
    bind.add_argument("--selection-seal-sha256", required=True)
    bind.add_argument("--legacy-config", type=Path, required=True)
    bind.add_argument("--output-root", required=True)
    bind.add_argument("--key-tasks", type=int, required=True)
    bind.add_argument("--scan-tasks", type=int, required=True)
    bind.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    action = prepare_provider if args.command == "inventory" else bind_selection
    action(args)


if __name__ == "__main__":
    main()
