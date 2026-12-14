# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Convert audited provider manifests and bind them to a frozen Hero selection."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

from rigging.filesystem.buckets import filesystem_for

from experiments.datakit.scripts.hero_row_locations import original_rows
from experiments.datakit.scripts.hero_row_locations.nemotron_code.project import provider_snapshot
from experiments.datakit.scripts.hero_row_locations.nemotron_v21.uuid_index import (
    MIB,
    pinned_json,
    require,
    sha256,
    stable_json,
)
from experiments.datakit.store.provider_reconstruction import (
    ProviderTransform,
    ReconstructionRecipe,
    reconstruction_code_digests,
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


def hub_native_inventory(prior: dict, source: str) -> dict:
    """Use the same pinned Hub Parquet files used by the historical UUID audit."""
    require(prior["source"] == source, "Hub provider inventory belongs to another source")
    files = []
    for file in prior["files"]:
        pin = {"size": file["provider_size"], "sha256": file["provider_sha256"]}
        files.append(
            {
                **{
                    key: file[key]
                    for key in (
                        "index",
                        "uri",
                        "repository_path",
                        "provider_size",
                        "provider_git_blob",
                        "provider_sha256",
                        "provider_xet_hash",
                        "provisioned_uuid_column_bytes",
                    )
                },
                "rows": file["expected_provider_rows"],
                "pin": pin,
                "original_pin": pin,
                "max_bytes": file["provisioned_uuid_column_bytes"],
                **(
                    {"historical_marker_sha256": file["historical_marker_sha256"]}
                    if "historical_marker_sha256" in file
                    else {}
                ),
            }
        )
    require(sum(file["rows"] for file in files) == prior["provider_rows"], "Hub provider inventory has missing rows")
    return {
        "kind": "native-uuid",
        "provider_field": prior["provider_uuid_field"],
        "hub_provider": {"dataset": prior["dataset"], "provider_revision": prior["provider_revision"]},
        "provider_files": files,
    }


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


def compressed_inventory(prior: dict, source: str, expected_rows: int) -> dict:
    """Pin downloaded compressed records to the historical provider file list."""
    (entry,) = [item for item in prior["sources"] if item["source"] == source]
    (route,) = entry["routes"]
    artifact = route["historical_artifact"]
    files = sorted(route["file_pins"], key=lambda file: file["path"])
    require(
        route["historical_receipt_match"] is True
        and [file["path"] for file in files] == sorted(route["historical_receipt_file_paths"])
        and expected_rows > 0,
        "Original compressed files do not match the frozen download",
    )

    def bind_file(item: tuple[int, dict]) -> dict:
        index, file = item
        path = file["path"]
        digest = file["lfs_sha256"]
        uri = f"{artifact}/{path}"
        pin = provider_snapshot(*filesystem_for(uri))
        require(
            path.endswith((".json.gz", ".jsonl.gz", ".jsonl.zst"))
            and len(digest) == 64
            and pin["size"] == file["size"] > 0,
            "Compressed provider file differs from the pinned original",
        )
        return {
            "index": index,
            "uri": uri,
            "rows": None,
            "pin": pin,
            "origin": f"hf://datasets/{route['repo']}@{route['resolved_revision']}/{path}",
            "original_pin": {"sha256": digest, "size": file["size"]},
            "max_bytes": pin["size"],
        }

    with ThreadPoolExecutor(max_workers=16) as executor:
        provider_files = list(executor.map(bind_file, enumerate(files)))
    return {
        "kind": "canonical-content",
        "provider_input_artifact": artifact,
        "expected_provider_rows": expected_rows,
        "provider_files": provider_files,
    }


def prepare_provider(args: argparse.Namespace) -> None:
    prior = pinned_json(args.historical_manifest, args.historical_manifest_sha256, INVENTORY_CAP)
    if args.mode == "compressed-direct":
        inventory = compressed_inventory(prior, args.source, args.expected_provider_rows)
    else:
        adapters = {
            "native-uuid": native_inventory,
            "hub-native": hub_native_inventory,
            "canonical-content": canonical_inventory,
        }
        adapter = adapters[args.mode]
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
    normalized_inputs = outputs["counters"]["zephyr/records_in"]
    # A canonical replay can filter an original row before normalization.
    # Its audited file inventory pins the raw row count for each input.
    if "expected_provider_rows" in providers:
        rows_match = providers["expected_provider_rows"] == normalized_inputs and source[
            "normalization_input_paths"
        ] == [providers["provider_input_artifact"]]
        normalization = source["normalization_parameters"]
        kind = ProviderTransform.DIRECT
        providers["recipe"] = asdict(
            ReconstructionRecipe(
                kind,
                normalization["text_field"],
                normalization["id_field"],
                normalization["max_whitespace_run_chars"],
                *reconstruction_code_digests(kind),
            )
        )
    else:
        provider_rows = sum(file["rows"] for file in providers["provider_files"])
        rows_match = (
            normalized_inputs == provider_rows
            if providers["kind"] == "native-uuid"
            else 0 < normalized_inputs <= provider_rows
        )
    require(
        seal["complete_frozen_selection"]
        and seal["cluster_id"] == summary["target_cluster"]
        and rows_match
        and sum(selected["quality_counts"].values()) == selected["selected_occurrences"]
        and 0 < args.key_tasks <= len(selected["ledgers"])
        and 0 < args.scan_tasks <= len(providers["provider_files"]),
        "Provider rows, selected occurrence scope, or stage assignment differs from the frozen inventory",
    )
    if providers["kind"] == "native-uuid":
        field = providers["provider_field"]
        providers["normalized_field"] = "source_id" if field == source["normalization_parameters"]["id_field"] else field
    if args.native_uuid_filter is not None:
        require(providers["kind"] == "native-uuid", "A native UUID filter requires a native source")
        providers["native_uuid_filter"] = args.native_uuid_filter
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
    inventory.add_argument(
        "--mode", required=True, choices=("native-uuid", "hub-native", "canonical-content", "compressed-direct")
    )
    inventory.add_argument("--expected-provider-rows", type=int, default=0)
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
    bind.add_argument("--native-uuid-filter", choices=("bloom",))
    bind.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    action = prepare_provider if args.command == "inventory" else bind_selection
    action(args)


if __name__ == "__main__":
    main()
