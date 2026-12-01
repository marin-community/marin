# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Prepare a direct Nemotron row-location run from frozen selection and provider receipts."""

import argparse
import json
import re
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath

from rigging.filesystem import cluster_config

from experiments.datakit.scripts.hero_row_locations.catalogue import CATALOGUE_SCHEMA, audited_cc_code
from experiments.datakit.scripts.hero_row_locations.nemotron_code.canary import historical_index_coordinates
from experiments.datakit.scripts.hero_row_locations.nemotron_code.preflight import check
from experiments.datakit.scripts.hero_row_locations.nemotron_code.project import (
    PROVIDER_LAYOUTS,
    load_inputs,
    provider_inventory_identity,
)
from experiments.datakit.scripts.hero_row_locations.nemotron_v21.uuid_index import (
    MAX_LEDGER_CAP,
    MIB,
    download,
    pinned_json,
    read_bytes,
    require,
    sha256,
    stable_json,
)

HISTORICAL_KEYS = ("plan", "source_completion", "native_index", "catalogue")


def write_pin(path: Path, value: dict) -> dict[str, str]:
    raw = stable_json(value)
    if not path.exists():
        with path.open("xb") as stream:
            stream.write(raw)
    require(path.read_bytes() == raw, f"Existing preparation differs at {path}")
    return {"path": str(path), "sha256": sha256(raw)}


def prior_file(task: tuple) -> dict:
    root, source_sha, index_sha, index, path, catalogue = task
    marker = f"{root}/candidates/file={index:06d}/_complete.json"
    raw = read_bytes(marker, MIB)
    receipt = json.loads(raw)
    expected = {
        "source_sha256": source_sha,
        "index_sha256": index_sha,
        "file_index": index,
        "provider_path": path,
    }
    require(
        receipt["complete"] is True
        and receipt["scope"] == "provider_file_candidates"
        and receipt["binding"] == expected
        and receipt["raw_rows"] == catalogue["num_rows"] > 0,
        f"Historical provider checkpoint mismatch for {path}",
    )
    return {
        "file_index": index,
        "path": path,
        "provider_snapshot": receipt["provider_snapshot"],
        "raw_rows": receipt["raw_rows"],
        "historical_marker": marker,
        "historical_marker_sha256": sha256(raw),
    }


def index_file_evidence(history, native, file_index):
    """Derive the prior file's witness count from the complete pinned locator index."""
    manifest = native["binding"]["source_manifest_sha256"]
    with tempfile.TemporaryDirectory(prefix="nemotron-prior-locators-") as directory:
        path = Path(directory) / "source-locators.sqlite"
        download(native["index"], path, native["index_bytes"], native["index_sha256"], 256 * MIB)
        matches = sum(
            1 for row in historical_index_coordinates(path, file_index, manifest, native["uuid_binding_sha256"])
        )
    require(matches > 0, "Historical locator index has no witnesses for the canary file")
    ref = history["native_index"]
    return {
        "marker_uri": ref["uri"],
        "marker_sha256": ref["sha256"],
        "source_manifest_sha256": manifest,
        "matching_provider_rows": matches,
    }


def validate_prior_completion(prior, native, source, history):
    """Reconcile a prior metadata completion with its audited locator index."""
    if prior.get("schema") == CATALOGUE_SCHEMA:
        entry = prior["prior_locator_sources"][source["marin_source"]]
        verified = audited_cc_code(
            index_pin=history["native_index"],
            audit_pin=entry["independent_audit"],
            projection_pin=entry["projection_completion"],
            plan_sha256=prior["frozen_plan"]["semantic_sha256"],
            expected_count=source["selected_occurrences"],
        )
        require(
            entry == verified
            and verified["source"] == source["marin_source"]
            and verified["source_sha256"] == source["manifest_sha256"]
            and verified["provider_files"] == len(source["provider_paths"])
            and history["catalogue"]
            == {"uri": verified["source_catalog"]["path"], "sha256": verified["source_catalog"]["sha256"]},
            "Sealed historical catalogue differs from the provider recipe",
        )
        return
    expected_native = native["binding"]
    require(
        prior["complete_source"] is True
        and prior["source"] == source["marin_source"]
        and prior["source_sha256"] == source["manifest_sha256"] == native["source_sha256"]
        and prior["missing_source_rows"] == native["documents_without_selected_main_row"] == 0
        and prior["source_index_completion"] == history["native_index"]["uri"]
        and prior["source_catalog"] == history["catalogue"]["uri"]
        and prior["run_binding"]["source_index_sha256"] == native["index_sha256"]
        and prior["run_binding"]["source_manifest_sha256"] == expected_native["source_manifest_sha256"]
        and prior["selected_index_sha256"] == native["selected_index_sha256"]
        and prior["selected_occurrences"] == native["summary"]["distinct_documents"]
        and native["complete_index"] is True
        and native["complete_source_locators"] is True
        and native["completed_provider_files"] == len(source["provider_paths"]),
        "Historical native source receipt differs from reconstruction and final locator evidence",
    )


def canary_scope(selection, count, source, cluster):
    """Pin evenly spaced selection ledgers for a canary of an audited provider recipe."""
    ledgers = selection["ledgers"]
    require(0 < count <= len(ledgers), "Canary ledger count exceeds the frozen source")
    indices = [index * len(ledgers) // count for index in range(count)]
    quality = Counter()
    pins = []
    for index in indices:
        ledger = ledgers[index]
        uri = ledger.removesuffix("metadata.parquet") + "_complete.json"
        raw = read_bytes(uri, MIB)
        report = json.loads(raw)
        require(
            report["manifest"]["marin_source"] == source
            and report["target_cluster"] == cluster
            and report["output"] == ledger
            and report["selected_occurrences"] == sum(report["quality_counts"].values()) > 0,
            f"Canary ledger differs from the frozen source: {ledger}",
        )
        quality.update(report["quality_counts"])
        pins.append(sha256(raw))
    return {
        "ledger_indices": indices,
        "ledger_marker_sha256": pins,
        "selected_occurrences": sum(quality.values()),
        "quality_counts": dict(quality),
    }


def prepare(args: argparse.Namespace) -> dict:
    history = pinned_json(args.history, args.history_sha256)
    require(
        set(HISTORICAL_KEYS) <= history.keys() <= {*HISTORICAL_KEYS, "file_receipt"},
        "Incomplete or unexpected historical reference set",
    )
    historical = {
        key: pinned_json(history[key]["uri"], history[key]["sha256"], 128 * MIB if key == "plan" else 4 * MIB)
        for key in HISTORICAL_KEYS
    }
    plan, prior, native, catalogue = (historical[key] for key in HISTORICAL_KEYS)
    (source,) = [item for item in plan["sources"] if item["marin_source"] == args.source]
    validate_prior_completion(prior, native, source, history)
    expected_native = native["binding"]
    manifest = catalogue[expected_native["source_manifest_sha256"]]
    provider_uuid = PROVIDER_LAYOUTS[args.source].uuid_field
    order = list(zip(source["provider_paths"], manifest["files"], strict=True))
    index_sha = expected_native["selected_index_sha256"]
    tasks = (
        (plan["source_roots"][args.source], source["manifest_sha256"], index_sha, i, path, item)
        for i, (path, item) in enumerate(order)
    )
    with ThreadPoolExecutor(max_workers=8) as pool:
        files = list(pool.map(prior_file, tasks))
    old_ref = history.get("file_receipt")
    old_file = pinned_json(old_ref["uri"], old_ref["sha256"]) if old_ref else None
    chosen = old_file["file_index"] if old_file else 0
    file_pin = files[chosen]
    recipe = source["recipe"]
    require(recipe["transform"] == "direct", "Expected the original direct normalization recipe")
    if old_file:
        old_text = old_file["original_text_verification"]
        old_scan = old_file["old_file_scan_binding"]
        require(
            all(old_file[key] == value for key, value in expected_native.items())
            and old_file["complete_provider_file"] is True
            and old_file["proof_type"] == "retained_provider_uuid"
            and old_file["provider_path"] == manifest["files"][chosen]["path"]
            and old_file["provider_uuid_field"] == provider_uuid
            and old_file["provider_rows"] == file_pin["raw_rows"]
            and int(old_file["provider_snapshot"]["size"]) == int(file_pin["provider_snapshot"]["size"])
            and old_scan["provider_path"] == file_pin["path"]
            and old_scan["index_sha256"] == index_sha
            and old_scan["file_index"] == chosen
            and old_scan["source_sha256"] == source["manifest_sha256"]
            and old_text["complete_file_text_check"] is True
            and old_text["matching_physical_witnesses"] == old_file["matching_provider_rows"] > 0
            and old_text["native_sha256"] == old_file["matches_sha256"]
            and old_text["normalization_sha256"] == recipe["normalization_sha256"]
            and old_text["transform_sha256"] == recipe["transform_sha256"],
            "Historical canary proof differs from the frozen raw object or recipe",
        )
        historical_evidence = {"historical_native_receipt": old_file}
    else:
        historical_evidence = {"historical_index_receipt": index_file_evidence(history, native, chosen)}

    seal = pinned_json(args.selection_dir / "_complete.json", args.selection_sha256)
    require(seal["complete_frozen_selection"] is True, "Expected a sealed selection")
    refs = seal["objects"]
    summary = pinned_json(
        args.selection_dir / "selection-summary.json", refs["selection-summary.json"]["sha256"], 32 * MIB
    )
    inputs = pinned_json(args.selection_dir / "selection-inputs.json", refs["selection-inputs.json"]["sha256"])
    inventory = pinned_json(
        args.selection_dir / "inventory-v6.json", inputs["selection_inventory_byte_sha256"], 64 * MIB
    )
    cluster = seal["cluster_id"]
    selection = summary["sources"][args.source]
    (normalized,) = [item for item in inventory["sources"] if item["marin_source"] == args.source]
    normalization = normalized["normalized_outputs"]
    norm_recipe = normalized["normalization_parameters"]
    relative = norm_recipe["relative_input_path"]
    require(
        summary["complete_cluster"] is True
        and summary["target_cluster"] == cluster
        and summary["selected_occurrences"] == seal["selected_occurrences"]
        and norm_recipe["dedup_mode"] == "exact"
        and norm_recipe["text_field"] == recipe["text_field"]
        and norm_recipe["id_field"] == recipe["id_field"]
        and norm_recipe["max_whitespace_run_chars"] == recipe["max_whitespace_run_chars"]
        and normalization["counters"]["zephyr/records_in"] == sum(item["raw_rows"] for item in files),
        "Selection normalization recipe or original row total differs",
    )
    root = normalized["normalized_artifact"]
    artifact_uri = f"{root}/.artifact.json"
    executor_uri = f"{root}/.executor_info"
    artifact, executor = (read_bytes(uri, MIB) for uri in (artifact_uri, executor_uri))
    require(
        json.loads(artifact) == normalization and json.loads(executor)["config"] == norm_recipe,
        "Live normalization artifact differs from frozen output and recipe",
    )

    raw_path = file_pin["path"]
    relative_path = f"{relative}/{PurePosixPath(raw_path).name}"
    require(raw_path.endswith("/" + relative_path), "Historical provider and normalization input paths differ")
    raw_root = raw_path.removesuffix("/" + relative_path)
    provenance_uri = f"{raw_root}/provenance.json"
    route = cluster_config.load_cluster_config_from_dirs(args.legacy_config.stem, [args.legacy_config.parent.resolve()])
    require(
        route.region_buckets["na"].name == "marin-na"
        and route.region_buckets["na"].store == cluster_config.StoreType.R2,
        "Original provider route does not identify the historical R2 bucket",
    )
    legacy_dir = str(args.legacy_config.parent.resolve())
    if legacy_dir not in cluster_config.MARIN_CLUSTER_CONFIG_DIRS:
        cluster_config.MARIN_CLUSTER_CONFIG_DIRS = (*cluster_config.MARIN_CLUSTER_CONFIG_DIRS, legacy_dir)
        cluster_config.reset_data_config_cache()
    legacy_sha = sha256(args.legacy_config.read_bytes())
    with cluster_config.use_data_config(route):
        provenance_raw = read_bytes(provenance_uri, MIB)
    provenance = json.loads(provenance_raw)
    source_ref = manifest["source_ref"]
    downloaded_revision, manifest_revision = provenance["version"], source_ref["revision"]
    shorter_revision = (
        re.fullmatch(r"[0-9a-f]{7,39}", downloaded_revision)
        and re.fullmatch(r"[0-9a-f]{40}", manifest_revision)
        and manifest_revision.startswith(downloaded_revision)
        and any(
            ref["dataset"] == provenance["dataset"] and ref["revision"] == downloaded_revision
            for ref in source["provider_references"]
        )
    )
    require(
        provenance["dataset"] == source_ref["dataset"]
        and (downloaded_revision == manifest_revision or shorter_revision),
        "Downloader did not pin the historical provider revision",
    )
    hf_root = f"hf://datasets/{source_ref['dataset']}@{source_ref['revision']}/"
    require(
        all(
            path.startswith(raw_root + "/") and item["path"] == hf_root + path.removeprefix(raw_root + "/")
            for path, item in order
        ),
        "Physical provider file order differs from historical Hugging Face provenance",
    )

    args.out.mkdir(parents=True, exist_ok=True)
    provider_inventory = args.out / "provider-inventory.json"
    inventory_data = {
        "source": args.source,
        "target_cluster": cluster,
        "status": "historical_pins_verified",
        "historical_selected_index_sha256": index_sha,
        "provider_uuid_field": provider_uuid,
        "provider_total_object_bytes": sum(int(item["provider_snapshot"]["size"]) for item in files),
        "provider_total_rows": sum(item["raw_rows"] for item in files),
        "download_receipt_uri": provenance_uri,
        "download_receipt_sha256": sha256(provenance_raw),
        "files": files,
    }
    inventory_pin = write_pin(provider_inventory, inventory_data)
    check_files, route = load_inputs(provider_inventory, inventory_pin["sha256"], args.legacy_config, legacy_sha)
    with ThreadPoolExecutor(max_workers=6) as pool:
        reports = list(pool.map(lambda item: check(item, route), check_files))
    seal_uri = refs["selection-summary.json"]["uri"].rsplit("/", 1)[0] + "/_complete.json"
    pinned_json(seal_uri, args.selection_sha256)
    scope = {}
    if args.canary_ledgers is not None:
        scope["canary_selection"] = canary_scope(selection, args.canary_ledgers, args.source, cluster)
    if args.selection_ledger_cap_bytes is not None:
        require(0 < args.selection_ledger_cap_bytes <= MAX_LEDGER_CAP, "Invalid selected ledger byte cap")
        scope["selection_ledger_cap_bytes"] = args.selection_ledger_cap_bytes
    config = write_pin(
        args.out / "worker-config.json",
        {
            "source": args.source,
            "target_cluster": cluster,
            "selection_seal_sha256": args.selection_sha256,
            "selection_seal_uri": seal_uri,
            "recipe": recipe,
            "uuid_field": args.normalized_uuid_field or provider_uuid,
            "provider_uuid_field": provider_uuid,
            "provider_inventory_sha256": inventory_pin["sha256"],
            "provider_inventory_identity": provider_inventory_identity(inventory_data),
            "provider_uri": file_pin["path"],
            "provider_file_index": chosen,
            "provider_snapshot": file_pin["provider_snapshot"],
            "original_provider_hf_path": manifest["files"][chosen]["path"],
            "provider_rows": file_pin["raw_rows"],
            "download_receipt_uri": provenance_uri,
            "download_receipt_sha256": sha256(provenance_raw),
            "legacy_route_sha256": legacy_sha,
            "normalized_source": {
                "source": args.source,
                "target_cluster": cluster,
                "normalized_main_output_dir": normalization["main_output_dir"],
                "normalized_duplicate_output_dir": normalization["dup_output_dir"],
            },
            "normalization_records": [
                {"uri": artifact_uri, "sha256": sha256(artifact)},
                {"uri": executor_uri, "sha256": sha256(executor)},
            ],
            "duplicate_rows": normalization["counters"].get("normalize/duplicate_records_out", 0),
            "selected_ledgers": len(selection["ledgers"]),
            "selected_occurrences": selection["selected_occurrences"],
            "selected_quality_counts": selection["quality_counts"],
            **scope,
            **historical_evidence,
        },
    )
    preflight = write_pin(
        args.out / "provider-preflight.json",
        {
            "source": args.source,
            "target_cluster": cluster,
            "provider_files": len(reports),
            "provider_rows": sum(item["provider_rows"] for item in reports),
            "projected_uuid_bytes": sum(item["projected_uuid_bytes"] for item in reports),
            "footer_bytes": sum(item["footer_bytes"] for item in reports),
            "inventory_sha256": inventory_pin["sha256"],
            "canary_config_sha256": config["sha256"],
            "legacy_route_sha256": legacy_sha,
            "history": history,
            "files": reports,
        },
    )
    return {"inventory": inventory_pin, "canary": config, "preflight": preflight}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.add_argument("--history", required=True)
    parser.add_argument("--history-sha256", required=True)
    parser.add_argument("--selection-dir", type=Path, required=True)
    parser.add_argument("--selection-sha256", required=True)
    parser.add_argument("--legacy-config", type=Path, required=True)
    parser.add_argument("--normalized-uuid-field")
    parser.add_argument("--canary-ledgers", type=int, help="Pin a representative subset of the frozen source ledgers")
    parser.add_argument("--selection-ledger-cap-bytes", type=int, help="Pin a verified allowance for larger ledgers")
    parser.add_argument("--out", type=Path, required=True)
    print(json.dumps(prepare(parser.parse_args()), sort_keys=True))


if __name__ == "__main__":
    main()
