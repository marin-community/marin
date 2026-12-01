# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Compare canonical text and retained UUID locations in one original Nemotron Code file."""

import argparse
import json
import logging
import re
import sqlite3
import tempfile
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from uuid import UUID

import pyarrow as pa
import pyarrow.parquet as pq
from rigging.filesystem import cluster_config
from rigging.filesystem.buckets import filesystem_for

from experiments.datakit.scripts.hero_row_locations.nemotron_code.identity import DEFAULT_UUID_FIELD
from experiments.datakit.scripts.hero_row_locations.nemotron_code.project import PROVIDER_LAYOUTS
from experiments.datakit.scripts.hero_row_locations.nemotron_v21.uuid_index import (
    GIB,
    LEDGER_CAP,
    MIB,
    download,
    pinned_json,
    publish_marker,
    read_bytes,
    require,
    selected_ledger,
    sha256,
    transfer,
    upload_content,
)
from experiments.datakit.store.normalized_provider_uuids import (
    NATIVE_UUID_LOCATOR_SCHEMA,
    read_normalized_provider_uuids,
)
from experiments.datakit.store.provider_reconstruction import (
    ProviderTransform,
    ReconstructionRecipe,
    provider_normalizer,
)

LOG = logging.getLogger(__name__)
CANARY_SCHEMA = "hero-nemotron-code-provider-canary-v1"
ORIGINAL_CAP = 16 * GIB
INPUT_CAP = 32 * GIB
OUTPUT_CAP = GIB
WORK_SECONDS = 7200
LEDGER_WORKERS = 8
OCCURRENCE_SCHEMA = pa.schema(
    [
        ("id", pa.string()),
        ("ledger_index", pa.int32()),
        ("normalized_row", pa.int64()),
        ("quality_bucket", pa.int8()),
        ("main_provider_uuid", pa.binary(16)),
        ("main_locations_in_file", pa.int32()),
        ("alternate_locations_in_file", pa.int32()),
    ]
)
LOCATION_SCHEMA = NATIVE_UUID_LOCATOR_SCHEMA.append(pa.field("ledger_index", pa.int32(), nullable=False))


def original_copy(config, destination):
    uri = config["provider_uri"]
    fs, key = filesystem_for(uri)
    expected = config["provider_snapshot"]
    require(0 < expected["size"] <= ORIGINAL_CAP, "Original object exceeds the one-file canary budget")

    def snapshot():
        fs.invalidate_cache(key)
        info = fs.info(key)
        return {"ETag": info["ETag"], "size": int(info["size"])}

    require(snapshot() == expected, "Original R2 object differs from the historical scan snapshot")
    with fs.open(key, "rb", block_size=8 * MIB, cache_type="readahead") as source, destination.open("wb") as output:
        size, digest = transfer(source, output, expected["size"])
    require(size == expected["size"] and snapshot() == expected, "Original R2 object changed during download")
    return digest


def provider_projection(path, config):
    parquet = pq.ParquetFile(path, pre_buffer=False)
    require(parquet.metadata.num_rows == config["provider_rows"], "Original provider row count changed")
    recipe = ReconstructionRecipe(**{**config["recipe"], "transform": ProviderTransform.DIRECT, "drop_fields": ()})
    replay = provider_normalizer(recipe)
    canonical_by_row = []
    offsets_by_id = defaultdict(list)
    for batch in parquet.iter_batches(columns=[recipe.text_field], batch_size=4096, use_threads=False):
        for text in batch.column(0).to_pylist():
            rows = list(replay([{recipe.text_field: text}]))
            require(len(rows) <= 1, "Expected a single rendered document per original row")
            identity = bytes.fromhex(rows[0]["id"]) if rows else None
            if identity is not None:
                offsets_by_id[identity].append(len(canonical_by_row))
            canonical_by_row.append(identity)
    uuid_by_row = []
    offsets_by_uuid = defaultdict(list)
    uuid_field = config.get("provider_uuid_field", config.get("uuid_field", DEFAULT_UUID_FIELD))
    for batch in parquet.iter_batches(columns=[uuid_field], batch_size=65536, use_threads=False):
        for item in batch.column(0).to_pylist():
            value = UUID(item).bytes
            offsets_by_uuid[value].append(len(uuid_by_row))
            uuid_by_row.append(value)
    require(
        len(canonical_by_row) == len(uuid_by_row) == config["provider_rows"],
        "Independent full-file projections have different row counts",
    )
    return canonical_by_row, offsets_by_id, uuid_by_row, offsets_by_uuid


def audit_historical_file(config, work, canonical_by_row, uuid_by_row):
    prior = config["historical_native_receipt"]
    path = work / "old-verified-matches.parquet"
    download(prior["matches"], path, prior["matches_bytes"], prior["matches_sha256"], 256 * MIB)
    file = pq.ParquetFile(path, pre_buffer=False)
    require(file.schema_arrow.equals(NATIVE_UUID_LOCATOR_SCHEMA), "Historical native projection schema changed")
    checked = 0
    previous = -1
    for batch in file.iter_batches(batch_size=16384):
        for row in batch.to_pylist():
            offset = row["file_row_offset"]
            require(previous < offset < len(canonical_by_row), "Invalid historical provider row order")
            require(
                row["id"] == canonical_by_row[offset] and row["provider_uuid"] == uuid_by_row[offset],
                "Original provider row disagrees with a historical Cluster 22 witness",
            )
            previous = offset
            checked += 1
    require(checked == prior["matching_provider_rows"], "Incomplete verification of historical file witness")
    path.unlink()
    return checked


def historical_index_coordinates(path, index, manifest_sha256, binding_sha256):
    """Read one file's historical canonical ID and physical row witnesses."""
    with closing(sqlite3.connect(Path(path).as_uri() + "?mode=ro", uri=True)) as connection:
        require(
            connection.execute("SELECT sha256 FROM catalog").fetchall() == [(manifest_sha256,)]
            and connection.execute("SELECT sha256 FROM native_binding").fetchall() == [(binding_sha256,)],
            "Historical locator index belongs to another source or identity binding",
        )
        yield from connection.execute(
            "SELECT id,file_row,output_index FROM documents WHERE file_index=? "
            "UNION ALL SELECT id,file_row,output_index FROM alternatives WHERE file_index=? ORDER BY file_row",
            (index, index),
        )


def audit_historical_index(config, work, canonical_by_row):
    prior = config["historical_index_receipt"]
    receipt = pinned_json(prior["marker_uri"], prior["marker_sha256"])
    manifest = receipt["binding"]["source_manifest_sha256"]
    require(
        receipt["complete_source_locators"]
        and receipt["complete_index"]
        and receipt["proof_type"] == "retained_provider_uuid"
        and receipt["documents_without_selected_main_row"] == 0
        and manifest == prior["source_manifest_sha256"],
        "Historical locator index is incomplete or bound to another source",
    )
    path = work / "old-verified-index.sqlite"
    download(receipt["index"], path, receipt["index_bytes"], receipt["index_sha256"], 256 * MIB)
    checked, previous = 0, -1
    for identity, offset, output in historical_index_coordinates(
        path, config.get("provider_file_index", 0), manifest, receipt["uuid_binding_sha256"]
    ):
        require(
            output == 0 and previous < offset < len(canonical_by_row) and identity == canonical_by_row[offset],
            "Original provider row disagrees with a historical canonical locator",
        )
        previous = offset
        checked += 1
    require(checked == prior["matching_provider_rows"] > 0, "Incomplete historical locator readback")
    path.unlink()
    return checked


def reconcile_ledger(selected, bindings, projections, ledger_index):
    canonical_by_row, offsets_by_id, _, offsets_by_uuid = projections
    main_uuids = {}
    native_by_id = defaultdict(dict)
    for batch in bindings.to_batches(max_chunksize=8192):
        for row in batch.to_pylist():
            doc_id = row["id"]
            uuid = row["provider_uuid"]
            main = row["normalized_branch"] == "main"
            if main:
                main_uuids[row["normalized_row"]] = uuid
            for offset in offsets_by_uuid.get(uuid, ()):
                require(canonical_by_row[offset] == doc_id, "Retained UUID resolves to different canonical text")
                previous = native_by_id[doc_id].get(offset)
                require(previous is None or previous == (uuid, main), "Conflicting flags for the same provider row")
                native_by_id[doc_id][offset] = uuid, main

    occurrences = []
    physical = {}
    for batch in selected.to_batches(max_chunksize=8192):
        for row in batch.to_pylist():
            identity = bytes.fromhex(row["id"])
            text_offsets = offsets_by_id.get(identity, ())
            native = native_by_id.get(identity, {})
            if not text_offsets and not native:
                continue
            require(set(text_offsets) == native.keys(), "Original text and native UUID projections differ in row-set")
            main_uuid = main_uuids[row["normalized_row"]]
            main_count = sum(uuid == main_uuid and main for uuid, main in native.values())
            occurrences.append(
                {
                    "id": row["id"],
                    "ledger_index": ledger_index,
                    "normalized_row": row["normalized_row"],
                    "quality_bucket": row["quality_bucket"],
                    "main_provider_uuid": main_uuid,
                    "main_locations_in_file": main_count,
                    "alternate_locations_in_file": len(native) - main_count,
                }
            )
            for offset, (uuid, main) in native.items():
                physical[offset] = {
                    "id": identity,
                    "provider_uuid": uuid,
                    "is_selected_main": main,
                    "file_row_offset": offset,
                    "ledger_index": ledger_index,
                }
    return occurrences, [physical[offset] for offset in sorted(physical)]


def load_selection(config):
    setup = config["normalized_source"]
    cluster = setup["target_cluster"]
    seal = pinned_json(config["selection_seal_uri"], config["selection_seal_sha256"])
    require(seal["complete_frozen_selection"] and seal["cluster_id"] == cluster, "Frozen selection is unsealed")
    ref = seal["objects"]["selection-summary.json"]
    summary = pinned_json(ref["uri"], ref["sha256"], 32 * MIB)
    require(
        summary["complete_cluster"]
        and summary["target_cluster"] == cluster
        and summary["selected_occurrences"] == seal["selected_occurrences"],
        "Selection seal and exact summary disagree",
    )
    source = summary["sources"][setup["source"]]
    require(
        len(source["ledgers"]) == len(set(source["ledgers"])) == config["selected_ledgers"]
        and source["selected_occurrences"] == config["selected_occurrences"]
        and source["quality_counts"] == config["selected_quality_counts"],
        "Sealed source differs from the canary input scope",
    )
    scope = config.get("canary_selection")
    if scope is None:
        return source
    indices = scope["ledger_indices"]
    require(
        0 < len(indices) == len(scope["ledger_marker_sha256"]) <= len(source["ledgers"])
        and indices == sorted(set(indices))
        and 0 <= indices[0] <= indices[-1] < len(source["ledgers"])
        and scope["selected_occurrences"] == sum(scope["quality_counts"].values()) > 0,
        "Pinned canary ledger scope differs from the frozen source",
    )
    return {
        "ledgers": [source["ledgers"][index] for index in indices],
        "selected_occurrences": scope["selected_occurrences"],
        "quality_counts": scope["quality_counts"],
    }


def process_ledger(config, projections, index, uri, budget):
    require(uri.endswith("/metadata.parquet"), "Unexpected selection ledger path")
    marker_uri = uri.removesuffix("metadata.parquet") + "_complete.json"
    marker = json.loads(read_bytes(marker_uri, 65536))
    ledger = {
        "index": index,
        "selection_marker": marker_uri,
        "selection_ledger": uri,
        "cluster_path": marker["manifest"]["cluster"],
        "selected_occurrences": marker["selected_occurrences"],
        "quality_counts": marker["quality_counts"],
        "ordered_occurrences_sha256": marker["ordered_occurrences_sha256"],
    }
    fs, key = filesystem_for(uri)
    size = fs.size(key)
    ledger_cap = config.get("selection_ledger_cap_bytes", LEDGER_CAP)
    require(0 < size <= ledger_cap and size < budget, "Selected ledger exceeds the read bound")
    selected, norm, dup, marker_sha, ledger_sha = selected_ledger(
        config["normalized_source"], ledger, max_bytes=ledger_cap
    )
    if scope := config.get("canary_selection"):
        require(marker_sha == scope["ledger_marker_sha256"][index], "Canary ledger differs from its pinned marker")
    # Exact normalization groups by canonical ID before writing both branches
    # under the same shard basename. The raw-text projection still compares
    # every original offset independently and rejects any missed alternative.
    bindings, proof = read_normalized_provider_uuids(
        selected,
        norm,
        dup,
        config.get("uuid_field", DEFAULT_UUID_FIELD),
        expected_order_sha256=ledger["ordered_occurrences_sha256"],
        max_read_bytes=min(64 * MIB, budget - size),
    )
    found, native = reconcile_ledger(selected, bindings, projections, index)
    coverage = {
        "ledger_index": index,
        "uri": uri,
        "marker_sha256": marker_sha,
        "ledger_sha256": ledger_sha,
        "ordered_bindings_sha256": proof["ordered_bindings_sha256"],
        "reconciled_rows": len(found),
        "physical_candidates": len(native),
    }
    return found, native, coverage, ledger["quality_counts"], selected.num_rows, size + proof["projected_column_bytes"]


def scan_selected(config, selection, projections, work, deadline):
    ledgers = selection["ledgers"]
    seen_quality = Counter()
    proof_rows = Counter()
    east_bytes = 0
    occurrence_path = work / "occurrences.parquet"
    location_path = work / "provider-rows.parquet"
    coverage_path = work / "ledgers.jsonl"
    with (
        pq.ParquetWriter(occurrence_path, OCCURRENCE_SCHEMA, compression="zstd") as occurrences,
        pq.ParquetWriter(location_path, LOCATION_SCHEMA, compression="zstd") as locations,
        coverage_path.open("w") as coverage,
        ThreadPoolExecutor(max_workers=LEDGER_WORKERS) as workers,
    ):
        for start in range(0, len(ledgers), LEDGER_WORKERS):
            require(
                time.monotonic() < deadline and east_bytes < INPUT_CAP, "Selection audit time or byte budget exceeded"
            )
            end = min(start + LEDGER_WORKERS, len(ledgers))
            budget = min(72 * MIB, (INPUT_CAP - east_bytes) // (end - start))
            group = [
                workers.submit(process_ledger, config, projections, index, ledgers[index], budget)
                for index in range(start, end)
            ]
            for task in group:
                found, native, ledger, quality, selected_count, charged_bytes = task.result()
                east_bytes += charged_bytes
                if found:
                    occurrences.write_table(pa.Table.from_pylist(found, schema=OCCURRENCE_SCHEMA))
                if native:
                    locations.write_table(pa.Table.from_pylist(native, schema=LOCATION_SCHEMA))
                coverage.write(json.dumps(ledger, sort_keys=True) + "\n")
                seen_quality.update(quality)
                proof_rows.update(
                    {
                        "selected_occurrences_examined": selected_count,
                        "selected_occurrences_with_primary_in_file": sum(r["main_locations_in_file"] > 0 for r in found),
                        "selected_occurrences_with_candidates_in_file": len(found),
                        "physical_candidate_rows": len(native),
                        "physical_main_rows": sum(r["is_selected_main"] for r in native),
                    }
                )
            if start % (4 * LEDGER_WORKERS) == 0 or end == len(ledgers):
                LOG.info(
                    "Selection audit progress %s",
                    json.dumps(
                        {"checked_ledgers": end, "total_ledgers": len(ledgers), "east_projected_bytes": east_bytes}
                    ),
                )
    require(
        dict(seen_quality) == selection["quality_counts"]
        and proof_rows["selected_occurrences_examined"] == selection["selected_occurrences"],
        "Scan did not reconcile all selected occurrences and quality buckets",
    )
    require(proof_rows["physical_main_rows"] > 0, "Canary found no selected main rows in original file")
    output = {"ledgers_examined": len(ledgers), "quality_counts_examined": dict(seen_quality), "east_bytes": east_bytes}
    return {**output, **proof_rows}, (occurrence_path, location_path, coverage_path)


def main():
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--config-sha256", required=True)
    parser.add_argument("--legacy-config", type=Path, required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--scratch-directory")
    args = parser.parse_args()
    raw = args.config.read_bytes()
    require(sha256(raw) == args.config_sha256, "Canary config digest differs")
    config = json.loads(raw)
    setup = config["normalized_source"]
    require(sha256(args.legacy_config.read_bytes()) == config["legacy_route_sha256"], "Legacy R2 routing changed")
    cluster_config.MARIN_CLUSTER_CONFIG_DIRS = (
        *cluster_config.MARIN_CLUSTER_CONFIG_DIRS,
        str(args.legacy_config.resolve().parent),
    )
    cluster_config.reset_data_config_cache()
    require(cluster_config.data_buckets()["marin-na"].store == cluster_config.StoreType.R2, "Original route is not R2")
    require(
        config["recipe"]["transform"] == "direct" and config["recipe"]["text_field"] in {"content", "text"},
        "The Nemotron canary requires a frozen direct text recipe",
    )
    layout = PROVIDER_LAYOUTS.get(setup["source"])
    index = config.get("provider_file_index", 0)
    require(
        layout is not None
        and 0 <= index < layout.files
        and config["provider_uri"] == layout.path(index)
        and config.get("provider_uuid_field", config.get("uuid_field", DEFAULT_UUID_FIELD)) == layout.uuid_field,
        "Original file and identity field differ from the historical provider layout",
    )
    require(
        re.fullmatch(r"s3://marin-us-east-02a/marin/user/[^/]+/[^/]+", args.output),
        "Canary output must be a private East canary prefix",
    )
    download_receipt = pinned_json(config["download_receipt_uri"], config["download_receipt_sha256"], MIB)
    require(download_receipt, "Missing original provider download provenance")
    for pin in config.get("normalization_records", ()):
        require(sha256(read_bytes(pin["uri"], MIB)) == pin["sha256"], "Normalized artifact record changed")
    selection = load_selection(config)
    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="hero-code-canary-", dir=args.scratch_directory) as directory:
        work = Path(directory)
        original = work / "original.parquet"
        provider_digest = original_copy(config, original)
        LOG.info("Downloaded and rechecked the single frozen original R2 object")
        projections = provider_projection(original, config)
        original.unlink()
        if "historical_index_receipt" in config:
            old_checked = audit_historical_index(config, work, projections[0])
        else:
            old_checked = audit_historical_file(config, work, projections[0], projections[2])
        LOG.info("Rechecked %d historical provider rows", old_checked)
        counts, outputs = scan_selected(config, selection, projections, work, started + WORK_SECONDS)
        refs = [upload_content(path, args.output, path.name, OUTPUT_CAP) for path in outputs]
        publish_marker(
            args.output.rstrip("/") + "/_complete.json",
            {
                "schema": CANARY_SCHEMA,
                "source": setup["source"],
                "cluster": setup["target_cluster"],
                "config_sha256": args.config_sha256,
                "provider_file_index": config.get("provider_file_index", 0),
                "provider_uri": config["provider_uri"],
                "provider_hf_path": config["original_provider_hf_path"],
                "provider_snapshot": config["provider_snapshot"],
                "observed_original_sha256": provider_digest,
                "original_file_rows_examined": config["provider_rows"],
                "historical_cluster22_witnesses_rechecked": old_checked,
                "canonical_and_native_projection_row_set_parity": True,
                "complete_original_provider_file": True,
                "complete_frozen_source_selection_checked": len(selection["ledgers"]) == config["selected_ledgers"],
                "complete_source": False,
                "complete_cluster": False,
                "duration_seconds": time.monotonic() - started,
                "outputs": refs,
                **counts,
            },
        )


if __name__ == "__main__":
    main()
