# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Read back the canary outputs and independently reconcile occurrence coordinates."""

import argparse
import itertools
import json
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq

from experiments.datakit.scripts.hero_row_locations.nemotron_code.canary import (
    CANARY_SCHEMA,
    LOCATION_SCHEMA,
    OCCURRENCE_SCHEMA,
    OUTPUT_CAP,
    load_selection,
)
from experiments.datakit.scripts.hero_row_locations.nemotron_code.project import QA_SOURCE
from experiments.datakit.scripts.hero_row_locations.nemotron_v21.uuid_index import download, pinned_json, require, sha256

LEGACY_QA_SCHEMA = "hero-cluster13-qa-provider-canary-v1"


def records(path, schema):
    parquet = pq.ParquetFile(path, pre_buffer=False)
    require(parquet.schema_arrow.equals(schema), f"Unexpected canary output schema for {path.name}")
    for batch in parquet.iter_batches(batch_size=4096):
        yield from batch.to_pylist()


def readback(receipt, config, selections, work):
    outputs = receipt["outputs"]
    names = [reference["path"].rsplit("/", 1)[-1] for reference in outputs]
    require(
        len(outputs) == len(set(names)) == 3
        and set(names) == {"ledgers.jsonl", "occurrences.parquet", "provider-rows.parquet"},
        "Canary receipt lacks a unique output for each coordinate artifact",
    )
    for name, reference in zip(names, outputs, strict=True):
        download(reference["path"], work / name, reference["size"], reference["sha256"], OUTPUT_CAP)
    ledger_checks = [json.loads(line) for line in (work / "ledgers.jsonl").read_text().splitlines()]
    require(
        len(ledger_checks) == len(selections["ledgers"])
        and [row["ledger_index"] for row in ledger_checks] == list(range(len(selections["ledgers"])))
        and [row["uri"] for row in ledger_checks] == selections["ledgers"],
        "Canary ledger verification did not cover the exact frozen selection",
    )
    if scope := config.get("canary_selection"):
        require(
            [row["marker_sha256"] for row in ledger_checks] == scope["ledger_marker_sha256"],
            "Canary readback contains a different ledger marker",
        )

    occurrence_groups = iter(
        itertools.groupby(records(work / "occurrences.parquet", OCCURRENCE_SCHEMA), key=lambda row: row["ledger_index"])
    )
    provider_groups = iter(
        itertools.groupby(records(work / "provider-rows.parquet", LOCATION_SCHEMA), key=lambda row: row["ledger_index"])
    )
    metrics = Counter()
    matched_quality = Counter()
    bitset = bytearray((config["provider_rows"] + 7) // 8)
    for ledger in ledger_checks:
        if not ledger["reconciled_rows"]:
            require(ledger["physical_candidates"] == 0, "Unbound physical candidates for empty ledger")
            continue
        occurrence_index, group = next(occurrence_groups)
        selected = list(group)
        provider_index, group = next(provider_groups)
        physical = list(group)
        require(
            ledger["ledger_index"] == occurrence_index == provider_index
            and len(selected) == ledger["reconciled_rows"]
            and len(physical) == ledger["physical_candidates"],
            "Metadata row counts disagree with their ledger receipt",
        )
        by_id = defaultdict(list)
        previous_offset = -1
        for candidate in physical:
            offset = candidate["file_row_offset"]
            require(previous_offset < offset < config["provider_rows"], "Physical coordinates are invalid or duplicated")
            previous_offset = offset
            byte, bit = divmod(offset, 8)
            if bitset[byte] & (1 << bit):
                metrics["physical_offset_reused_across_ledgers"] += 1
            else:
                metrics["distinct_provider_offsets"] += 1
                bitset[byte] |= 1 << bit
            by_id[candidate["id"].hex()].append(candidate)
        require(
            set(by_id) == {row["id"] for row in selected}, "One or more physical candidates lack a selection witness"
        )
        previous_row = -1
        for occurrence in selected:
            candidates = by_id[occurrence["id"]]
            primary = sum(
                row["is_selected_main"] and row["provider_uuid"] == occurrence["main_provider_uuid"]
                for row in candidates
            )
            require(
                previous_row < occurrence["normalized_row"]
                and primary == occurrence["main_locations_in_file"]
                and len(candidates) - primary == occurrence["alternate_locations_in_file"]
                and len(occurrence["main_provider_uuid"]) == 16
                and str(occurrence["quality_bucket"]) in config["selected_quality_counts"],
                "Canary occurrence cannot be reconciled to its full physical candidate set",
            )
            previous_row = occurrence["normalized_row"]
            matched_quality[str(occurrence["quality_bucket"])] += 1
            metrics["selected_occurrences_with_primary_in_file"] += primary > 0
            metrics["selected_occurrences_with_alternate_only_in_file"] += primary == 0
        metrics["selected_occurrences_with_candidates_in_file"] += len(selected)
        metrics["physical_candidate_rows"] += len(physical)
        metrics["physical_main_rows"] += sum(row["is_selected_main"] for row in physical)
    require(next(occurrence_groups, None) is None and next(provider_groups, None) is None, "Extra canary output ledgers")
    for field in (
        "selected_occurrences_with_primary_in_file",
        "selected_occurrences_with_candidates_in_file",
        "physical_candidate_rows",
        "physical_main_rows",
    ):
        require(metrics[field] == receipt[field], f"Canary physical coverage count differs: {field}")
    require(
        all(count <= selections["quality_counts"][band] for band, count in matched_quality.items())
        and metrics["selected_occurrences_with_primary_in_file"] > 0,
        "Canary matched coverage does not fit the frozen source quality totals",
    )
    return {"matched_quality_counts": dict(matched_quality), **metrics}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--receipt", required=True)
    parser.add_argument("--receipt-sha256", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    raw = args.config.read_bytes()
    config = json.loads(raw)
    setup = config["normalized_source"]
    selected = load_selection(config)
    receipt = pinned_json(args.receipt, args.receipt_sha256)
    legacy = receipt["schema"] == LEGACY_QA_SCHEMA and setup["source"] == QA_SOURCE and setup["target_cluster"] == 13
    selection_key = "complete_frozen_qa_selection_checked" if legacy else "complete_frozen_source_selection_checked"
    historical_receipt = config.get("historical_index_receipt") or config["historical_native_receipt"]
    historical = historical_receipt["matching_provider_rows"]
    require(
        (legacy or receipt["schema"] == CANARY_SCHEMA)
        and receipt["source"] == setup["source"]
        and receipt["cluster"] == setup["target_cluster"]
        and receipt["config_sha256"] == sha256(raw)
        and receipt["provider_file_index"] == config.get("provider_file_index", 0)
        and receipt["provider_uri"] == config["provider_uri"]
        and receipt["provider_snapshot"] == config["provider_snapshot"]
        and receipt["original_file_rows_examined"] == config["provider_rows"]
        and receipt["historical_cluster22_witnesses_rechecked"] == historical
        and receipt["canonical_and_native_projection_row_set_parity"] is True
        and receipt[selection_key] is (len(selected["ledgers"]) == config["selected_ledgers"])
        and receipt["complete_original_provider_file"] is True
        and receipt["complete_source"] is False
        and receipt["complete_cluster"] is False
        and receipt["ledgers_examined"] == len(selected["ledgers"])
        and receipt["selected_occurrences_examined"] == selected["selected_occurrences"]
        and receipt["quality_counts_examined"] == selected["quality_counts"],
        "One-file completion receipt diverges from the approved canary scope",
    )
    prefix = args.receipt.removesuffix("/_complete.json") + "/"
    require(all(reference["path"].startswith(prefix) for reference in receipt["outputs"]), "Output outside canary root")
    with tempfile.TemporaryDirectory(prefix="hero-code-canary-readback-") as directory:
        metrics = readback(receipt, config, selected, Path(directory))
    result = {
        "schema": "hero-nemotron-code-provider-canary-readback-v1",
        "source": setup["source"],
        "cluster": setup["target_cluster"],
        "completed_one_file": True,
        "receipt_sha256": args.receipt_sha256,
        "config_sha256": sha256(raw),
        "read_back_outputs": 3,
        "selection_ledgers_checked": len(selected["ledgers"]),
        "selection_occurrences_checked": selected["selected_occurrences"],
        **metrics,
    }
    with args.out.open("x") as stream:
        json.dump(result, stream, indent=2, sort_keys=True)
        stream.write("\n")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
