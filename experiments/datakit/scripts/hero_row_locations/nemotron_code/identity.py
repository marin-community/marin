# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Bind frozen Nemotron Code occurrences to retained provider UUIDs."""

import argparse
import json
import os
import re
import tempfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import monotonic
from uuid import UUID

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from marin.datakit import partition_filename
from rigging.filesystem.buckets import filesystem_for

from experiments.datakit.scripts.hero_row_locations.nemotron_code.project import (
    FOOTER_CAP,
    BoundedRemoteFile,
    parquet_footer,
    provider_snapshot,
)
from experiments.datakit.scripts.hero_row_locations.nemotron_v21.uuid_index import (
    GIB,
    LEDGER_CAP,
    MAX_LEDGER_CAP,
    MIB,
    download,
    pinned_json,
    publish_marker,
    read_bytes,
    require,
    selected_ledger,
    sha256,
    snapshot,
    stable_json,
    upload_content,
)
from experiments.datakit.store.normalized_provider_uuids import _column_bytes

DEFAULT_UUID_FIELD = "nemotron_pretraining_id"
PLAN_SCHEMA = "hero-nemotron-code-identity-plan-v1"
PARTITIONS = 64
MAX_DUPLICATE_BYTES = 512 * MIB
MAX_DUPLICATE_ROWS = 8_000_000
MAX_LEDGER_DUPLICATE_ROWS = 500_000
MAX_LEDGER_DUPLICATE_BYTES = 32 * MIB
MAX_PAYLOAD_BYTES = 32 * MIB
MAX_TASK_PROJECTED_BYTES = GIB
MAX_TASK_ROWS = 6_000_000
MAX_LEDGER_MAIN_BYTES = 64 * MIB
DIGEST = re.compile(r"[0-9a-f]{64}")
EAST = "s3://marin-us-east-02a/"
PRIVATE_EAST = EAST + "marin/user/"
DUPLICATE_SCHEMA = pa.schema([pa.field(name, pa.binary(16), nullable=False) for name in ("id", "provider_uuid")])
SCHEMA = pa.schema(
    [
        pa.field("provider_uuid", pa.binary(16), nullable=False),
        pa.field("id", pa.binary(16), nullable=False),
        pa.field("ledger_index", pa.int32(), nullable=False),
        pa.field("normalized_row", pa.int64(), nullable=False),
        pa.field("quality_bucket", pa.int32(), nullable=False),
        pa.field("is_main", pa.bool_(), nullable=False),
    ]
)


def local_pin(path):
    return sha256(path.read_bytes())


def inspect_duplicate_footers(plan: dict, destination: Path) -> None:
    """Measure exact duplicate-shard row and compressed identity-byte bounds without reading rows."""
    for pin in plan["normalization_records"]:
        require(sha256(read_bytes(pin["uri"], MIB)) == pin["sha256"], "Normalization artifact changed")
    count = plan["normalization_shards"]
    root = plan["normalized_duplicate_output_dir"]

    def measure(index):
        uri = f"{root}/{partition_filename(index, count)}"
        fs, key = filesystem_for(uri)
        pin = provider_snapshot(fs, key)
        with fs.open(key, "rb", block_size=65_536, cache_type="none") as stream:
            with BoundedRemoteFile(stream, pin["size"], FOOTER_CAP) as reader:
                metadata = parquet_footer(reader)
                with pq.ParquetFile(reader, metadata=metadata, pre_buffer=False) as parquet:
                    charge = _column_bytes(parquet, {"id", plan["uuid_field"]})
                footer_bytes = reader.bytes_read
        require(provider_snapshot(fs, key) == pin, f"Duplicate object changed during footer inspection: {uri}")
        return {
            "uri": uri,
            "snapshot": pin,
            "rows": metadata.num_rows,
            "compressed_identity_bytes": charge,
            "footer_bytes": footer_bytes,
        }

    with ThreadPoolExecutor(max_workers=12) as pool:
        files = list(pool.map(measure, range(count)))
    report = {"source": plan["source"], "normalization_records": plan["normalization_records"], "files": files}
    duplicate_footer_pins(plan, report)
    raw = stable_json(report)
    with destination.open("xb") as stream:
        stream.write(raw)
    print(json.dumps({"uri": str(destination), "sha256": sha256(raw), "source": plan["source"]}))


def duplicate_footer_pins(plan: dict, report: dict) -> dict:
    """Require complete frozen footer evidence before allowing skewed duplicate shards."""
    count = plan["normalization_shards"]
    root = plan["normalized_duplicate_output_dir"]
    expected = [f"{root}/{partition_filename(index, count)}" for index in range(count)]
    files = report["files"]
    require(
        report["source"] == plan["source"]
        and report["normalization_records"] == plan["normalization_records"]
        and [item["uri"] for item in files] == expected
        and sum(item["rows"] for item in files) == plan["duplicate_rows"]
        and sum(item["compressed_identity_bytes"] for item in files) <= MAX_DUPLICATE_BYTES
        and all(
            type(item["rows"]) is int
            and 0 <= item["rows"] <= plan["duplicate_rows"]
            and type(item["compressed_identity_bytes"]) is int
            and 0 <= item["compressed_identity_bytes"] <= MAX_DUPLICATE_BYTES
            and item["snapshot"]["size"] > 0
            and item["snapshot"]["ETag"]
            for item in files
        ),
        "Duplicate footer inventory does not reproduce frozen sidecar scope within the source budget",
    )
    return {item["uri"]: {key: item[key] for key in ("rows", "compressed_identity_bytes", "snapshot")} for item in files}


def prepare(selection_dir, canary_config, output_root, destination, *, footer_report=None, footer_report_sha256=None):
    """Build the immutable plan from the saved selection seal and inventory."""
    require(output_root.startswith(PRIVATE_EAST), "Identity output must use a fresh private US East prefix")
    raw = canary_config.read_bytes()
    config = json.loads(raw)
    setup = config["normalized_source"]
    source_name, cluster = setup["source"], setup["target_cluster"]
    seal = pinned_json(selection_dir / "_complete.json", config["selection_seal_sha256"])
    require(seal["complete_frozen_selection"] and seal["cluster_id"] == cluster, "Wrong selection seal")
    summary_ref = seal["objects"]["selection-summary.json"]
    summary = pinned_json(selection_dir / "selection-summary.json", summary_ref["sha256"], 32 * MIB)
    input_ref = seal["objects"]["selection-inputs.json"]
    inputs = pinned_json(selection_dir / "selection-inputs.json", input_ref["sha256"])
    inventory = pinned_json(selection_dir / "inventory-v6.json", inputs["selection_inventory_byte_sha256"], 64 * MIB)
    selection = summary["sources"][source_name]
    ledgers = selection["ledgers"]
    quality = selection["quality_counts"]
    require(
        summary["complete_cluster"]
        and summary["target_cluster"] == cluster
        and ledgers
        and len(ledgers) == config["selected_ledgers"]
        and selection["selected_occurrences"] == config["selected_occurrences"]
        and len(set(ledgers)) == len(ledgers)
        and all(uri.startswith(PRIVATE_EAST) and uri.endswith("/metadata.parquet") for uri in ledgers)
        and quality == config["selected_quality_counts"]
        and sum(quality.values()) == selection["selected_occurrences"],
        "Source ledger inventory does not close against the frozen selection seal",
    )
    (source,) = [item for item in inventory["sources"] if item["marin_source"] == source_name]
    outputs = source["normalized_outputs"]
    root = source["normalized_artifact"]
    normalization_shards = source["normalized_shard_count_hint"]
    require(
        root.startswith(EAST)
        and normalization_shards >= len(ledgers)
        and outputs["counters"].get("normalize/duplicate_records_out", 0) == config["duplicate_rows"]
        and 0 <= config["duplicate_rows"] <= MAX_DUPLICATE_ROWS
        and setup["normalized_main_output_dir"] == outputs["main_output_dir"]
        and setup["normalized_duplicate_output_dir"] == outputs["dup_output_dir"],
        "Normalization identity, duplicate count, or full-shard coverage differs",
    )
    records = config["normalization_records"]
    require(
        {record["uri"] for record in records} == {f"{root}/.artifact.json", f"{root}/.executor_info"}
        and len(records) == 2
        and all(DIGEST.fullmatch(record["sha256"]) for record in records),
        "Normalization records do not pin the frozen artifact",
    )
    plan = {
        "schema": PLAN_SCHEMA,
        **setup,
        "uuid_field": config.get("uuid_field", DEFAULT_UUID_FIELD),
        "provider_uuid_field": config.get("provider_uuid_field", config.get("uuid_field", DEFAULT_UUID_FIELD)),
        "ledgers": ledgers,
        "selected_occurrences": selection["selected_occurrences"],
        "quality_counts": quality,
        "duplicate_rows": config["duplicate_rows"],
        "tasks": min(PARTITIONS, len(ledgers)),
        "partitions": PARTITIONS,
        "normalization_shards": normalization_shards,
        "output_root": output_root.rstrip("/"),
        "worker_sha256": local_pin(Path(__file__)),
        "selection_seal": {"uri": config["selection_seal_uri"], "sha256": config["selection_seal_sha256"]},
        "selection_summary": {"uri": summary_ref["uri"], "sha256": summary_ref["sha256"]},
        "inventory_sha256": inputs["selection_inventory_byte_sha256"],
        "normalization_records": records,
        "canary_config_sha256": sha256(raw),
    }
    if "selection_ledger_cap_bytes" in config:
        ledger_cap = config["selection_ledger_cap_bytes"]
        require(
            type(ledger_cap) is int and 0 < ledger_cap <= MAX_LEDGER_CAP,
            "Invalid selected ledger byte cap",
        )
        plan["selection_ledger_cap_bytes"] = ledger_cap
    if "provider_inventory_identity" in config:
        identity = config["provider_inventory_identity"]
        require(DIGEST.fullmatch(identity), "Invalid original provider inventory identity")
        plan["provider_inventory_identity"] = identity
    require(
        (footer_report is None) == (footer_report_sha256 is None),
        "Provide both the duplicate footer report and its SHA256",
    )
    if footer_report is not None:
        report = pinned_json(footer_report, footer_report_sha256, 8 * MIB)
        plan["duplicate_footer_pins"] = duplicate_footer_pins(plan, report)
        plan["duplicate_footer_report_sha256"] = footer_report_sha256
    with destination.open("xb") as stream:
        stream.write(stable_json(plan))
    print(json.dumps({"plan": str(destination), "sha256": local_pin(destination), "tasks": plan["tasks"]}))


def verify_inputs(plan, plan_sha, canary_uri, canary_sha, *, verify_summary):
    require(plan["worker_sha256"] == local_pin(Path(__file__)), "Identity worker differs from the reviewed plan")
    require(
        plan["schema"] == PLAN_SCHEMA
        and plan["partitions"] == PARTITIONS
        and plan["tasks"] == min(PARTITIONS, len(plan["ledgers"])) > 0
        and plan["normalization_shards"] >= len(plan["ledgers"])
        and plan["selected_occurrences"] == sum(plan["quality_counts"].values()) > 0
        and 0 <= plan["duplicate_rows"] <= MAX_DUPLICATE_ROWS
        and plan["output_root"].startswith(PRIVATE_EAST),
        "Unexpected identity reduction scope",
    )
    gate = pinned_json(canary_uri, canary_sha)
    require(
        gate["schema"] == "hero-nemotron-code-provider-canary-readback-v1"
        and gate["source"] == plan["source"]
        and gate["cluster"] == plan["target_cluster"]
        and gate["completed_one_file"] is True
        and gate["read_back_outputs"] == 3
        and gate["config_sha256"] == plan["canary_config_sha256"]
        and DIGEST.fullmatch(gate["receipt_sha256"])
        and gate["selected_occurrences_with_primary_in_file"] > 0,
        "Canary parity has not been independently verified for this exact configuration",
    )
    seal_ref = plan["selection_seal"]
    seal = pinned_json(seal_ref["uri"], seal_ref["sha256"])
    summary_ref = plan["selection_summary"]
    require(
        seal["complete_frozen_selection"]
        and seal["cluster_id"] == plan["target_cluster"]
        and all(seal["objects"]["selection-summary.json"][field] == summary_ref[field] for field in ("uri", "sha256")),
        "Selection seal changed",
    )
    if verify_summary:
        summary = pinned_json(summary_ref["uri"], summary_ref["sha256"], 32 * MIB)
        require(
            summary["sources"][plan["source"]]
            == {
                "ledgers": plan["ledgers"],
                "quality_counts": plan["quality_counts"],
                "selected_occurrences": plan["selected_occurrences"],
            },
            "Frozen source selections differ",
        )
    for ref in plan["normalization_records"]:
        require(sha256(read_bytes(ref["uri"], MIB)) == ref["sha256"], "Normalized artifact record changed")
    binding = {
        "plan_sha256": plan_sha,
        "canary_readback_sha256": canary_sha,
        "canary_receipt_sha256": gate["receipt_sha256"],
    }
    digest = sha256(stable_json(binding))
    return digest, f"{plan['output_root']}/binding={digest}"


def parse_ids(values):
    ids = [bytes.fromhex(value) for value in values]
    require(all(len(value) == 16 for value in ids), "Canonical IDs must be 16 bytes")
    return ids


def parse_uuids(values):
    return [UUID(value).bytes for value in values]


def marker_for(uri):
    return uri.removesuffix("metadata.parquet") + "_complete.json"


def read_duplicate_shard(plan, path):
    fs, key = filesystem_for(path)
    before = snapshot(path)
    uuid_field = plan["uuid_field"]
    footer_pins = plan.get("duplicate_footer_pins")
    with fs.open(key, "rb", block_size=65_536, cache_type="none") as stream:
        parquet = pq.ParquetFile(stream, pre_buffer=False)
        charge = _column_bytes(parquet, {"id", uuid_field})
        rows = parquet.metadata.num_rows
        if footer_pins is None:
            require(
                charge <= MAX_LEDGER_DUPLICATE_BYTES and rows <= min(MAX_LEDGER_DUPLICATE_ROWS, plan["duplicate_rows"]),
                f"Duplicate shard exceeds bound: {path}",
            )
        else:
            pin = footer_pins[path]
            require(
                before["ETag"] == pin["snapshot"]["ETag"]
                and int(before["size"]) == pin["snapshot"]["size"]
                and 0 <= rows == pin["rows"] <= plan["duplicate_rows"]
                and 0 <= charge == pin["compressed_identity_bytes"] <= MAX_DUPLICATE_BYTES,
                f"Duplicate shard differs from its pinned footer: {path}",
            )
        if parquet.metadata.num_rows:
            values = parquet.read(columns=["id", uuid_field], use_threads=False)
            ids = parse_ids(values["id"].to_pylist())
            uuids = parse_uuids(values[uuid_field].to_pylist())
        else:
            ids, uuids = [], []
    require(snapshot(path) == before, f"Duplicate input changed while reading: {path}")
    return before, ids, uuids, charge


def duplicate_input(plan, index):
    ledger = plan["ledgers"][index]
    uri = marker_for(ledger)
    raw = read_bytes(uri, MIB)
    proof = json.loads(raw)
    main = proof["manifest"]["normalized"]
    prefix = plan["normalized_main_output_dir"] + "/"
    suffix = main.removeprefix(prefix)
    require(
        main.startswith(prefix)
        and "/" not in suffix
        and suffix.endswith(".parquet")
        and proof["manifest"]["marin_source"] == plan["source"]
        and proof["target_cluster"] == plan["target_cluster"]
        and proof["output"] == ledger
        and proof["selected_occurrences"] > 0,
        f"Invalid frozen source ledger marker: {uri}",
    )
    duplicate = plan["normalized_duplicate_output_dir"] + "/" + suffix
    before, ids, uuids, charge = read_duplicate_shard(plan, duplicate)
    pin = {
        "index": index,
        "normalized": main,
        "duplicate": duplicate,
        "selection_marker_sha256": sha256(raw),
        "selected_occurrences": proof["selected_occurrences"],
        "quality_counts": proof["quality_counts"],
        "ordered_occurrences_sha256": proof["ordered_occurrences_sha256"],
        "duplicate_rows": len(ids),
        "ledger_snapshot": snapshot(ledger),
        "normalized_snapshot": snapshot(main),
        "duplicate_snapshot": before,
    }
    return pin, ids, uuids, charge


def object_exists(uri):
    fs, key = filesystem_for(uri)
    return fs.exists(key)


def verify_payload(pin, cap):
    raw = read_bytes(pin["uri"], cap)
    require(len(raw) == pin["size"] and sha256(raw) == pin["sha256"], "Checkpoint payload differs")


def duplicate_stage(plan: dict, binding: str, root: str, work: Path, deadline: float) -> dict:
    prefix = f"{root}/duplicates"
    marker = f"{prefix}/_complete.json"
    if object_exists(marker):
        report = json.loads(read_bytes(marker, 2 * MIB))
        require(
            report["binding_sha256"] == binding
            and report["duplicate_rows"] == plan["duplicate_rows"]
            and report["duplicate_shards"] == plan["normalization_shards"],
            "Duplicate checkpoint scope differs",
        )
        verify_payload(report["duplicates"], MAX_DUPLICATE_BYTES)
        verify_payload(report["input_pins"], 8 * MIB)
        if plan["normalization_shards"] > len(plan["ledgers"]):
            verify_payload(report["unselected_duplicate_pins"], 8 * MIB)
        return report
    pins, ids, uuids = [], [], []
    unselected_pins = []
    total_bytes = 0
    with ThreadPoolExecutor(max_workers=12) as pool:
        for start in range(0, len(plan["ledgers"]), 48):
            require(monotonic() < deadline, "Duplicate scan reached its deadline")
            for pin, shard_ids, shard_uuids, charge in pool.map(
                lambda i: duplicate_input(plan, i), range(start, min(len(plan["ledgers"]), start + 48))
            ):
                pins.append(pin)
                ids.extend(shard_ids)
                uuids.extend(shard_uuids)
                total_bytes += charge
                require(
                    len(ids) <= plan["duplicate_rows"] and total_bytes <= MAX_DUPLICATE_BYTES,
                    "Duplicate source exceeded its frozen row/byte budget",
                )
        # Normalize emits a standard duplicate sidecar for every partition,
        # including partitions with no selected main row in this cluster.
        count = plan["normalization_shards"]
        origin = plan["normalized_duplicate_output_dir"]
        all_shards = {f"{origin}/{partition_filename(index, count)}" for index in range(count)}
        selected_shards = {pin["duplicate"] for pin in pins}
        require(
            selected_shards <= all_shards and len(selected_shards) == len(plan["ledgers"]),
            "Selected duplicate paths differ from the frozen normalization shard layout",
        )
        remaining = sorted(all_shards - selected_shards)
        for start in range(0, len(remaining), 48):
            require(monotonic() < deadline, "Duplicate scan reached its deadline")
            for uri, (before, shard_ids, shard_uuids, charge) in zip(
                remaining[start : start + 48],
                pool.map(lambda uri: read_duplicate_shard(plan, uri), remaining[start : start + 48]),
                strict=True,
            ):
                unselected_pins.append({"uri": uri, "snapshot": before, "duplicate_rows": len(shard_ids)})
                ids.extend(shard_ids)
                uuids.extend(shard_uuids)
                total_bytes += charge
                require(
                    len(ids) <= plan["duplicate_rows"] and total_bytes <= MAX_DUPLICATE_BYTES,
                    "Duplicate source exceeded its frozen row/byte budget",
                )
    quality = Counter()
    for pin in pins:
        quality.update(pin["quality_counts"])
    require(
        len(ids) == len(uuids) == plan["duplicate_rows"]
        and quality == plan["quality_counts"]
        and sum(pin["selected_occurrences"] for pin in pins) == plan["selected_occurrences"]
        and len({pin["normalized"] for pin in pins}) == len(pins) == len(plan["ledgers"]),
        "Duplicate inventory missed a frozen source shard or selected occurrence",
    )
    pairs = pa.Table.from_arrays([pa.array(ids, pa.binary(16)), pa.array(uuids, pa.binary(16))], schema=DUPLICATE_SCHEMA)
    parquet = work / "duplicates.parquet"
    pq.write_table(pairs, parquet, compression="zstd")
    inventory = work / "input-pins.json"
    inventory.write_bytes(stable_json(pins))
    artifacts = [("duplicates", parquet, MAX_DUPLICATE_BYTES), ("input_pins", inventory, 8 * MIB)]
    if unselected_pins:
        unselected = work / "unselected-duplicate-pins.json"
        unselected.write_bytes(stable_json(unselected_pins))
        artifacts.append(("unselected_duplicate_pins", unselected, 8 * MIB))
    parts = {}
    for name, path, cap in artifacts:
        pin = upload_content(path, prefix, path.name, cap)
        parts[name] = {"uri": pin.pop("path"), **pin}
    report = {
        "binding_sha256": binding,
        "duplicate_rows": len(ids),
        "duplicate_projected_bytes": total_bytes,
        "duplicate_shards": len(pins) + len(unselected_pins),
        "ledgers": len(pins),
        **parts,
    }
    publish_marker(marker, report)
    return report


def task_indices(tasks, count, index):
    require(0 <= index < tasks <= count, "Invalid identity task number")
    return list(range(index * count // tasks, (index + 1) * count // tasks))


def selected_bindings(plan, index, pin, duplicates, read_budget):
    uri = plan["ledgers"][index]
    require(pin["index"] == index and snapshot(uri) == pin["ledger_snapshot"], "Frozen ledger snapshot differs")
    ledger_bytes = int(pin["ledger_snapshot"]["size"])
    require(0 < ledger_bytes <= read_budget, "Selected ledger exceeds the remaining task byte budget")
    ledger = {
        "selection_marker": marker_for(uri),
        "selection_ledger": uri,
        "cluster_path": pin["normalized"],
        "ordered_occurrences_sha256": pin["ordered_occurrences_sha256"],
        "quality_counts": pin["quality_counts"],
        "selected_occurrences": pin["selected_occurrences"],
    }
    selected, main, _, marker_sha, ledger_sha = selected_ledger(
        plan, ledger, max_bytes=min(read_budget, plan.get("selection_ledger_cap_bytes", LEDGER_CAP))
    )
    require(
        marker_sha == pin["selection_marker_sha256"]
        and main == pin["normalized"]
        and snapshot(uri) == pin["ledger_snapshot"],
        "Ledger or completion marker changed",
    )
    require(snapshot(main) == pin["normalized_snapshot"], "Normalized main object differs from its pin")
    fs, key = filesystem_for(main)
    uuid_field = plan["uuid_field"]
    with fs.open(key, "rb", block_size=65_536, cache_type="none") as stream:
        parquet = pq.ParquetFile(stream, pre_buffer=False)
        projected = _column_bytes(parquet, {"id", uuid_field})
        require(
            projected <= min(MAX_LEDGER_MAIN_BYTES, read_budget - ledger_bytes) and parquet.metadata.num_rows <= 500_000,
            "Main shard exceeds budget",
        )
        normalized = parquet.read(columns=["id", uuid_field], use_threads=False).take(selected["normalized_row"])
    require(
        snapshot(main) == pin["normalized_snapshot"] and normalized["id"].equals(selected["id"]),
        "Selected positions differ from the pinned normalized IDs",
    )
    ids = parse_ids(selected["id"].to_pylist())
    main_uuids = parse_uuids(normalized[uuid_field].to_pylist())
    require(len(set(main_uuids)) == len(main_uuids), "Selected main UUID repeats within the ledger")
    main_rows = selected.num_rows
    positions, quality = selected["normalized_row"].to_pylist(), selected["quality_bucket"].to_pylist()
    duplicate_pairs, same_uuid = [], 0
    for i, (identity, main_uuid) in enumerate(zip(ids, main_uuids, strict=True)):
        for uuid in sorted(duplicates.get(identity, ())):
            if uuid == main_uuid:
                same_uuid += 1
            else:
                duplicate_pairs.append((i, uuid))
    ids.extend([ids[i] for i, _ in duplicate_pairs])
    positions.extend([positions[i] for i, _ in duplicate_pairs])
    quality.extend([quality[i] for i, _ in duplicate_pairs])
    uuids = main_uuids + [uuid for _, uuid in duplicate_pairs]
    table = pa.Table.from_arrays(
        [
            pa.array(data, type=field.type)
            for data, field in zip(
                (
                    uuids,
                    ids,
                    [index] * len(ids),
                    positions,
                    quality,
                    [True] * main_rows + [False] * len(duplicate_pairs),
                ),
                SCHEMA,
                strict=True,
            )
        ],
        schema=SCHEMA,
    )
    report = {
        "ledger_index": index,
        "selection_marker_sha256": marker_sha,
        "selection_ledger_sha256": ledger_sha,
        "normalized_projected_bytes": projected,
        "selected_main_rows": main_rows,
        "alternate_rows": len(duplicate_pairs),
        "same_uuid_alias_pairs": same_uuid,
        "quality_counts": pin["quality_counts"],
    }
    return table, report, projected + ledger_bytes


def partition_table(table):
    uuids = table["provider_uuid"].combine_chunks()
    raw = np.frombuffer(uuids.buffers()[1], dtype=np.uint8, count=len(uuids) * 16, offset=uuids.offset * 16)
    partitions = raw[::16] % PARTITIONS
    order = np.argsort(partitions, kind="stable")
    sorted_table = table.take(pa.array(order))
    counts = np.bincount(partitions, minlength=PARTITIONS)
    start = 0
    for partition, count in enumerate(counts):
        if count:
            yield partition, sorted_table.slice(start, int(count))
        start += int(count)


def extract_task(plan, binding, root, work, index, duplicate_sha, deadline):
    prefix = f"{root}/tasks/{index:05d}"
    marker = f"{prefix}/_complete.json"
    indices = task_indices(plan["tasks"], len(plan["ledgers"]), index)
    if object_exists(marker):
        report = json.loads(read_bytes(marker, MIB))
        require(
            report["binding_sha256"] == binding
            and report["task_index"] == index
            and report["ledger_indices"] == indices
            and report["duplicate_marker_sha256"] == duplicate_sha,
            "Existing identity task receipt differs from its assignment",
        )
        for part in report["parts"]:
            verify_payload(part, MAX_PAYLOAD_BYTES)
        return report
    duplicate = pinned_json(f"{root}/duplicates/_complete.json", duplicate_sha)
    require(
        duplicate["binding_sha256"] == binding and duplicate["duplicate_rows"] == plan["duplicate_rows"],
        "Duplicate universe differs from identity plan",
    )
    pin_ref = duplicate["input_pins"]
    pins = pinned_json(pin_ref["uri"], pin_ref["sha256"], 8 * MIB)
    pin = duplicate["duplicates"]
    path = work / "duplicates.parquet"
    download(pin["uri"], path, pin["size"], pin["sha256"], MAX_DUPLICATE_BYTES)
    table = pq.read_table(path, use_threads=False)
    require(
        table.schema.equals(DUPLICATE_SCHEMA) and table.num_rows == plan["duplicate_rows"], "Duplicate payload differs"
    )
    candidates = defaultdict(set)
    for row in table.to_pylist():
        candidates[row["id"]].add(row["provider_uuid"])
    writers, paths, part_rows = {}, {}, Counter()
    quality = Counter()
    reports = []
    total_bytes = total_rows = 0
    try:
        for ledger in indices:
            require(monotonic() < deadline, "Identity extraction reached task deadline")
            table, report, charge = selected_bindings(
                plan, ledger, pins[ledger], candidates, MAX_TASK_PROJECTED_BYTES - total_bytes
            )
            total_bytes += charge
            total_rows += table.num_rows
            require(
                total_bytes <= MAX_TASK_PROJECTED_BYTES and total_rows <= MAX_TASK_ROWS,
                "Identity extraction exceeded task row or projected byte budget",
            )
            reports.append(report)
            quality.update(report["quality_counts"])
            for partition, slice_ in partition_table(table):
                if partition not in writers:
                    paths[partition] = work / f"part-{partition:02d}.parquet"
                    writers[partition] = pq.ParquetWriter(paths[partition], SCHEMA, compression="zstd")
                writers[partition].write_table(slice_)
                part_rows[partition] += slice_.num_rows
    finally:
        for writer in writers.values():
            writer.close()
    main = sum(report["selected_main_rows"] for report in reports)
    alternatives = sum(report["alternate_rows"] for report in reports)
    require(
        main + alternatives == sum(part_rows.values()) == total_rows and main == sum(quality.values()),
        "Partition counts do not reconcile",
    )
    parts = []
    for partition, path in sorted(paths.items()):
        pin = upload_content(path, prefix, path.name, MAX_PAYLOAD_BYTES)
        parts.append({"partition": partition, "uri": pin.pop("path"), "rows": part_rows[partition], **pin})
    report = {
        "binding_sha256": binding,
        "task_index": index,
        "ledger_indices": indices,
        "selected_main_rows": main,
        "alternate_rows": alternatives,
        "quality_counts": dict(quality),
        "parts": parts,
        "projected_input_bytes": total_bytes,
        "duplicate_marker_sha256": duplicate_sha,
        "ledgers": reports,
    }
    publish_marker(marker, report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="stage", required=True)
    builder = commands.add_parser("prepare")
    builder.add_argument("--selection-dir", required=True, type=Path)
    builder.add_argument("--canary-config", required=True, type=Path)
    builder.add_argument("--output-root", required=True)
    builder.add_argument("--out", required=True, type=Path)
    builder.add_argument("--duplicate-footer-report", type=Path)
    builder.add_argument("--duplicate-footer-report-sha256")
    inspector = commands.add_parser("inspect-duplicates")
    inspector.add_argument("--plan", required=True)
    inspector.add_argument("--plan-sha256", required=True)
    inspector.add_argument("--out", required=True, type=Path)
    for name in ("duplicates", "extract"):
        worker = commands.add_parser(name)
        worker.add_argument("--plan", required=True)
        worker.add_argument("--plan-sha256", required=True)
        worker.add_argument("--canary-verification", required=True)
        worker.add_argument("--canary-verification-sha256", required=True)
        worker.add_argument("--work-seconds", type=int, required=True)
        if name == "extract":
            worker.add_argument("--duplicate-marker-sha256", required=True)
            worker.add_argument("--task-index", type=int)
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare(
            args.selection_dir,
            args.canary_config,
            args.output_root,
            args.out,
            footer_report=args.duplicate_footer_report,
            footer_report_sha256=args.duplicate_footer_report_sha256,
        )
        return
    if args.stage == "inspect-duplicates":
        inspect_duplicate_footers(pinned_json(args.plan, args.plan_sha256), args.out)
        return
    require(0 < args.work_seconds <= 7200, "Invalid task wall-time envelope")
    deadline = monotonic() + args.work_seconds
    plan = pinned_json(args.plan, args.plan_sha256)
    binding, root = verify_inputs(
        plan,
        args.plan_sha256,
        args.canary_verification,
        args.canary_verification_sha256,
        verify_summary=args.stage == "duplicates",
    )
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    with tempfile.TemporaryDirectory(prefix="hero-code-identities-") as directory:
        work = Path(directory)
        if args.stage == "duplicates":
            report = duplicate_stage(plan, binding, root, work, deadline)
        else:
            index = args.task_index
            if index is None:
                require(int(os.environ["IRIS_NUM_TASKS"]) == plan["tasks"], "Iris task count differs from plan")
                index = int(os.environ["IRIS_TASK_ID"].rsplit("/", 1)[1].split(":", 1)[0])
            report = extract_task(plan, binding, root, work, index, args.duplicate_marker_sha256, deadline)
    print(stable_json({"root": root, **{k: v for k, v in report.items() if k != "ledgers"}}).decode())


if __name__ == "__main__":
    main()
