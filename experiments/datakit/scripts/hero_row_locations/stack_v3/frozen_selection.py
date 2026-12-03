# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Verify and bind the frozen Stack v3 selection metadata."""

import hashlib
import io
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock

import pyarrow.parquet as pq
from marin.datakit import partition_filename
from rigging.filesystem.buckets import filesystem_for
from rigging.filesystem.storage_path import prefix_join

from experiments.datakit.scripts.hero_row_locations.coverage import SELECTION_SCHEMA, pinned_object
from experiments.datakit.scripts.hero_row_locations.stack_v3.reduce import (
    CLUSTER,
    MIB,
    SOURCE,
    read_bounded,
    read_pinned,
)
from experiments.datakit.scripts.metadata_cluster_selection import _digest

PLAN_SHA256 = "241258eac439933b9858a96a2c0b85743ffc837cffcf400e2a62ca27241785be"
INVENTORY_SHA256 = "10b24e2f7c6b750b901b7d7b18c49f3a85e34765cdb062b2675ee8faa55a380e"
SELECTED_INDEX_SHA256 = "fb340e6e7fda43f800ef310b477d2b78d90b188acd278a61bc742cf246c5cf2b"
FROZEN_SOURCE_SHA256 = "e8915c502276d77a0a492d5e6885e73a3646c2be159434c60087f2271f644a55"
LEDGER_COLUMNS = [
    "id",
    "source_id",
    "marin_source",
    "cluster_id",
    "normalized_shard",
    "normalized_row",
    "quality_bucket",
]
IDENTITY_COLUMNS = ["id", "source_id", "commit_id"]
FROZEN_PLAN_LIMIT = 128 * MIB
FROZEN_INVENTORY_LIMIT = 32 * MIB
SELECTION_REPORT_LIMIT = 8 * MIB


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def source_plan(plan_uri):
    plan = json.loads(read_pinned(plan_uri, FROZEN_PLAN_LIMIT, PLAN_SHA256))
    if plan["target_cluster"] != CLUSTER:
        raise ValueError("Frozen plan targets a different Hero cluster")
    (source,) = (row for row in plan["sources"] if row["marin_source"] == SOURCE)
    if source["manifest_sha256"] != FROZEN_SOURCE_SHA256:
        raise ValueError("Frozen Stack v3 source manifest changed")
    return source


def frozen_inputs(plan_uri, inventory_uri):
    source = source_plan(plan_uri)
    inventory = json.loads(read_pinned(inventory_uri, FROZEN_INVENTORY_LIMIT, INVENTORY_SHA256))
    (artifacts,) = (row for row in inventory["sources"] if row["marin_source"] == SOURCE)
    shard_count = artifacts["normalized_shard_count_hint"]
    ledgers = {Path(row["cluster_path"]).name: row for row in source["ledgers"]}
    if (
        len(ledgers) != len(source["ledgers"])
        or set(ledgers) != {partition_filename(i, shard_count) for i in range(shard_count)}
        or sum(row["selected_occurrences"] for row in ledgers.values()) != source["selected_occurrences"]
    ):
        raise ValueError("Frozen Stack v3 source plan does not cover the expected shards and occurrences")
    return source, artifacts["normalized_outputs"]["main_output_dir"], ledgers


def read_sealed_selection(selection_seal: dict) -> tuple[dict, dict, dict]:
    """Load the complete Stack v3 scope and its independent selection readback."""
    seal = json.loads(read_pinned(selection_seal["uri"], MIB, selection_seal["sha256"]))
    summary = pinned_object(seal, "selection-summary.json", FROZEN_INVENTORY_LIMIT)
    closure = pinned_object(seal, "selection-closure.json")
    proof = pinned_object(seal, "verification-summary.json")
    settings = pinned_object(seal, "selection-inputs.json")
    cluster = seal["cluster_id"]
    if (
        seal["schema"] != SELECTION_SCHEMA
        or seal["complete_frozen_selection"] is not True
        or summary["complete_cluster"] is not True
        or closure["verification_complete"] is not True
        or proof["complete"] is not True
        or cluster != summary["target_cluster"]
        or cluster != closure["target_cluster"]
        or cluster != proof["target_cluster"]
        or cluster != settings["cluster"]
        or len({seal["selection_semantic_sha256"], proof["selection_summary_sha256"], _digest(summary)}) != 1
        or proof["inventory_sha256"] != summary["inventory_sha256"]
        or proof["inventory_sha256"] != settings["selection_inventory_semantic_sha256"]
        or seal["selected_occurrences"] != proof["verified_occurrences"]
        or seal["verified_ledgers"] != proof["verified_shards"]
        or settings["task_count"] != proof["task_count"]
    ):
        raise ValueError("Selection seal, closure, and independent verification disagree")
    return seal, summary["sources"][SOURCE], closure


def selected_report_ledgers(
    task: int,
    task_count: int,
    selection_prefix: str,
    verification_prefix: str,
    cluster: int,
    inventory_sha256: str,
) -> list[dict]:
    """Read the Stack rows in a task report signed by its readback proof."""
    filename = f"task-{task:05d}-of-{task_count:05d}.json"
    report = json.loads(read_bounded(prefix_join(selection_prefix, filename), SELECTION_REPORT_LIMIT))
    proof = json.loads(read_bounded(prefix_join(verification_prefix, filename), SELECTION_REPORT_LIMIT))
    config = report["config"]
    if (
        report["complete"] is not True
        or report["sampled"]
        or config["task_index"] != task
        or proof["task_index"] != task
        or config["task_count"] != task_count
        or proof["task_count"] != task_count
        or config["target_cluster"] != cluster
        or proof["target_cluster"] != cluster
        or config["inventory_sha256"] != inventory_sha256
        or proof["inventory_sha256"] != inventory_sha256
        or proof["selection_report_sha256"] != _digest(report)
        or proof["verified_occurrences"] != report["selected_occurrences"]
    ):
        raise ValueError(f"Frozen selection task {task} disagrees with its readback proof")
    return [item for item in report["completed"] if item["source"] == SOURCE and item["status"] == "selected"]


def sealed_inputs(selection_seal: dict, inventory_uri: str) -> tuple[int, dict, str, dict]:
    """Pin every request ledger from the complete cluster selection by shard."""
    seal, selected, closure = read_sealed_selection(selection_seal)
    settings = pinned_object(seal, "selection-inputs.json")
    inventory = json.loads(
        read_pinned(inventory_uri, FROZEN_INVENTORY_LIMIT, settings["selection_inventory_byte_sha256"])
    )
    (source,) = (item for item in inventory["sources"] if item["marin_source"] == SOURCE)
    cluster = seal["cluster_id"]
    tasks = settings["task_count"]
    with ThreadPoolExecutor(max_workers=8) as pool:
        reports = pool.map(
            lambda task: selected_report_ledgers(
                task,
                tasks,
                closure["selection_output_prefix"],
                closure["verification_output_prefix"],
                cluster,
                settings["selection_inventory_semantic_sha256"],
            ),
            range(tasks),
        )
        items = [item for report in reports for item in report]
    ledgers = {Path(item["cluster_path"]).name: item for item in items}
    qualities = Counter()
    for item in items:
        qualities.update(item["quality_counts"])
    if (
        len(ledgers) != len(items)
        or len(items) != len(selected["ledgers"])
        or {item["output"] for item in items} != set(selected["ledgers"])
        or any(
            item["cluster_path"] != prefix_join(source["artifact_roots"]["cluster"], name)
            for name, item in ledgers.items()
        )
        or sum(item["selected_occurrences"] for item in items) != selected["selected_occurrences"]
        or qualities != selected["quality_counts"]
    ):
        raise ValueError("Frozen Stack v3 source ledgers, rows or quality buckets disagree with the sealed selection")
    return cluster, selected, source["normalized_outputs"]["main_output_dir"], ledgers


class ProjectedReadBudget:
    def __init__(self, limit):
        self.limit = limit
        self.used = 0
        self.lock = Lock()

    def reserve(self, estimated):
        with self.lock:
            if self.used + estimated > self.limit:
                raise ValueError("Combined frozen normalized identity projection exceeds its read limit")
            self.used += estimated


def read_normalized_identity(uri, requested, budget):
    fs, key = filesystem_for(uri)
    matches = {}
    with fs.open(key, "rb", block_size=64 * 1024, cache_type="none") as stream:
        parquet = pq.ParquetFile(stream, pre_buffer=False)
        offsets = iter(sorted(requested))
        next_offset = next(offsets, None)
        group_start = 0
        projection = 0
        for i in range(parquet.num_row_groups):
            if next_offset is None:
                break
            group = parquet.metadata.row_group(i)
            end = group_start + group.num_rows
            if next_offset < end:
                size = sum(
                    col.total_compressed_size
                    for j in range(group.num_columns)
                    if (col := group.column(j)).path_in_schema in IDENTITY_COLUMNS
                )
                projection += size
                if projection > 4 * MIB:
                    raise ValueError(f"Normalized identity projection exceeds shard limit: {uri}")
                budget.reserve(size)
                table = parquet.read_row_group(i, columns=IDENTITY_COLUMNS)
                while next_offset is not None and next_offset < end:
                    matches[next_offset] = table.slice(next_offset - group_start, 1).to_pylist()[0]
                    next_offset = next(offsets, None)
            group_start = end
        if next_offset is not None:
            raise ValueError(f"Normalized offset {next_offset} is outside {uri}")
    return matches, projection


def read_ledger(ledger, normalized, cluster=CLUSTER):
    marker_raw = read_bounded(ledger["completion_marker"], MIB)
    marker = json.loads(marker_raw)
    if (
        marker["target_cluster"] != cluster
        or marker["manifest"]["marin_source"] != SOURCE
        or marker["manifest"]["cluster"] != ledger["cluster_path"]
        or marker["manifest"]["normalized"] != normalized
        or marker["output"] != ledger["output"]
        or marker["ordered_occurrences_sha256"] != ledger["ordered_occurrences_sha256"]
        or marker["selected_occurrences"] != ledger["selected_occurrences"]
        or marker["quality_counts"] != ledger["quality_counts"]
    ):
        raise ValueError(f"Frozen ledger marker disagrees with the plan: {ledger['output']}")
    raw = read_bounded(ledger["output"], 2 * MIB)
    rows = pq.read_table(io.BytesIO(raw), columns=LEDGER_COLUMNS).to_pylist()
    digest = hashlib.sha256()
    qualities = Counter()
    previous = -1
    for row in rows:
        offset = row["normalized_row"]
        if (
            row["marin_source"] != SOURCE
            or row["cluster_id"] != cluster
            or row["normalized_shard"] != normalized
            or offset <= previous
        ):
            raise ValueError(f"Frozen ledger includes an invalid occurrence: {ledger['output']}")
        previous = offset
        digest.update(json.dumps([row["id"], offset], separators=(",", ":")).encode() + b"\n")
        qualities[str(row["quality_bucket"])] += 1
    if (
        len(rows) != ledger["selected_occurrences"]
        or digest.hexdigest() != ledger["ordered_occurrences_sha256"]
        or qualities != ledger["quality_counts"]
    ):
        raise ValueError(f"Frozen ledger counts, order or quality buckets disagree: {ledger['output']}")
    return rows, {
        "ledger_uri": ledger["output"],
        "ledger_payload_sha256": sha256(raw),
        "ledger_marker_sha256": sha256(marker_raw),
        "ledger_order_sha256": digest.hexdigest(),
    }
