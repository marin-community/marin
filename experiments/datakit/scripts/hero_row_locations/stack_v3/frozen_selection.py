# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Verify and bind the frozen Stack v3 selection metadata."""

import hashlib
import io
import json
from collections import Counter
from pathlib import Path
from threading import Lock

import pyarrow.parquet as pq
from marin.datakit import partition_filename
from rigging.filesystem.buckets import filesystem_for

from experiments.datakit.scripts.hero_row_locations.stack_v3.reduce import (
    CLUSTER,
    MIB,
    SOURCE,
    read_bounded,
    read_pinned,
)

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


def read_ledger(ledger, normalized):
    marker_raw = read_bounded(ledger["completion_marker"], MIB)
    marker = json.loads(marker_raw)
    if (
        marker["target_cluster"] != CLUSTER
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
            or row["cluster_id"] != CLUSTER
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
