# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Bind frozen Stack v3 ledgers and normalized identities for recovery."""

import argparse
import hashlib
import io
import json
import re
import sqlite3
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from iris.cluster.client.job_info import get_job_info
from rigging.filesystem.buckets import filesystem_for

from experiments.datakit.scripts.hero_row_locations.stack_v3 import frozen_selection as frozen
from experiments.datakit.scripts.hero_row_locations.stack_v3.reduce import (
    CLUSTER,
    EXPECTED_OCCURRENCES,
    EXPECTED_QUALITY_COUNTS,
    read_bounded,
    read_pinned,
)

EXPECTED_QUALITIES = {str(bucket): count for bucket, count in EXPECTED_QUALITY_COUNTS.items()}
CHECKPOINT_SHARDS = 128
MAX_PLAN_BYTES = 24 * 1024**2
MAX_CHECKPOINT_BYTES = 4 * 1024**2
MAX_PROJECTED_IDENTITY_BYTES = 12 * 1024**3
REQUEST_SCHEMA = pa.schema(
    [
        pa.field("id", pa.string(), nullable=False),
        pa.field("repo_id", pa.int64(), nullable=False),
        pa.field("commit_id", pa.string()),
        pa.field("normalized_shard", pa.string(), nullable=False),
        pa.field("normalized_row", pa.int64(), nullable=False),
        pa.field("quality_bucket", pa.int32(), nullable=False),
    ]
)


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def publish_json(destination, value):
    pending = destination.with_suffix(".tmp")
    pending.write_text(json.dumps(value, sort_keys=True, indent=2) + "\n")
    pending.replace(destination)


def bind_shard(name, ledger, normalized_root, budget, cluster):
    normalized = f"{normalized_root}/{name}"
    rows, evidence = frozen.read_ledger(ledger, normalized, cluster)
    identities, projected = frozen.read_normalized_identity(normalized, {row["normalized_row"] for row in rows}, budget)
    bound = []
    for row in rows:
        native = identities[row["normalized_row"]]
        repo = json.loads(row["source_id"]) if isinstance(row["source_id"], str) else row["source_id"]
        if (
            not re.fullmatch(r"[0-9a-f]{32}", row["id"])
            or row["id"] != native["id"]
            or type(repo) is not int
            or repo != native["source_id"]
        ):
            raise ValueError(f"Invalid or inconsistent frozen identity at {normalized}:{row['normalized_row']}")
        commit = native["commit_id"]
        if commit is not None and (not isinstance(commit, str) or not commit.strip()):
            raise ValueError(f"Invalid frozen commit at {normalized}:{row['normalized_row']}")
        bound.append(
            {
                "id": row["id"],
                "repo_id": repo,
                "commit_id": commit,
                "normalized_shard": normalized,
                "normalized_row": row["normalized_row"],
                "quality_bucket": row["quality_bucket"],
            }
        )
    return bound, evidence | {
        "normalized": normalized,
        "projected_identity_bytes": projected,
        "request_count": len(bound),
        "quality_counts": dict(Counter(str(row["quality_bucket"]) for row in bound)),
    }


def build_block(names, ledgers, normalized_root, budget, pool, binding):
    rows, shards = [], []
    cluster = binding.get("cluster", CLUSTER)
    for bound, evidence in pool.map(
        lambda name: bind_shard(name, ledgers[name], normalized_root, budget, cluster), names
    ):
        rows.extend(bound)
        shards.append(evidence)
    table = pa.Table.from_pylist(rows, schema=REQUEST_SCHEMA)
    with pa.BufferOutputStream() as output:
        pq.write_table(table, output, compression="zstd")
        raw = output.getvalue().to_pybytes()
    return {"binding": binding, "names": names, "parquet_sha256": frozen.sha256(raw), "shards": shards}, raw


def validate_selection(table, index_config, database):
    if table.num_rows != EXPECTED_OCCURRENCES:
        raise ValueError(f"Expected {EXPECTED_OCCURRENCES} frozen rows, found {table.num_rows}")
    quality_counts = Counter(str(value) for value in table["quality_bucket"].to_pylist())
    if quality_counts != EXPECTED_QUALITIES:
        raise ValueError(f"Frozen quality counts failed verification: {quality_counts}")
    actual = Counter(bytes.fromhex(value) for value in table["id"].to_pylist())
    with closing(sqlite3.connect(f"{database.as_uri()}?mode=ro", uri=True)) as index:
        expected = dict(index.execute("SELECT id, occurrences FROM selected"))
    if actual != expected or len(actual) != index_config["distinct_ids"]:
        raise ValueError("Frozen canonical hashes or multiplicities disagree with the selected index")
    return dict(quality_counts)


def plan_bytes(path, expected_sha):
    plan = json.loads(read_pinned(path, MAX_PLAN_BYTES, expected_sha))
    binding = plan["binding"]
    if binding["frozen_binding_script_sha256"] != binder_hash() or binding["prepare_sha256"] != file_hash(
        Path(__file__)
    ):
        raise ValueError("Plan differs from the verified preparation scripts")
    if "selection_seal" in binding:
        expected = plan["scope"]
        quality = Counter()
        for ledger in plan["ledgers"].values():
            quality.update(ledger["quality_counts"])
        if (
            sum(item["selected_occurrences"] for item in plan["ledgers"].values()) != expected["selected_occurrences"]
            or quality != expected["quality_counts"]
        ):
            raise ValueError("Plan differs from the frozen source totals")
        return plan
    if (
        binding["frozen_plan_sha256"] != frozen.PLAN_SHA256
        or binding["frozen_inventory_sha256"] != frozen.INVENTORY_SHA256
        or binding["frozen_index_sha256"] != frozen.SELECTED_INDEX_SHA256
        or binding["frozen_source_sha256"] != frozen.FROZEN_SOURCE_SHA256
        or plan["index"]["index_sha256"] != frozen.SELECTED_INDEX_SHA256
        or plan["index"]["selected_occurrences"] != EXPECTED_OCCURRENCES
        or sum(item["selected_occurrences"] for item in plan["ledgers"].values()) != EXPECTED_OCCURRENCES
        or plan["local_block_starts"]
    ):
        raise ValueError("Plan differs from the verified frozen ledger, index, or scripts")
    return plan


def make_sealed_plan(destination, selection_seal, inventory_uri):
    """Bind the current cluster's auditable source ledgers without another selected-index scan."""
    cluster, selected, normalized_root, ledgers = frozen.sealed_inputs(selection_seal, inventory_uri)
    plan = {
        "binding": {
            "selection_seal": selection_seal,
            "cluster": cluster,
            "prepare_sha256": file_hash(Path(__file__)),
            "frozen_binding_script_sha256": binder_hash(),
        },
        "scope": {key: selected[key] for key in ("selected_occurrences", "quality_counts")},
        "normalized_root": normalized_root,
        "ledgers": ledgers,
    }
    with destination.open("x") as stream:
        stream.write(json.dumps(plan, sort_keys=True, indent=2) + "\n")
    digest = file_hash(destination)
    plan_bytes(str(destination), digest)
    print(
        json.dumps(
            {
                "plan": str(destination),
                "sha256": digest,
                "ledgers": len(ledgers),
                "blocks": len(range(0, len(ledgers), CHECKPOINT_SHARDS)),
            }
        )
    )


def binder_hash():
    return file_hash(Path(frozen.__file__))


def make_plan(destination, plan_uri, inventory_uri, selected_index):
    source, normalized_root, ledgers = frozen.frozen_inputs(plan_uri, inventory_uri)
    index = {
        "index_path": selected_index,
        "index_sha256": frozen.SELECTED_INDEX_SHA256,
        "distinct_ids": EXPECTED_OCCURRENCES,
        "selected_occurrences": EXPECTED_OCCURRENCES,
    }
    binding = {
        "frozen_plan_sha256": frozen.PLAN_SHA256,
        "frozen_inventory_sha256": frozen.INVENTORY_SHA256,
        "frozen_source_sha256": source["manifest_sha256"],
        "frozen_index_sha256": index["index_sha256"],
        "prepare_sha256": file_hash(Path(__file__)),
        "frozen_binding_script_sha256": binder_hash(),
    }
    plan = {
        "binding": binding,
        "index": index,
        "normalized_root": normalized_root,
        "ledgers": ledgers,
        "local_block_starts": [],
    }
    with destination.open("x") as stream:
        stream.write(json.dumps(plan, sort_keys=True, indent=2) + "\n")
    digest = file_hash(destination)
    plan_bytes(str(destination), digest)
    print(
        json.dumps(
            {
                "plan": str(destination),
                "sha256": digest,
                "blocks": len(range(0, len(ledgers), CHECKPOINT_SHARDS)),
            }
        )
    )


def checkpoint_uri(prefix, start, extension):
    return f"{prefix.rstrip('/')}/blocks/{start:05d}.{extension}"


def read_block(prefix, start):
    raw = read_bounded(checkpoint_uri(prefix, start, "parquet"), MAX_CHECKPOINT_BYTES)
    marker = read_bounded(checkpoint_uri(prefix, start, "json"), MAX_CHECKPOINT_BYTES)
    return json.loads(marker), raw


def verify_block(block, raw, plan, expected_names, expected_binding):
    if (
        block["names"] != expected_names
        or block["binding"] != expected_binding
        or block["parquet_sha256"] != frozen.sha256(raw)
        or len(block["shards"]) != len(expected_names)
        or len(raw) > MAX_CHECKPOINT_BYTES
    ):
        raise ValueError(f"Request checkpoint did not match the block beginning {expected_names[0]}")
    table = pq.read_table(io.BytesIO(raw))
    if not table.schema.equals(REQUEST_SCHEMA):
        raise ValueError("Request checkpoint schema differs")
    table_rows = table.to_pylist()
    start = 0
    for name, shard in zip(expected_names, block["shards"], strict=True):
        ledger = plan["ledgers"][name]
        uri = f"{plan['normalized_root']}/{name}"
        count = ledger["selected_occurrences"]
        if (
            shard["normalized"] != uri
            or shard["ledger_uri"] != ledger["output"]
            or shard["ledger_order_sha256"] != ledger["ordered_occurrences_sha256"]
            or shard["request_count"] != count
            or shard["quality_counts"] != ledger["quality_counts"]
            or type(shard["projected_identity_bytes"]) is not int
            or not 0 <= shard["projected_identity_bytes"] <= 4 * frozen.MIB
        ):
            raise ValueError(f"Checkpoint evidence does not bind to frozen ledger {name}")
        digest = hashlib.sha256()
        qualities = Counter()
        previous = -1
        rows = table_rows[start : start + count]
        for row in rows:
            if row["normalized_shard"] != uri or row["normalized_row"] <= previous:
                raise ValueError(f"Checkpoint contains an invalid normalized coordinate in {name}")
            previous = row["normalized_row"]
            digest.update(json.dumps([row["id"], previous], separators=(",", ":")).encode() + b"\n")
            qualities[str(row["quality_bucket"])] += 1
        if (
            len(rows) != count
            or digest.hexdigest() != ledger["ordered_occurrences_sha256"]
            or qualities != ledger["quality_counts"]
        ):
            raise ValueError(f"Checkpoint Parquet does not match the frozen order or quality counts of {name}")
        start += count
    if start != table.num_rows:
        raise ValueError("Checkpoint contains extra frozen request rows")
    return table


def worker(plan, plan_sha, prefix, requested_starts, threads):
    names = sorted(plan["ledgers"])
    block_starts = range(0, len(names), CHECKPOINT_SHARDS)
    if requested_starts:
        if len(set(requested_starts)) != len(requested_starts) or set(requested_starts) - set(block_starts):
            raise ValueError("Worker explicitly requested an invalid block")
        starts = requested_starts
    else:
        job = get_job_info()
        if job is None or not 1 <= job.num_tasks <= 32:
            raise ValueError("Run with at most 32 Iris replicas or supply explicit block starts")
        starts = block_starts[job.task_index :: job.num_tasks]
    binding = plan["binding"] | {"request_plan_sha256": plan_sha, "worker_sha256": file_hash(Path(__file__))}
    budget = frozen.ProjectedReadBudget(1024 * frozen.MIB)
    ledgers = plan["ledgers"]
    with ThreadPoolExecutor(max_workers=threads) as pool:
        for start in starts:
            subset = names[start : start + CHECKPOINT_SHARDS]
            marker_uri = checkpoint_uri(prefix, start, "json")
            marker_fs, marker_key = filesystem_for(marker_uri)
            if marker_fs.exists(marker_key):
                marker, raw = read_block(prefix, start)
                verify_block(marker, raw, plan, subset, binding)
                budget.reserve(sum(item["projected_identity_bytes"] for item in marker["shards"]))
                print(json.dumps({"block": start, "reused": True}), flush=True)
                continue
            marker, raw = build_block(subset, ledgers, plan["normalized_root"], budget, pool, binding)
            verify_block(marker, raw, plan, subset, binding)
            data_uri = checkpoint_uri(prefix, start, "parquet")
            data_fs, data_key = filesystem_for(data_uri)
            data_fs.makedirs(str(Path(data_key).parent), exist_ok=True)
            if not data_fs.exists(data_key):
                data_fs.pipe_file(data_key, raw, mode="create")
            if frozen.sha256(read_bounded(data_uri, MAX_CHECKPOINT_BYTES)) != marker["parquet_sha256"]:
                raise ValueError(f"Request block failed storage readback: {start}")
            marker_raw = (json.dumps(marker, sort_keys=True, indent=2) + "\n").encode()
            marker_fs.pipe_file(marker_key, marker_raw, mode="create")
            print(
                json.dumps(
                    {
                        "block": start,
                        "shards": len(subset),
                        "rows": sum(item["request_count"] for item in marker["shards"]),
                        "projected_identity_bytes": sum(item["projected_identity_bytes"] for item in marker["shards"]),
                        "checkpoint": marker_uri,
                    }
                ),
                flush=True,
            )


def merge(plan, plan_sha, prefix, output):
    manifest = output.with_suffix(".json")
    if output.exists() or manifest.exists():
        raise FileExistsError(f"Choose a fresh request output path: {output}")
    names = sorted(plan["ledgers"])
    binding = plan["binding"]
    remote_binding = binding | {"request_plan_sha256": plan_sha, "worker_sha256": file_hash(Path(__file__))}
    blocks, chunks, shards = [], [], []
    for start in range(0, len(names), CHECKPOINT_SHARDS):
        subset = names[start : start + CHECKPOINT_SHARDS]
        marker_uri = checkpoint_uri(prefix, start, "json")
        marker, raw = read_block(prefix, start)
        chunks.append(verify_block(marker, raw, plan, subset, remote_binding))
        shards.extend(marker["shards"])
        blocks.append({"block_start": start, "marker": marker_uri, "parquet_sha256": marker["parquet_sha256"]})

    table = pa.concat_tables(chunks)
    projected = sum(item["projected_identity_bytes"] for item in shards)
    if projected > MAX_PROJECTED_IDENTITY_BYTES:
        raise ValueError("Combined normalized identity projection exceeds 12 GiB.")
    if "selection_seal" in binding:
        qualities = dict(Counter(map(str, table["quality_bucket"].to_pylist())))
        scope = plan["scope"]
        if table.num_rows != scope["selected_occurrences"] or qualities != scope["quality_counts"]:
            raise ValueError("Packed requests differ from the sealed occurrence or quality totals")
        distinct = int(pc.count_distinct(table["id"]).as_py())
    else:
        index = plan["index"]
        with TemporaryDirectory(prefix="stack-v3-request-selection-") as staging:
            raw = read_pinned(index["index_path"], 32 * frozen.MIB, binding["frozen_index_sha256"])
            database = Path(staging) / "selected.sqlite"
            database.write_bytes(raw)
            qualities = validate_selection(table, index, database)
        distinct = index["distinct_ids"]
    pending = output.with_suffix(".tmp")
    pq.write_table(table, pending, compression="zstd")
    if not pq.read_table(pending).equals(table):
        raise ValueError("Local request readback differs")
    sha256 = file_hash(pending)
    pending.replace(output)
    publish_json(
        manifest,
        {
            "verified_at_utc": datetime.now(UTC).isoformat(),
            **remote_binding,
            "request_count": table.num_rows,
            "distinct_canonical_ids": distinct,
            "frozen_ledger_count": len(names),
            "quality_counts": qualities,
            "repo_only_requests": table["commit_id"].null_count,
            "projected_normalized_identity_bytes": projected,
            "projected_normalized_identity_byte_limit": MAX_PROJECTED_IDENTITY_BYTES,
            "parquet": str(output),
            "parquet_sha256": sha256,
            "parquet_bytes": output.stat().st_size,
            "blocks": blocks,
            "shards": shards,
        },
    )
    print(json.dumps({"requests": table.num_rows, "sha256": sha256, "manifest": str(manifest)}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    planner = modes.add_parser("plan")
    planner.add_argument("--frozen-plan", required=True)
    planner.add_argument("--frozen-inventory", required=True)
    planner.add_argument("--selected-index", required=True)
    planner.add_argument("--output", type=Path, required=True)
    sealed = modes.add_parser("sealed-plan")
    sealed.add_argument("--selection-seal", required=True)
    sealed.add_argument("--selection-seal-sha256", required=True)
    sealed.add_argument("--frozen-inventory", required=True)
    sealed.add_argument("--output", type=Path, required=True)
    scanner = modes.add_parser("worker")
    scanner.add_argument("--block-start", type=int, action="append")
    scanner.add_argument("--threads", type=int, choices=[1, 2], default=2)
    merger = modes.add_parser("merge")
    merger.add_argument("--output", type=Path, required=True)
    for mode in (scanner, merger):
        mode.add_argument("--plan", required=True)
        mode.add_argument("--plan-sha256", required=True)
        mode.add_argument("--output-prefix", required=True)
    args = parser.parse_args()
    if args.mode == "plan":
        make_plan(args.output, args.frozen_plan, args.frozen_inventory, args.selected_index)
        return
    if args.mode == "sealed-plan":
        make_sealed_plan(
            args.output,
            {"uri": args.selection_seal, "sha256": args.selection_seal_sha256},
            args.frozen_inventory,
        )
        return
    plan = plan_bytes(args.plan, args.plan_sha256)
    if args.mode == "worker":
        worker(plan, args.plan_sha256, args.output_prefix, args.block_start, args.threads)
    else:
        merge(plan, args.plan_sha256, args.output_prefix, args.output.resolve())


if __name__ == "__main__":
    main()
