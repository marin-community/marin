# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Prove complete normalized sidecar placement against compact cluster selection."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pyarrow.parquet as pq
from iris.cluster.client.job_info import get_job_info
from rigging.filesystem.buckets import filesystem_for

from experiments.datakit.scripts.hero_row_locations import (
    compact_selection_keys,
    original_rows,
    source_provider_projection,
)
from experiments.datakit.scripts.hero_row_locations.nemotron_v21.uuid_index import (
    MIB,
    pinned_json,
    publish_marker,
    read_bytes,
    require,
    sha256,
    snapshot,
    stable_json,
)
from experiments.datakit.scripts.hero_row_locations.original_rows_sidecars import SHARD, check_placement
from experiments.datakit.store.normalized_provider_uuids import _column_bytes

TASK_SCHEMA = "hero-compact-sidecar-audit-task-v1"
SEAL_SCHEMA = "hero-compact-sidecar-audit-seal-v1"
MAX_ID_PROJECTION_BYTES = 64 * MIB


def audit_shard(carrier: dict, shard: dict, ledger_index: int, shard_count: int) -> dict:
    """Check one selected shard and its entire exact-duplicate branch."""
    normalized = shard["normalized_path"]
    directory, basename = normalized.rsplit("/", 1)
    found = SHARD.fullmatch(basename)
    require(
        found is not None
        and directory == carrier["normalized_main_output_dir"].rstrip("/")
        and int(found[2]) == shard_count,
        "Compact source index must contain every exact normalization shard",
    )
    assert found is not None
    physical_shard = int(found[1])
    compact = compact_selection_keys.read_ledger(shard)
    check_placement((value.hex() for value in compact["id"].to_pylist()), physical_shard, shard_count)
    path = carrier["normalized_duplicate_output_dir"].rstrip("/") + "/" + basename
    before = snapshot(path)
    fs, key = filesystem_for(path)
    rows = 0
    with fs.open(key, "rb", block_size=64 * 1024, cache_type="none") as stream:
        duplicate = pq.ParquetFile(stream, pre_buffer=False)
        require(_column_bytes(duplicate, {"id"}) <= MAX_ID_PROJECTION_BYTES, "Duplicate ID projection exceeds budget")
        for batch in duplicate.iter_batches(columns=["id"], batch_size=16_384, use_threads=False):
            check_placement(batch.column(0).to_pylist(), physical_shard, shard_count)
            rows += batch.num_rows
        require(rows == duplicate.metadata.num_rows, "Duplicate projection omitted physical rows")
    require(snapshot(path) == before, "Normalized duplicate input changed during audit")
    return {
        "ledger": ledger_index,
        "shard": physical_shard,
        "marker_sha256": shard["marker_sha256"],
        "ledger_sha256": shard["output"]["sha256"],
        "selected_rows": len(compact),
        "duplicate_rows": rows,
        "duplicate_pin": before,
    }


def audit_task(carrier: dict, index: dict, binding: dict, rank: int, root: str) -> dict:
    """Audit a deterministic subset of all normalization shards, including empty selections."""
    total = len(index["shards"])
    require(0 <= rank < binding["task_count"] <= total, "Invalid compact audit rank")
    receipt = {
        "schema": TASK_SCHEMA,
        "binding": binding,
        "rank": rank,
        "ledgers": [
            audit_shard(carrier, index["shards"][ledger], ledger, total)
            for ledger in range(rank, total, binding["task_count"])
        ],
    }
    publish_marker(f"{root}/task={rank:05d}/_complete.json", receipt)
    return receipt


def seal_audit(index: dict, binding: dict, expected_duplicates: int, root: str) -> dict:
    """Require exact artifact and compact-ledger coverage before sealing."""
    shards = index["shards"]
    task_count = binding["task_count"]

    def check(rank):
        path = f"{root}/task={rank:05d}/_complete.json"
        raw = read_bytes(path, 2 * MIB)
        result = json.loads(raw)
        require(
            result["schema"] == TASK_SCHEMA
            and result["binding"] == binding
            and result["rank"] == rank
            and [row["ledger"] for row in result["ledgers"]] == list(range(rank, len(shards), task_count)),
            "Sidecar task receipt omits or repeats normalized shards",
        )
        return {"path": path, "sha256": sha256(raw), "size": len(raw)}, result["ledgers"]

    with ThreadPoolExecutor(max_workers=12) as pool:
        tasks = list(pool.map(check, range(task_count)))
    rows = sorted((row for _, group in tasks for row in group), key=lambda row: row["ledger"])
    require(
        sorted(item["shard"] for item in rows) == list(range(len(shards)))
        and sum(item["duplicate_rows"] for item in rows) == expected_duplicates
        and all(
            row["marker_sha256"] == shard["marker_sha256"]
            and row["ledger_sha256"] == shard["output"]["sha256"]
            and row["selected_rows"]
            == sum(sum(buckets.values()) for buckets in shard["selected_quality_counts"].values())
            for row, shard in zip(rows, shards, strict=True)
        ),
        "Sidecar proof differs from exact artifact totals or compact shard bytes",
    )
    receipt = {
        "schema": SEAL_SCHEMA,
        "binding": binding,
        "duplicate_shards_audited": len(shards),
        "duplicate_rows_audited": expected_duplicates,
        "selected_rows_audited": sum(row["selected_rows"] for row in rows),
        "all_sidecar_rows_in_exact_id_shard": True,
        "all_selected_rows_in_exact_id_shard": True,
        "tasks": [pin for pin, _ in tasks],
    }
    publish_marker(root + "/_complete.json", receipt)
    return receipt


def main() -> None:
    """Run a compact sidecar partition or seal its independent proof."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("audit", "seal"))
    parser.add_argument("--selection-seal", required=True)
    parser.add_argument("--selection-seal-sha256", required=True)
    parser.add_argument("--provider-plan", required=True)
    parser.add_argument("--provider-plan-sha256", required=True)
    parser.add_argument("--legacy-config", type=Path)
    parser.add_argument("--normalized-artifact-sha256", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--task-count", type=int, required=True)
    parser.add_argument("--rank", type=int)
    args = parser.parse_args()
    require(args.output_root.startswith(original_rows.PRIVATE), "Compact sidecar proof needs a private output root")
    carrier = source_provider_projection.load_carrier(args.provider_plan, args.provider_plan_sha256, args.legacy_config)
    source = carrier["source"]
    require(carrier["kind"] == "native-uuid", "Expected a native provider identity source")
    index_pin, index = compact_selection_keys.load_source_index(args.selection_seal, args.selection_seal_sha256, source)
    artifact_uri = carrier["normalized_main_output_dir"].removesuffix("/outputs/main") + "/.artifact.json"
    artifact = pinned_json(artifact_uri, args.normalized_artifact_sha256)
    artifact = artifact.get("result", artifact)
    require(
        artifact["main_output_dir"] == carrier["normalized_main_output_dir"]
        and artifact["dup_output_dir"] == carrier["normalized_duplicate_output_dir"],
        "Normalized artifact does not bind both audited source branches",
    )
    binding = {
        "source": source,
        "task_count": args.task_count,
        "selection_seal_sha256": args.selection_seal_sha256,
        "source_index_sha256": index_pin["sha256"],
        "normalized_artifact_sha256": args.normalized_artifact_sha256,
        "worker_sha256": sha256(Path(__file__).read_bytes()),
    }
    root = f"{args.output_root.rstrip('/')}/binding={sha256(stable_json(binding))}"
    if args.stage == "seal":
        receipt = seal_audit(index, binding, artifact["counters"].get("normalize/duplicate_records_out", 0), root)
        print(json.dumps({"path": root + "/_complete.json", "sha256": sha256(stable_json(receipt))}))
        return
    rank = args.rank
    if rank is None:
        job = get_job_info()
        require(job is not None and job.num_tasks == args.task_count, "Iris tasks differ from the compact sidecar plan")
        assert job is not None
        rank = job.task_index
    audit_task(carrier, index, binding, rank, root)


if __name__ == "__main__":
    main()
