# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Audit complete exact-normalization sidecar placement for native locator joins."""

import argparse
import json
import re
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from iris.cluster.client.job_info import get_job_info
from rigging.filesystem.buckets import filesystem_for
from zephyr.shard_keys import deterministic_hash

from experiments.datakit.scripts.hero_row_locations import original_rows
from experiments.datakit.scripts.hero_row_locations.nemotron_code.identity import marker_for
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
from experiments.datakit.store.normalized_provider_uuids import _column_bytes

SHARD = re.compile(r"part-(\d+)-of-(\d+)\.parquet")
AUDIT_SCHEMA = "hero-normalized-sidecar-placement-audit-v1"


def check_placement(ids, shard: int, shards: int) -> None:
    """Require every ID to route to its observed physical normalized shard."""
    require(
        all(isinstance(key, str) and len(key) == 32 and deterministic_hash(key) % shards == shard for key in ids),
        f"Canonical ID stored outside its exact shard {shard}/{shards}",
    )


def audit_ledger(plan: dict, index: int) -> dict:
    """Verify the selected IDs and all duplicate IDs for one normalized basename."""
    count = len(plan["ledgers"])
    uri = plan["ledgers"][index]
    marker_raw = read_bytes(marker_for(uri), MIB)
    marker = json.loads(marker_raw)
    main = marker["manifest"]["normalized"]
    directory, basename = main.rsplit("/", 1)
    parsed = SHARD.fullmatch(basename)
    require(
        directory == plan["normalized_main_output_dir"]
        and parsed is not None
        and int(parsed[2]) == count
        and marker["manifest"]["marin_source"] == plan["source"]
        and marker["target_cluster"] == plan["target_cluster"],
        "Frozen selection is not one ledger per exact-normalization shard",
    )
    assert parsed is not None
    shard = int(parsed[1])
    raw = read_bytes(uri, 8 * MIB)
    selected = pq.read_table(pa.BufferReader(raw), columns=["id", "normalized_shard"], use_threads=False)
    require(set(selected["normalized_shard"].to_pylist()) == {main}, "Selection names another normalized shard")
    check_placement(selected["id"].to_pylist(), shard, count)

    duplicate = f"{plan['normalized_duplicate_output_dir']}/{basename}"
    before = snapshot(duplicate)
    fs, key = filesystem_for(duplicate)
    rows = 0
    with fs.open(key, "rb", block_size=64 * 1024, cache_type="none") as stream:
        parquet = pq.ParquetFile(stream, pre_buffer=False)
        require(_column_bytes(parquet, {"id"}) <= 64 * MIB, "Duplicate ID projection exceeds its budget")
        if parquet.metadata.num_rows:
            for batch in parquet.iter_batches(columns=["id"], batch_size=16_384, use_threads=False):
                check_placement(batch.column(0).to_pylist(), shard, count)
                rows += batch.num_rows
        require(rows == parquet.metadata.num_rows, "Duplicate sidecar was not fully read")
    require(snapshot(duplicate) == before, "Duplicate sidecar changed while reading")
    return {
        "index": index,
        "shard": shard,
        "duplicate_pin": before,
        "duplicate_rows": rows,
        "selected_rows": len(selected),
        "marker_sha256": sha256(marker_raw),
        "ledger_sha256": sha256(raw),
    }


def audit_task(plan: dict, digest: str, base: str, rank: int, replicas: int, artifact_sha: str) -> None:
    rows = [audit_ledger(plan, i) for i in range(rank, len(plan["ledgers"]), replicas)]
    publish_marker(
        f"{base}/sidecar-placement/task={rank:05d}/_complete.json",
        {"plan_sha256": digest, "artifact_sha256": artifact_sha, "rank": rank, "ledgers": rows},
    )


def seal(plan: dict, digest: str, base: str, replicas: int, artifact: dict, artifact_sha: str) -> None:
    """Bind actual all-sidecar sharding evidence to the selected key inputs."""
    duplicate_count = artifact["counters"].get("normalize/duplicate_records_out", 0)
    observed: dict[int, dict] = {}
    for rank in range(replicas):
        audit = original_rows.control(f"{base}/sidecar-placement/task={rank:05d}", digest)
        require(
            audit["artifact_sha256"] == artifact_sha
            and audit["rank"] == rank
            and [row["index"] for row in audit["ledgers"]] == list(range(rank, len(plan["ledgers"]), replicas)),
            "Duplicate placement audit has missing or repeated ledgers",
        )
        observed.update((row["index"], row) for row in audit["ledgers"])
    count = len(plan["ledgers"])
    require(
        sorted(row["shard"] for row in observed.values()) == list(range(count))
        and sum(row["selected_rows"] for row in observed.values()) == plan["selected_occurrences"]
        and sum(row["duplicate_rows"] for row in observed.values()) == duplicate_count,
        "Sidecar placement audit differs from frozen normalized output counts",
    )
    expected = {}
    for rank in range(plan["key_tasks"]):
        report = original_rows.control(f"{base}/keys/task={rank:05d}", digest)
        expected.update((row["ledger"], (row["marker_sha256"], row["ledger_sha256"])) for row in report["ledgers"])
    actual = {index: (row["marker_sha256"], row["ledger_sha256"]) for index, row in observed.items()}
    require(expected == actual, "Independent placement audit names different frozen selected ledger bytes")
    report = {
        "schema": AUDIT_SCHEMA,
        "source": plan["source"],
        "cluster": plan["target_cluster"],
        "plan_sha256": digest,
        "normalized_artifact_sha256": artifact_sha,
        "duplicate_shards_audited": count,
        "duplicate_rows_audited": duplicate_count,
        "selected_rows_audited": plan["selected_occurrences"],
        "all_sidecar_rows_in_exact_id_shard": True,
        "all_selected_rows_in_exact_id_shard": True,
        "files_sha256": sha256(stable_json([observed[i] for i in range(count)])),
    }
    uri = base + "/sidecar-placement/_complete.json"
    publish_marker(uri, report)
    print(json.dumps({"uri": uri, "sha256": sha256(stable_json(report)), **report}))


def accept(plan: dict, base: str, artifact_sha: str, args: argparse.Namespace) -> None:
    """Create the consumer receipt that binds both native proofs by digest."""
    require(args.locator_seal_sha256 and args.placement_sha256, "Two independently pinned source proofs are required")
    locator_uri = base + "/_complete.json"
    placement_uri = base + "/sidecar-placement/_complete.json"
    locator = pinned_json(locator_uri, args.locator_seal_sha256)
    placement = pinned_json(placement_uri, args.placement_sha256)
    require(
        locator["schema"] == original_rows.SOURCE_SCHEMA
        and locator["identity_proof"] == "native-uuid"
        and locator["complete_source_locators"]
        and locator["selected_occurrences"]
        == locator["counts"]["selected_main_occurrences"]
        == plan["selected_occurrences"]
        and locator["quality_counts"] == plan["quality_counts"]
        and locator["provider_files"] == len(plan["provider_files"])
        and locator["selection_seal"] == plan["selection_seal"]
        and placement["schema"] == AUDIT_SCHEMA
        and placement["all_sidecar_rows_in_exact_id_shard"]
        and placement["all_selected_rows_in_exact_id_shard"]
        and placement["normalized_artifact_sha256"] == artifact_sha
        and placement["duplicate_shards_audited"] == len(plan["ledgers"])
        and placement["selected_rows_audited"] == plan["selected_occurrences"]
        and locator["source"] == placement["source"] == plan["source"]
        and locator["cluster"] == placement["cluster"] == plan["target_cluster"]
        and locator["plan_sha256"] == placement["plan_sha256"] == args.plan_sha256,
        "Original row-location and exhaustive normalized sidecar proofs disagree",
    )
    report = {
        **locator,
        "source_locator_seal": {"uri": locator_uri, "sha256": args.locator_seal_sha256},
        "normalized_sidecar_placement": {"uri": placement_uri, "sha256": args.placement_sha256},
    }
    uri = base + "/accepted-locators/_complete.json"
    publish_marker(uri, report)
    print(json.dumps({"marker": uri, "sha256": sha256(stable_json(report)), "report": report}))


def main() -> None:
    """Run or seal the all-sidecar exact ID placement audit."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("audit", "seal", "accept"))
    parser.add_argument("--plan", required=True)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--legacy-config", required=True, type=Path)
    parser.add_argument("--normalized-artifact-sha256", required=True)
    parser.add_argument("--audit-worker-sha256", required=True)
    parser.add_argument("--replicas", required=True, type=int)
    parser.add_argument("--locator-seal-sha256")
    parser.add_argument("--placement-sha256")
    args = parser.parse_args()
    plan = original_rows.load_plan(args.plan, args.plan_sha256, args.legacy_config)
    require(
        plan["kind"] == "native-uuid"
        and args.audit_worker_sha256 == sha256(Path(__file__).read_bytes())
        and 0 < args.replicas <= len(plan["ledgers"]),
        "Expected a pinned native sidecar audit",
    )
    artifact_uri = plan["normalized_main_output_dir"].removesuffix("/outputs/main") + "/.artifact.json"
    artifact = pinned_json(artifact_uri, args.normalized_artifact_sha256)
    artifact = artifact.get("result", artifact)
    require(
        artifact["main_output_dir"] == plan["normalized_main_output_dir"]
        and artifact["dup_output_dir"] == plan["normalized_duplicate_output_dir"],
        "Expected exact normalization branches in the pinned native artifact",
    )
    root = original_rows.source_root(plan, args.plan_sha256)
    if args.stage == "accept":
        accept(plan, root, args.normalized_artifact_sha256, args)
        return
    if args.stage == "seal":
        seal(plan, args.plan_sha256, root, args.replicas, artifact, args.normalized_artifact_sha256)
        return
    task = get_job_info()
    require(task is not None and task.num_tasks == args.replicas, "Iris rank does not match the frozen audit")
    assert task is not None
    audit_task(plan, args.plan_sha256, root, task.task_index, args.replicas, args.normalized_artifact_sha256)


if __name__ == "__main__":
    main()
