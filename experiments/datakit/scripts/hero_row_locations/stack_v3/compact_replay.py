# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Reconcile Stack v3 selections against original repository and commit witnesses."""

import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from iris.cluster.client.job_info import get_job_info

from experiments.datakit.scripts.hero_row_locations.compact_selection_keys import load_source_index
from experiments.datakit.scripts.hero_row_locations.nemotron_v21.uuid_index import (
    MIB,
    pinned_json,
    publish_marker,
    read_bytes,
    require,
    sha256,
    stable_json,
)
from experiments.datakit.scripts.hero_row_locations.software_heritage import compact_replay as partition_audit
from experiments.datakit.scripts.hero_row_locations.software_heritage.replay import read_table, write_table
from experiments.datakit.scripts.hero_row_locations.stack_v3 import compact_keys, compact_projection
from experiments.datakit.scripts.hero_row_locations.stack_v3.projection import PRIVATE
from experiments.datakit.scripts.hero_row_locations.stack_v3.reduce import SOURCE

PLAN_SCHEMA = "hero-stack-v3-compact-replay-plan-v1"
PARTITIONS = compact_keys.PARTITIONS
MAX_ARTIFACT = compact_keys.MAX_PART_BYTES
REPOSITORY_KEY = ["id", "repo_id"]
COMMIT_KEY = [*REPOSITORY_KEY, "commit_id"]
SELECTED_COORDINATE = ("ledger_index", "normalized_row")
ORIGINAL_COORDINATE = ("file_index", "file_row")


def prepare(selection: dict, provider_pin: dict, keys_root: str, output: str) -> dict:
    """Bind exact source, original rows, task receipts and per-cluster frozen counts."""
    source_index, index = load_source_index(selection["uri"], selection["sha256"], SOURCE)
    shards = index["shards"]
    provider = pinned_json(provider_pin["uri"], provider_pin["sha256"])
    file_rows, tasks = provider["file_rows"], provider["tasks"]
    require(
        provider["schema"] == compact_projection.SEAL_SCHEMA
        and provider["complete_provider_projection"] is True
        and len(tasks) == provider["binding"]["task_count"] > 0
        and len(file_rows) == provider["original_files"] > 0
        and sum(file_rows) == provider["original_rows"],
        "Stack v3 original projection is incomplete",
    )
    key_binding = json.loads(read_bytes(f"{keys_root}/task=00000/_complete.json", 2 * MIB))["binding"]
    key_tasks = key_binding["task_count"]
    require(
        key_binding["selection_seal"] == selection
        and key_binding["source_index"] == source_index
        and 0 < key_tasks <= len(shards)
        and keys_root.endswith(f"/binding={sha256(stable_json(key_binding))}"),
        "Stack v3 keys use a different frozen selection",
    )

    def read_keys(rank: int) -> dict:
        prefix = f"{keys_root}/task={rank:05d}"
        report = json.loads(read_bytes(prefix + "/_complete.json", 2 * MIB))
        ordinals = list(range(rank, len(shards), key_tasks))
        require(
            report["schema"] == compact_keys.SCHEMA
            and report["binding"] == key_binding
            and report["rank"] == rank
            and [item["ledger_index"] for item in report["ledgers"]] == ordinals,
            "Stack v3 keys omit a selection shard",
        )
        rows = 0
        for item, ordinal in zip(report["ledgers"], ordinals, strict=True):
            shard = shards[ordinal]
            counts = shard["selected_quality_counts"]
            require(
                item["marker_sha256"] == shard["marker_sha256"]
                and item["ledger_sha256"] == shard["output"]["sha256"]
                and item["selected_quality_counts"] == counts
                and item["rows"] == sum(sum(buckets.values()) for buckets in counts.values()),
                "Stack v3 key task changed frozen selection evidence",
            )
            rows += item["rows"]
        parts = partition_audit.checked_parts(report, prefix)
        require(sum(ref["rows"] for ref in parts.values()) == report["rows"] == rows, "Lost Stack v3 keys")
        return parts

    def read_provider(rank: int) -> dict:
        pin = tasks[rank]
        report = pinned_json(pin["uri"], pin["sha256"], 2 * MIB)
        require(
            report["schema"] == compact_projection.TASK_SCHEMA
            and report["binding"] == provider["binding"]
            and report["rank"] == rank
            and [item["index"] for item in report["files"]] == list(range(rank, len(file_rows), len(tasks)))
            and all(item["rows"] == file_rows[item["index"]] for item in report["files"]),
            "Stack v3 projection task omits original file coordinates",
        )
        parts = partition_audit.checked_parts(report, pin["uri"].removesuffix("/_complete.json"))
        require(
            sum(ref["rows"] for ref in parts.values()) == sum(v["eligible_rows"] for v in report["files"]), "Lost rows"
        )
        return parts

    with ThreadPoolExecutor(max_workers=12) as pool:
        key_parts = list(pool.map(read_keys, range(key_tasks)))
        provider_parts = list(pool.map(read_provider, range(len(tasks))))
    expected = Counter()
    for shard in shards:
        partition_audit.add_counts(expected, shard["selected_quality_counts"])
    return {
        "schema": PLAN_SCHEMA,
        "binding": {
            "source": SOURCE,
            "kind": "stack-v3-repository-content",
            "selection_seal": selection,
            "source_index": source_index,
            "provider_projection": provider_pin,
            "worker_sha256": sha256(Path(__file__).read_bytes()),
        },
        "root": output,
        "selected_occurrences": expected.total(),
        "quality_counts_by_cluster": partition_audit.nested_counts(expected),
        "normalized_rows": [shard["normalized_rows"] for shard in shards],
        "file_rows": file_rows,
        "provider_rows": provider["original_rows"],
        "projected_witnesses": provider["eligible_rows"],
        "parts": [
            {
                "keys": [task[key] for task in key_parts if key in task],
                "provider": [task[key] for task in provider_parts if key in task],
            }
            for key in map(str, range(PARTITIONS))
        ],
    }


def reconcile(
    selected: pa.Table, carrier: pa.Table, normalized_rows: list[int], file_rows: list[int]
) -> tuple[dict[str, pa.Table], dict]:
    """Match exact content and repository, using the frozen commit wherever it exists."""
    partition_audit.check_ordinals(selected, *SELECTED_COORDINATE, normalized_rows)
    partition_audit.check_ordinals(carrier, *ORIGINAL_COORDINATE, file_rows)
    known = selected.filter(pc.is_valid(selected["commit_id"]))
    unknown = selected.filter(pc.is_null(selected["commit_id"]))
    known_counts = carrier.group_by(COMMIT_KEY).aggregate([("file_row", "count")])
    unknown_counts = carrier.group_by(REPOSITORY_KEY).aggregate([("file_row", "count")])
    output_columns = [*selected.column_names, "file_row_count"]
    resolved = pa.concat_tables(
        [
            known.join(known_counts, keys=COMMIT_KEY, join_type="left outer").select(output_columns),
            unknown.join(unknown_counts, keys=REPOSITORY_KEY, join_type="left outer").select(output_columns),
        ]
    ).cast(selected.schema.append(pa.field("file_row_count", pa.int64())))
    matched = resolved.filter(pc.is_valid(resolved["file_row_count"]))
    missing = resolved.filter(pc.is_null(resolved["file_row_count"])).select(selected.column_names)
    known_hits = carrier.join(known.select(COMMIT_KEY), keys=COMMIT_KEY, join_type="left semi")
    unknown_hits = carrier.join(unknown.select(REPOSITORY_KEY), keys=REPOSITORY_KEY, join_type="left semi")
    additional = unknown_hits.join(
        known_hits.select(list(ORIGINAL_COORDINATE)), keys=list(ORIGINAL_COORDINATE), join_type="left anti"
    )
    matches = pa.concat_tables([known_hits, additional]).cast(carrier.schema)
    require(len(matched) + len(missing) == len(selected), "Stack v3 join changed frozen multiplicity")
    counts = {
        "selected_occurrences": len(selected),
        "matched_occurrences": len(matched),
        "unmatched_occurrences": len(missing),
        "projected_witnesses": len(carrier),
        "matched_physical_witnesses": len(matches),
        "ambiguous_matched_occurrences": pc.sum(pc.greater(matched["file_row_count"], 1).cast(pa.int64())).as_py() or 0,
        "matched_without_frozen_commit": matched["commit_id"].null_count,
        "matched_quality_counts_by_cluster": partition_audit.quality_counts(matched),
        "unmatched_quality_counts_by_cluster": partition_audit.quality_counts(missing),
    }
    return {
        "matched": matched.sort_by([(field, "ascending") for field in SELECTED_COORDINATE]),
        "missing": missing.sort_by([(field, "ascending") for field in SELECTED_COORDINATE]),
        "carrier": matches.sort_by([(field, "ascending") for field in ORIGINAL_COORDINATE]),
    }, counts


def read_parts(refs: list[dict], schema: pa.Schema, partition: int) -> pa.Table:
    require(sum(ref["size"] for ref in refs) <= 2 * 1024 * MIB, "Stack v3 partition input exceeds its byte allowance")
    with ThreadPoolExecutor(max_workers=8) as pool:
        tables = list(pool.map(lambda ref: read_table(ref, schema, MAX_ARTIFACT), refs))
    table = pa.concat_tables(tables) if tables else pa.Table.from_batches([], schema=schema)
    require(all(not table[name].null_count for name in table.column_names if name != "commit_id"), "Null key field")
    for chunk in table["id"].chunks:
        if len(chunk):
            raw = np.frombuffer(chunk.buffers()[1], np.uint8, count=len(chunk) * 16, offset=chunk.offset * 16)
            require(np.all(raw[::16] == partition), "Stack v3 key is in the wrong partition")
    return table


def replay_partition(plan: dict, digest: str, partition: int, work: Path, *, audit: bool) -> None:
    entry = plan["parts"][partition]
    selected = read_parts(entry["keys"], compact_keys.KEYS, partition)
    carrier = read_parts(entry["provider"], compact_projection.PROVIDER, partition)
    tables, counts = reconcile(selected, carrier, plan["normalized_rows"], plan["file_rows"])
    prefix = f"{plan['root']}/partition={partition:03d}"
    output = prefix + "/join.json"
    identity = {"plan_sha256": digest, "partition": partition, "counts": counts}
    if audit:
        raw = read_bytes(output, MIB)
        receipt = json.loads(raw)
        require(all(receipt[name] == value for name, value in identity.items()), "Stack v3 join counts changed")
        for name, table in tables.items():
            observed = read_table(receipt["artifacts"][name], table.schema, MAX_ARTIFACT)
            require(observed.equals(table), f"Stack v3 join readback differs for {name}")
        publish_marker(prefix + "/audit.json", {**identity, "join_sha256": sha256(raw)})
    else:
        artifacts = {
            name: write_table(table, work, name + ".parquet", prefix, MAX_ARTIFACT) for name, table in tables.items()
        }
        publish_marker(output, {**identity, "artifacts": artifacts})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="stage", required=True)
    compile_plan = commands.add_parser("prepare")
    for argument in ("selection", "projection"):
        compile_plan.add_argument(f"--{argument}", nargs=2, required=True, metavar=("URI", "SHA256"))
    compile_plan.add_argument("--keys-root", required=True)
    compile_plan.add_argument("--output-root", required=True)
    for stage in ("join", "audit", "seal"):
        action = commands.add_parser(stage)
        action.add_argument("--plan", nargs=2, required=True, metavar=("URI", "SHA256"))
    args = parser.parse_args()
    if args.stage == "prepare":
        require(args.output_root.startswith(PRIVATE), "Stack v3 locators require private regional storage")
        selection, projection = (
            dict(zip(("uri", "sha256"), pin, strict=True)) for pin in (args.selection, args.projection)
        )
        print(stable_json(prepare(selection, projection, args.keys_root, args.output_root.rstrip("/"))).decode())
        return
    plan_uri, plan_digest = args.plan
    plan = pinned_json(plan_uri, plan_digest, 32 * MIB)
    require(
        plan["schema"] == PLAN_SCHEMA
        and plan["binding"]["source"] == SOURCE
        and plan["binding"]["worker_sha256"] == sha256(Path(__file__).read_bytes())
        and plan["root"].startswith(PRIVATE)
        and len(plan["parts"]) == PARTITIONS,
        "Invalid Stack v3 replay plan",
    )
    if args.stage == "seal":
        receipt = partition_audit.seal(
            plan,
            plan_digest,
            coordinate_namespace="pinned_stack_v3_provider_parquet_zero_based_row",
            historical_repository_occurrence="exact_repository_and_known_commit_at_pinned_provider_snapshot",
        )
        print(json.dumps({"uri": receipt["uri"], "sha256": receipt["sha256"]}))
        return
    job = get_job_info()
    require(job is not None and 0 < job.num_tasks <= PARTITIONS, "Stack v3 replay requires a bounded Iris assignment")
    assert job is not None
    with TemporaryDirectory(prefix="stack-v3-compact-replay-") as work:
        for partition in range(job.task_index, PARTITIONS, job.num_tasks):
            replay_partition(plan, plan_digest, partition, Path(work), audit=args.stage == "audit")


if __name__ == "__main__":
    main()
