# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Join and audit digest-pinned Nemotron Code row locations."""

import argparse
import io
import json
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow as pa
import pyarrow.parquet as pq
from iris.cluster.client.job_info import get_job_info
from rigging.filesystem.buckets import filesystem_for

from experiments.datakit.scripts.hero_row_locations.nemotron_code.join_partition import (
    BINDING_FIELDS,
    PARTITIONS,
    PROVIDER_FIELDS,
    audit_partition,
    join_partition,
)
from experiments.datakit.scripts.hero_row_locations.nemotron_code.project import provider_inventory_identity
from experiments.datakit.scripts.hero_row_locations.nemotron_v21.uuid_index import (
    MIB,
    pinned_json,
    read_bytes,
    require,
    sha256,
    stable_json,
    upload_content,
)

QA_SOURCE = "nemotron_code_v2/synthetic_question_answering"
PLAN_SCHEMA = "hero-nemotron-code-join-plan-v1"
QA_PLAN_SCHEMA = "hero-cluster13-qa-join-plan-v1"
SOURCE_SCHEMA = "hero-nemotron-code-audited-row-locations-v1"
QA_SOURCE_SCHEMA = "hero-cluster13-qa-audited-row-locations-v1"
IDENTITY_SCHEMA = "hero-nemotron-code-identity-plan-v1"
QA_IDENTITY_SCHEMA = "hero-cluster13-qa-identity-plan-v1"
CANARY_SCHEMA = "hero-nemotron-code-provider-canary-readback-v1"
QA_CANARY_SCHEMA = "hero-cluster13-qa-provider-canary-readback-v1"
PROVIDER_SCHEMA = "hero-nemotron-code-physical-uuid-projection-v1"
QA_PROVIDER_SCHEMA = "hero-cluster13-qa-physical-uuid-projection-v1"
QA_UUID_FIELD = "nemotron_pretraining_id"
PRIVATE = "s3://marin-us-east-02a/marin/user/"
MAX_PLAN = 8 * MIB
PART_MAX = 640 * MIB
DIGEST = re.compile(r"[0-9a-f]{64}")


def control(path, cap=MIB):
    raw = read_bytes(path, cap)
    return json.loads(raw), {"uri": path, "sha256": sha256(raw)}


def collect_parts(value, prefix, expected, grouped):
    indexes = [part["partition"] for part in value["parts"]]
    require(indexes == sorted(set(indexes)), "Duplicate or unordered partition list")
    require(sum(part["rows"] for part in value["parts"]) == expected, "Input marker partition totals differ")
    for part in value["parts"]:
        require(
            set(part) == {"partition", "uri", "sha256", "size", "rows"}
            and 0 <= part["partition"] < PARTITIONS
            and part["uri"].startswith(prefix + "/")
            and DIGEST.fullmatch(part["sha256"])
            and 0 < part["size"] <= PART_MAX
            and part["rows"] > 0,
            "Invalid partition object pin",
        )
        grouped[part["partition"]].append(part)


def prepare(args: argparse.Namespace) -> None:
    """Reconcile original file and frozen selection manifests into a pinned join plan."""
    identity = pinned_json(args.identity_plan, args.identity_plan_sha256, MAX_PLAN)
    inventory = pinned_json(args.inventory, args.inventory_sha256)
    canary = pinned_json(args.canary, args.canary_sha256)
    source, cluster = identity["source"], identity["target_cluster"]
    qa = (source, cluster) == (QA_SOURCE, 13)
    identity_schema = identity["schema"]
    legacy_identity = qa and identity_schema == QA_IDENTITY_SCHEMA
    uuid_field = QA_UUID_FIELD if legacy_identity else identity["uuid_field"]
    provider_uuid_field = identity.get("provider_uuid_field", uuid_field)
    selected = identity["selected_occurrences"]
    files = inventory["files"]
    projection_cluster = inventory["target_cluster"]
    legacy_qa_projection = (source, projection_cluster) == (QA_SOURCE, 13)
    physical_identity = provider_inventory_identity(inventory)
    expected_physical_identity = identity.get("provider_inventory_identity")
    require(
        expected_physical_identity == physical_identity
        or (expected_physical_identity is None and projection_cluster == cluster),
        "Provider projection does not match the frozen physical input inventory",
    )
    provider_total_rows = inventory["provider_total_rows"]
    scoped_canary = canary["schema"] == CANARY_SCHEMA and canary["source"] == source and canary["cluster"] == cluster
    require(
        (identity_schema == IDENTITY_SCHEMA or legacy_identity)
        and source == inventory["source"]
        and type(projection_cluster) is int
        and projection_cluster >= 0
        and inventory["status"] == "historical_pins_verified"
        and inventory.get("provider_uuid_field", provider_uuid_field) == provider_uuid_field
        and 0 < identity["tasks"] <= len(identity["ledgers"])
        and identity["partitions"] == PARTITIONS
        and selected > 0
        and sum(identity["quality_counts"].values()) == selected
        and files
        and sum(item["raw_rows"] for item in files) == provider_total_rows
        and len({item["path"] for item in files}) == len(files)
        and (scoped_canary or (qa and canary["schema"] == QA_CANARY_SCHEMA))
        and canary["completed_one_file"] is True
        and canary["read_back_outputs"] == 3
        and canary["config_sha256"] == identity["canary_config_sha256"]
        and 0 < canary["selected_occurrences_with_primary_in_file"] <= selected
        and DIGEST.fullmatch(canary["receipt_sha256"]),
        "Freeze, inventory, or independent canary gate differs",
    )
    bind = sha256(
        stable_json(
            {
                "plan_sha256": args.identity_plan_sha256,
                "canary_readback_sha256": args.canary_sha256,
                "canary_receipt_sha256": canary["receipt_sha256"],
            }
        )
    )
    identity_root = f"{identity['output_root']}/binding={bind}"
    for root in (identity_root, args.provider_root, args.output_root):
        require(root.startswith(PRIVATE), "Join inputs and outputs must be in private East storage")

    duplicate_uri = f"{identity_root}/duplicates/_complete.json"
    duplicate = pinned_json(duplicate_uri, args.duplicate_marker_sha256)
    require(
        duplicate["binding_sha256"] == bind
        and duplicate["duplicate_rows"] == identity["duplicate_rows"]
        and duplicate["ledgers"] == len(identity["ledgers"]),
        "Duplicate receipt differs from extraction binding",
    )
    ref = duplicate["input_pins"]
    frozen_ledgers = pinned_json(ref["uri"], ref["sha256"], MAX_PLAN)
    require(len(frozen_ledgers) == len(identity["ledgers"]), "Incomplete pinned ledger inventory")

    source_parts = [[] for _ in range(PARTITIONS)]
    physical_parts = [[] for _ in range(PARTITIONS)]
    provider_pins, identity_pins, ledgers = [], [], []
    quality = Counter()
    provider_rows = []
    for file_index, expected in enumerate(files):
        prefix = f"{args.provider_root}/providers/file={file_index:06d}"
        report, pin = control(prefix + "/_complete.json")
        provider_schema = report["schema"]
        require(
            (provider_schema == PROVIDER_SCHEMA or (legacy_qa_projection and provider_schema == QA_PROVIDER_SCHEMA))
            and report["complete_provider_file"] is True
            and report["text_read"] is False
            and report["source"] == source
            and report["cluster"] == projection_cluster
            and report["provider_uuid_field"] == provider_uuid_field
            and report["partitions"] == PARTITIONS
            and report["inventory_sha256"] == args.inventory_sha256
            and report["file_index"] == expected["file_index"] == file_index
            and expected["raw_rows"] > 0
            and report["provider_rows"] == expected["raw_rows"]
            and report["provider_uri"] == expected["path"]
            and report["provider_snapshot"] == expected["provider_snapshot"]
            and report["historical_marker_sha256"] == expected["historical_marker_sha256"],
            f"Original provider receipt differs for file {file_index}",
        )
        provider_rows.append(report["provider_rows"])
        collect_parts(report, prefix, report["provider_rows"], physical_parts)
        provider_pins.append(pin)
    for task in range(identity["tasks"]):
        prefix = f"{identity_root}/tasks/{task:05d}"
        report, pin = control(prefix + "/_complete.json")
        require(
            report["task_index"] == task
            and report["binding_sha256"] == bind
            and report["duplicate_marker_sha256"] == args.duplicate_marker_sha256,
            f"Selection binding receipt differs for task {task}",
        )
        require(
            report["ledger_indices"] == [item["ledger_index"] for item in report["ledgers"]]
            and report["selected_main_rows"] == sum(item["selected_main_rows"] for item in report["ledgers"])
            and report["alternate_rows"] == sum(item["alternate_rows"] for item in report["ledgers"])
            and report["selected_main_rows"] == sum(report["quality_counts"].values()),
            "Extraction coverage differs from per-ledger evidence",
        )
        for item in report["ledgers"]:
            ledger_index = item["ledger_index"]
            require(0 <= ledger_index < len(frozen_ledgers), "Invalid extracted ledger index")
            ledger = frozen_ledgers[ledger_index]
            require(
                ledger_index == ledger["index"]
                and item["selection_marker_sha256"] == ledger["selection_marker_sha256"]
                and item["selected_main_rows"] == ledger["selected_occurrences"]
                and item["quality_counts"] == ledger["quality_counts"],
                "Extracted ledger differs from frozen selection",
            )
        ledgers.extend(report["ledger_indices"])
        quality.update(report["quality_counts"])
        collect_parts(report, prefix, report["selected_main_rows"] + report["alternate_rows"], source_parts)
        identity_pins.append(pin)
    require(
        ledgers == list(range(len(frozen_ledgers)))
        and quality == identity["quality_counts"]
        and sum(quality.values()) == selected
        and sum(provider_rows) == provider_total_rows,
        "All provider and frozen selection inputs must reconcile before joining",
    )
    source_bytes = [sum(part["size"] for part in group) for group in source_parts]
    provider_bytes = [sum(part["size"] for part in group) for group in physical_parts]
    require(max(source_bytes) + max(provider_bytes) <= PART_MAX, "Planned compressed reads exceed per-partition cap")
    plan = {
        "schema": PLAN_SCHEMA,
        "cluster": cluster,
        "source": source,
        "selected_occurrences": selected,
        "quality_counts": dict(quality),
        "selection_seal": identity["selection_seal"],
        "canary": {"uri": args.canary, "sha256": args.canary_sha256},
        "provider_inventory_sha256": args.inventory_sha256,
        "provider_projection_cluster": projection_cluster,
        "provider_inventory_identity": physical_identity,
        "provider_rows": provider_rows,
        "provider_markers": provider_pins,
        "identity_plan_sha256": args.identity_plan_sha256,
        "identity_binding_sha256": bind,
        "identity_markers": identity_pins,
        "duplicate_marker": {"uri": duplicate_uri, "sha256": args.duplicate_marker_sha256},
        "root": args.output_root,
        "parts": [{"bindings": source_parts[i], "provider": physical_parts[i]} for i in range(PARTITIONS)],
    }
    raw = stable_json(plan)
    require(len(raw) <= MAX_PLAN, "Join plan exceeds bounded size")
    with args.out.open("xb") as stream:
        stream.write(raw)
    print(json.dumps({"plan": str(args.out), "sha256": sha256(raw), "partition_count": PARTITIONS}))


def read_part(pin):
    raw = read_bytes(pin["uri"], pin["size"])
    require(len(raw) == pin["size"] and sha256(raw) == pin["sha256"], "Partition payload digest differs")
    with pq.ParquetFile(io.BytesIO(raw), pre_buffer=False) as parquet:
        require(parquet.metadata.num_rows == pin["rows"], "Partition payload row count differs")
        return parquet.read(use_threads=False)


def gather(grouped, kind, fields, pool):
    tables = list(pool.map(read_part, grouped[kind]))
    return pa.concat_tables(tables) if tables else pa.Table.from_batches([], schema=pa.schema(fields))


def put_marker(uri, value):
    raw = stable_json(value)
    require(len(raw) <= MIB, "Marker exceeds bounded read size")
    fs, path = filesystem_for(uri)
    if not fs.exists(path):
        fs.pipe_file(path, raw, mode="create")
    require(read_bytes(uri, MIB) == raw, "Published marker differs on readback")


def load_join_plan(args: argparse.Namespace) -> dict:
    plan = pinned_json(args.plan, args.plan_sha256, MAX_PLAN)
    qa = (plan["source"], plan["cluster"]) == (QA_SOURCE, 13)
    require(
        (plan["schema"] == PLAN_SCHEMA or (qa and plan["schema"] == QA_PLAN_SCHEMA))
        and plan["root"].startswith(PRIVATE)
        and len(plan["parts"]) == PARTITIONS
        and 0 < len(plan["provider_rows"]) == len(plan["provider_markers"])
        and all(rows > 0 for rows in plan["provider_rows"])
        and 0 < plan["selected_occurrences"] == sum(plan["quality_counts"].values()),
        "Join plan does not bind a complete source scope",
    )
    return plan


def write_partition(args: argparse.Namespace, audit: bool) -> None:
    """Write or independently audit one partition of the pinned join."""
    plan = load_join_plan(args)
    index = args.partition
    if index is None:
        job = get_job_info()
        require(job is not None and job.num_tasks == PARTITIONS, f"Join requires {PARTITIONS} task assignments")
        index = job.task_index
    require(0 <= index < PARTITIONS, "Invalid partition index")
    prefix = f"{plan['root']}/binding={args.plan_sha256}/part={index:02d}"
    marker = f"{prefix}/_complete.json"
    parent = {"plan_sha256": args.plan_sha256, "partition": index}
    grouped = plan["parts"][index]
    pa.set_cpu_count(4)
    with ThreadPoolExecutor(max_workers=8) as pool:
        bindings = gather(grouped, "bindings", BINDING_FIELDS, pool)
        provider = gather(grouped, "provider", PROVIDER_FIELDS, pool)
    if audit:
        result, pin = control(marker)
        require(all(result[key] == value for key, value in parent.items()), "Join receipt binding mismatch")
        output = read_part(result["output"])
        summary = audit_partition(output, bindings, provider, index)
        require(summary == result["summary"], "Independently audited partition totals differ")
        receipt = {
            **parent,
            "part_marker": pin,
            "output": result["output"],
            "independent_coordinate_audit": True,
            "summary": summary,
        }
        put_marker(f"{prefix}/audit.json", receipt)
    else:
        output, summary = join_partition(bindings, provider, index, plan["provider_rows"])
        with TemporaryDirectory(prefix="hero-nemotron-code-join-") as work:
            path = Path(work) / "locations.parquet"
            pq.write_table(output, path, compression="zstd")
            pin = upload_content(path, prefix, path.name, PART_MAX)
        receipt = {**parent, "output": {"uri": pin.pop("path"), "rows": output.num_rows, **pin}, "summary": summary}
        put_marker(marker, receipt)
    print(stable_json(receipt).decode())


def seal(args: argparse.Namespace) -> None:
    """Reconcile all independently audited partitions and verify the sealed receipt."""
    plan = load_join_plan(args)
    root = f"{plan['root']}/binding={args.plan_sha256}"
    selected = plan["selected_occurrences"]
    sources, quality, counts = [], Counter(), Counter()
    for index in range(PARTITIONS):
        prefix = f"{root}/part={index:02d}"
        result, result_pin = control(f"{prefix}/_complete.json")
        audit, audit_pin = control(f"{prefix}/audit.json")
        summary = audit["summary"]
        require(
            audit["independent_coordinate_audit"] is True
            and audit["part_marker"] == result_pin
            and audit["output"] == result["output"]
            and audit["summary"] == result["summary"]
            and audit["plan_sha256"] == result["plan_sha256"] == args.plan_sha256
            and audit["partition"] == result["partition"] == summary["partition"] == index
            and result["output"]["rows"] == summary["main_physical_witnesses"] + summary["alternate_physical_witnesses"],
            "Join partition lacks its bound independent verification",
        )
        quality.update(summary["quality_counts"])
        counts.update({key: value for key, value in summary.items() if key not in {"quality_counts", "partition"}})
        sources.append({"partition": index, "join": result_pin, "audit": audit_pin, "output": result["output"]})
    require(
        counts["selected_main_occurrences"] == selected
        and quality == plan["quality_counts"]
        and sum(quality.values()) == selected,
        "Audited partitions do not reconcile to the frozen selection",
    )
    report = {
        "schema": QA_SOURCE_SCHEMA if plan["schema"] == QA_PLAN_SCHEMA else SOURCE_SCHEMA,
        "cluster": plan["cluster"],
        "source": plan["source"],
        "complete_source_locators": True,
        "complete_cluster": False,
        "provider_files": len(plan["provider_markers"]),
        "provider_rows": sum(plan["provider_rows"]),
        "quality_counts": dict(quality),
        "selected_occurrences": selected,
        "plan": {"uri": args.plan, "sha256": args.plan_sha256},
        "canary": plan["canary"],
        "selection_seal": plan["selection_seal"],
        "provider_inventory_sha256": plan["provider_inventory_sha256"],
        "partitions": sources,
        "counts": dict(counts),
    }
    uri = f"{root}/_complete.json"
    put_marker(uri, report)
    print(stable_json({"uri": uri, "sha256": sha256(stable_json(report)), "counts": dict(counts)}).decode())


def main() -> None:
    """Run a join preparation, partition, audit, or source seal stage."""
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    plan = sub.add_parser("prepare")
    for argument in (
        "identity-plan",
        "identity-plan-sha256",
        "inventory",
        "inventory-sha256",
        "canary",
        "canary-sha256",
        "duplicate-marker-sha256",
        "provider-root",
        "output-root",
    ):
        plan.add_argument(f"--{argument}", required=True)
    plan.add_argument("--out", required=True, type=Path)
    for mode in ("run", "audit", "seal"):
        worker = sub.add_parser(mode)
        worker.add_argument("--plan", required=True)
        worker.add_argument("--plan-sha256", required=True)
        if mode != "seal":
            worker.add_argument("--partition", type=int)
    args = parser.parse_args()
    if args.mode == "prepare":
        prepare(args)
    elif args.mode == "seal":
        seal(args)
    else:
        write_partition(args, audit=args.mode == "audit")


if __name__ == "__main__":
    main()
