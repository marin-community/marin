# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Project HPLT original row locations with an explicit quarantined-file scope."""

import argparse
import json
import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow as pa
import requests
from iris.cluster.client.job_info import get_job_info
from rigging.filesystem.buckets import filesystem_for

from experiments.datakit.scripts.hero_row_locations import (
    hplt_projection,
    hplt_projection_wave,
    original_rows,
    partitioned_projection,
    source_provider_projection,
)
from experiments.datakit.scripts.hero_row_locations.nemotron_v21.uuid_index import (
    MIB,
    pinned_json,
    publish_marker,
    read_bytes,
    require,
    sha256,
    stable_json,
)

PLAN_SCHEMA = "hero-hplt-v3-partial-original-file-inventory-plan-v1"
TASK_SCHEMA = "hero-hplt-v3-partial-provider-task-v1"
SEAL_SCHEMA = "hero-hplt-v3-partial-provider-projection-v1"
LOG = logging.getLogger(__name__)


def validate_plan(scope: dict, files: list[dict], file_root: str) -> None:
    """Recompute the exact included, excluded, reused and new file assignments."""
    excluded = scope["excluded_original_files"]
    excluded_by_index = {item["index"]: item for item in excluded}
    ranks = scope["assignments"]
    included = set(range(len(files))) - excluded_by_index.keys()
    require(
        scope["schema"] == PLAN_SCHEMA
        and scope["plan_status"] == "execution"
        and not scope["staged_capacity_originals_currently_owned_elsewhere"]
        and scope["provider_file_count_total"] == len(files)
        and scope["provider_file_count_included"] == len(included)
        and 0 < len(excluded) == len(excluded_by_index) == scope["provider_file_count_excluded"]
        and all(0 <= index < len(files) for index in excluded_by_index)
        and [item["rank"] for item in ranks] == list(range(scope["execution"]["ranks"]))
        and scope["expected_verified_original_raw_rows"] == sum(files[i]["rows"] for i in included)
        and scope["assigned_verified_original_bytes_total"] == sum(files[i]["max_bytes"] for i in included),
        "HPLT partial projection inventory changed",
    )
    for index, excluded_file in excluded_by_index.items():
        expected = files[index]
        pin = excluded_file["frozen_original_pin"]
        require(
            pin == expected["original_pin"]
            and excluded_file["historical_raw_rows"] == expected["rows"]
            and excluded_file["observed_live_transport_md5"] != pin["md5"]
            and excluded_file["state"] == "quarantined-upstream-checksum-mismatch",
            "HPLT quarantine provenance changed",
        )
    for task in ranks:
        rank = task["rank"]
        indices = [index for index in range(rank, len(files), len(ranks)) if index in included]
        reused = task["reused_pins"]
        reused_indices = {item["index"] for item in reused}
        require(
            task["provider_file_indices"] == indices
            and len(reused) == len(reused_indices)
            and reused_indices <= set(indices)
            and all(item["marker"]["path"] == f"{file_root}/file={item['index']:06d}/_complete.json" for item in reused)
            and task["expected_new_provider_body_bytes"]
            == sum(files[index]["max_bytes"] for index in set(indices) - reused_indices),
            "HPLT partial rank assignment or original byte limit changed",
        )
    require(
        scope["maximum_new_body_bytes_with_current_verified_receipts"]
        == sum(task["expected_new_provider_body_bytes"] for task in ranks),
        "HPLT partial task bytes exceed the exact new-read plan",
    )


def read_reused_file(pin: dict, file: dict, file_binding: str) -> tuple[pa.Table, dict]:
    """Read independently verified coordinates without a fallback to original data."""
    index = file["index"]
    receipt = pinned_json(pin["path"], pin["sha256"], MIB)
    expected = hplt_projection.validate_file_report(receipt, file, file_binding, pin["path"].rsplit("/", 1)[0])
    table = original_rows.read_table(receipt["payload"], original_rows.PROVIDER_SCHEMA, hplt_projection.MAX_FILE_PAYLOAD)
    offsets = table["file_row"].combine_chunks().to_numpy()
    require(
        len(table) == expected["projected_rows"]
        and all(not table[field].null_count for field in original_rows.PROVIDER_SCHEMA.names)
        and (table["file_index"].combine_chunks().to_numpy() == index).all()
        and (
            not len(offsets)
            or (0 <= offsets[0] <= offsets[-1] < expected["raw_rows"] and (offsets[1:] > offsets[:-1]).all())
        ),
        "Pinned HPLT original coordinate checkpoint changed",
    )
    return table, {"index": index, "marker_sha256": pin["sha256"], **expected}


def project_rank(plan: dict, binding: dict, root: str, file_root: str, task: dict, work: Path) -> None:
    """Partition one rank of the explicitly included original scope."""
    files = plan["provider_files"]
    reports = []
    rank = task["rank"]
    path = f"{root}/task={rank:05d}"
    marker = path + "/_complete.json"
    fs, key = filesystem_for(marker)
    require(not fs.exists(key), "HPLT partial rank already has a completed receipt")
    reused = {item["index"]: item["marker"] for item in task["reused_pins"]}
    with requests.Session() as session:

        def tables():
            for index in task["provider_file_indices"]:
                if index in reused:
                    table, report = read_reused_file(reused[index], files[index], binding["file_binding_sha256"])
                else:
                    table, report = hplt_projection.checkpoint_file(
                        plan, binding["file_binding_sha256"], file_root, index, work, canary=False, session=session
                    )
                reports.append(report)
                LOG.info("Verified HPLT partial rank %d file %d (%d original coordinates)", rank, index, len(table))
                yield table

        parts = partitioned_projection.write_partitioned_tables(
            tables(),
            work,
            path,
            schema=original_rows.PROVIDER_SCHEMA,
            key_column="provider_uuid",
            partitions=source_provider_projection.PARTITIONS,
            max_part_bytes=source_provider_projection.MAX_PART_BYTES,
        )
    publish_marker(marker, {"schema": TASK_SCHEMA, "binding": binding, "rank": rank, "files": reports, "parts": parts})


def seal_partial(plan: dict, scope: dict, binding: dict, root: str, file_root: str) -> dict:
    """Independently verify file proofs and seal an explicitly partial projection."""
    files = plan["provider_files"]

    def audit(task):
        rank = task["rank"]
        prefix = f"{root}/task={rank:05d}"
        path = prefix + "/_complete.json"
        raw = read_bytes(path, 2 * MIB)
        receipt = json.loads(raw)
        reports = receipt["files"]
        parts = receipt["parts"]
        require(
            raw == stable_json(receipt)
            and receipt["schema"] == TASK_SCHEMA
            and receipt["binding"] == binding
            and receipt["rank"] == rank
            and [report["index"] for report in reports] == task["provider_file_indices"]
            and sum(ref["rows"] for ref in parts.values()) == sum(report["projected_rows"] for report in reports),
            "HPLT partial rank receipt differs from its exact original assignment",
        )
        for report in reports:
            index = report["index"]
            file_prefix = f"{file_root}/file={index:06d}"
            file = pinned_json(file_prefix + "/_complete.json", report["marker_sha256"], MIB)
            expected = hplt_projection.validate_file_report(
                file, files[index], binding["file_binding_sha256"], file_prefix
            )
            require(
                all(report[field] == value for field, value in expected.items()), "HPLT partial original proof changed"
            )
        for bucket, part in parts.items():
            index = int(bucket)
            require(
                bucket == str(index)
                and 0 <= index < source_provider_projection.PARTITIONS
                and part["path"] == f"{prefix}/partition={index:03d}/sha256={part['sha256']}/part-{index:03d}.parquet"
                and 0 < part["size"] <= source_provider_projection.MAX_PART_BYTES
                and part["rows"] > 0,
                "HPLT partial coordinate partition identity changed",
            )
        return reports, {"path": path, "sha256": sha256(raw), "size": len(raw)}

    with ThreadPoolExecutor(max_workers=12) as pool:
        audited = list(pool.map(audit, scope["assignments"]))
    observed = sorted((item for files, _ in audited for item in files), key=lambda item: item["index"])
    omitted = {item["index"] for item in scope["excluded_original_files"]}
    projected = sum(item["projected_rows"] for item in observed)
    missing_eligible = scope["expected_frozen_provider_eligibility_rows_full"] - projected
    require(
        [item["index"] for item in observed] == [i for i in range(len(files)) if i not in omitted]
        and sum(item["raw_rows"] for item in observed) == scope["expected_verified_original_raw_rows"]
        and sum(item["read_bytes"] for item in observed) == scope["assigned_verified_original_bytes_total"]
        and 0 <= missing_eligible <= sum(files[index]["rows"] for index in omitted),
        "HPLT partial projection did not reconcile with the frozen original scope",
    )
    receipt = {
        "schema": SEAL_SCHEMA,
        "binding": binding,
        "complete_original_scope": False,
        "excluded_original_files": scope["excluded_original_files"],
        "projected_original_file_indices": [item["index"] for item in observed],
        "provider_rows": scope["expected_verified_original_raw_rows"],
        "projected_rows": projected,
        "frozen_eligible_rows_outside_verified_scope": missing_eligible,
        "provider_bytes_read": scope["assigned_verified_original_bytes_total"],
        "file_rows": [file["rows"] for file in files],
        "partitions": source_provider_projection.PARTITIONS,
        "tasks": [ref for _, ref in audited],
    }
    publish_marker(root + "/_complete.json", receipt)
    return receipt


def main() -> None:
    """Run or seal only a separately pinned, authorized partial HPLT source plan."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("scan", "seal"))
    parser.add_argument("--original-plan", required=True)
    parser.add_argument("--original-plan-sha256", required=True)
    parser.add_argument("--partial-plan", required=True)
    parser.add_argument("--partial-plan-sha256", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--maximum-new-provider-body-bytes", type=int)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    pa.set_cpu_count(2)
    pa.set_io_thread_count(2)
    root = args.output_root.rstrip("/")
    require(root.startswith(original_rows.PRIVATE), "HPLT partial output must stay private and regional")
    plan = hplt_projection.load_plan(args.original_plan, args.original_plan_sha256)
    scope = pinned_json(args.partial_plan, args.partial_plan_sha256, hplt_projection.MAX_PLAN)
    file_binding = hplt_projection_wave.file_binding(plan, args.original_plan_sha256)
    binding = {
        "source": plan["source"],
        "provider_inventory_sha256": source_provider_projection.provider_identity(plan),
        "original_plan_sha256": args.original_plan_sha256,
        "partial_plan_sha256": args.partial_plan_sha256,
        "file_binding_sha256": file_binding,
        "worker_sha256": sha256(Path(__file__).read_bytes()),
    }
    require(
        scope["source_plan_sha256"] == args.original_plan_sha256
        and scope["source_file_checkpoint_binding_sha256"] == file_binding
        and scope["expected_frozen_provider_eligibility_rows_full"] == plan["provider_eligibility"]["projected_rows"],
        "HPLT partial scope does not bind its exact full original inventory and eligibility",
    )
    file_root = f"{root}/binding={file_binding}/files"
    validate_plan(scope, plan["provider_files"], file_root)
    root += f"/partial/binding={sha256(stable_json(binding))}"
    if args.stage == "seal":
        sealed = seal_partial(plan, scope, binding, root, file_root)
        print(json.dumps({"path": root + "/_complete.json", "sha256": sha256(stable_json(sealed))}, sort_keys=True))
        return
    require(
        args.maximum_new_provider_body_bytes == scope["maximum_new_body_bytes_with_current_verified_receipts"],
        "HPLT partial scan requires its exact new original-body authorization",
    )
    job = get_job_info()
    require(job is not None and job.num_tasks == len(scope["assignments"]), "HPLT partial rank count changed")
    assert job is not None
    with TemporaryDirectory(prefix="hero-hplt-partial-") as temp:
        project_rank(plan, binding, root, file_root, scope["assignments"][job.task_index], Path(temp))


if __name__ == "__main__":
    main()
