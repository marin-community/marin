# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Project all contributing HPLT originals with independently pinned ingress UUID order."""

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
    hplt_frozen_ingress as ingress,
)
from experiments.datakit.scripts.hero_row_locations import (
    hplt_partial_projection,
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

PLAN_SCHEMA = "hero-hplt-v3-frozen-ingress-original-coordinate-plan-v1"
TASK_SCHEMA = "hero-hplt-v3-frozen-ingress-original-coordinate-task-v1"
SEAL_SCHEMA = "hero-hplt-v3-frozen-ingress-original-coordinate-seal-v1"
MAX_PLAN_BYTES = 16 * MIB
LOG = logging.getLogger(__name__)


def verify_execution_plan(schedule: dict, original: dict, archives: dict[int, dict], file_root: str) -> None:
    """Recalculate every disjoint rank assignment and both source byte budgets."""
    tasks = schedule["assignments"]
    indices = sorted(index for task in tasks for index in task["indices"])
    deferred = schedule.get("deferred_original_indices", [])
    require(
        schedule["schema"] == PLAN_SCHEMA
        and deferred == sorted(set(deferred))
        and schedule["contributing_provider_indices"] == sorted(indices + deferred) == sorted(archives)
        and set(deferred).isdisjoint(indices)
        and [task["rank"] for task in tasks] == list(range(schedule["num_tasks"]))
        and schedule["scheduler_failure_retries"] == schedule["scheduler_preemption_retries"] == schedule["gpus"] == 0,
        "Unreviewed or overlapping HPLT frozen-ingress execution assignment",
    )
    for task in tasks:
        assigned = task["indices"]
        reused = {item["index"]: item for item in task["reused_original_markers"]}
        require(
            assigned == sorted(set(assigned))
            and len(reused) == len(task["reused_original_markers"])
            and reused.keys() <= set(assigned)
            and all(pin["path"] == f"{file_root}/file={index:06d}/_complete.json" for index, pin in reused.items())
            and task["maximum_new_original_body_bytes"]
            == sum(original["provider_files"][index]["max_bytes"] for index in assigned if index not in reused)
            and task["maximum_historical_uuid_body_bytes"]
            == sum(ingress.archived_id_body_budget(archives[index]) for index in assigned if index != 192),
            "HPLT frozen-ingress rank assignment changes an exact original or archive byte ceiling",
        )
    for name in ("maximum_new_original_body_bytes", "maximum_historical_uuid_body_bytes"):
        require(schedule[name] == sum(task[name] for task in tasks), "HPLT frozen-ingress byte caps differ by rank")
    require(
        schedule.get("deferred_historical_uuid_body_bytes", 0)
        == sum(ingress.archived_id_body_budget(archives[index]) for index in deferred),
        "HPLT deferred archive UUID allowance changed",
    )


def project_rank(
    original: dict, archives: dict, pilot: dict, task: dict, binding: dict, file_root: str, root: str, work: Path
) -> None:
    """Project checksummed originals, verify historical UUID parity, and partition the coordinates."""
    files = original["provider_files"]
    rank = task["rank"]
    prefix = f"{root}/task={rank:05d}"
    marker = prefix + "/_complete.json"
    fs, item = filesystem_for(marker)
    require(not fs.exists(item), "Frozen HPLT ingress rank already has its complete checkpoint")
    reused = {item["index"]: item for item in task["reused_original_markers"]}
    archive_fs = ingress.filesystem()
    reports = []
    with requests.Session() as session:

        def tables():
            for i in task["indices"]:
                archive = archives[i]
                if i in reused:
                    table, report = hplt_partial_projection.read_reused_file(
                        reused[i], files[i], binding["file_binding_sha256"]
                    )
                else:
                    table, report = hplt_projection.checkpoint_file(
                        original, binding["file_binding_sha256"], file_root, i, work, canary=False, session=session
                    )
                if i == 192:
                    require(
                        i in reused
                        and pilot["provider_file_index"] == i
                        and pilot["original_projection_checkpoint"]["path"] == reused[i]["path"]
                        and pilot["original_projection_checkpoint"]["sha256"] == report["marker_sha256"]
                        and pilot["historical_r2_uri"] == archive["uri"]
                        and pilot["historical_r2_etag"] == archive["etag"]
                        and pilot["historical_r2_footer_sha256"] == archive["footer_sha256"]
                        and pilot["completely_matching_ordered_uuid_rows"] == len(table) == archive["eligible_rows"],
                        "HPLT pilot parity belongs to different archival or original inputs",
                    )
                    order = pilot["ordered_id_sha256"]
                    body = 0
                else:
                    ids, body = ingress.archived_uuid_order(archive_fs, archive, work / "archive-id-only.parquet")
                    order = ingress.verify_original_order(table, ids, archive)
                reports.append({**report, "ordered_uuid_sha256": order, "historical_uuid_body_bytes": body})
                LOG.info("Verified HPLT original file %d against %d archived native UUIDs in order", i, len(table))
                yield table

        parts = partitioned_projection.write_partitioned_tables(
            tables(),
            work,
            prefix,
            schema=original_rows.PROVIDER_SCHEMA,
            key_column="provider_uuid",
            partitions=source_provider_projection.PARTITIONS,
            max_part_bytes=source_provider_projection.MAX_PART_BYTES,
        )
    require(
        sum(report["historical_uuid_body_bytes"] for report in reports) == task["maximum_historical_uuid_body_bytes"],
        "HPLT archive parity consumed different data from its exact UUID plan",
    )
    publish_marker(marker, {"schema": TASK_SCHEMA, "binding": binding, "rank": rank, "files": reports, "parts": parts})


def seal(original: dict, archives: dict, schedule: dict, binding: dict, file_root: str, root: str) -> dict:
    """Verify all contributing originals and retain every archive-empty exclusion."""
    files = original["provider_files"]

    def check(task):
        rank = task["rank"]
        prefix = f"{root}/task={rank:05d}"
        path = prefix + "/_complete.json"
        raw = read_bytes(path, 2 * MIB)
        receipt = json.loads(raw)
        reports = receipt["files"]
        require(
            raw == stable_json(receipt)
            and receipt["schema"] == TASK_SCHEMA
            and receipt["binding"] == binding
            and receipt["rank"] == rank
            and [report["index"] for report in reports] == task["indices"]
            and sum(report["projected_rows"] for report in reports)
            == sum(part["rows"] for part in receipt["parts"].values()),
            "HPLT frozen-ingress task differs from the exact original assignment",
        )
        for report in reports:
            i = report["index"]
            archive = archives[i]
            original_prefix = f"{file_root}/file={i:06d}"
            observed = pinned_json(original_prefix + "/_complete.json", report["marker_sha256"], MIB)
            expected = hplt_projection.validate_file_report(
                observed, files[i], binding["file_binding_sha256"], original_prefix
            )
            require(
                all(report[field] == value for field, value in expected.items())
                and report["projected_rows"] == archive["eligible_rows"]
                and report["historical_uuid_body_bytes"] == (0 if i == 192 else ingress.archived_id_body_budget(archive))
                and len(report["ordered_uuid_sha256"]) == 64,
                "Original HPLT coordinate or exact historical UUID order proof changed",
            )
        for name, part in receipt["parts"].items():
            bucket = int(name)
            require(
                name == str(bucket)
                and 0 <= bucket < source_provider_projection.PARTITIONS
                and part["path"] == f"{prefix}/partition={bucket:03d}/sha256={part['sha256']}/part-{bucket:03d}.parquet"
                and 0 < part["size"] <= source_provider_projection.MAX_PART_BYTES
                and part["rows"] > 0,
                "HPLT historical ingress coordinate partition identity changed",
            )
        return reports, {"path": path, "size": len(raw), "sha256": sha256(raw)}

    tasks = list(schedule["assignments"])
    deferred = schedule.get("deferred_original_indices", [])
    if deferred:
        tasks.append({"rank": len(tasks), "indices": deferred})
    with ThreadPoolExecutor(max_workers=12) as pool:
        ranked = list(pool.map(check, tasks))
    reports = sorted((item for group, _ in ranked for item in group), key=lambda item: item["index"])
    require(
        [item["index"] for item in reports] == sorted(archives)
        and sum(item["projected_rows"] for item in reports) == original["provider_eligibility"]["projected_rows"]
        and sum(item["read_bytes"] for item in reports) == schedule["exact_total_nonempty_original_bytes"]
        and sum(item["historical_uuid_body_bytes"] for item in reports)
        == schedule["maximum_historical_uuid_body_bytes"] + schedule.get("deferred_historical_uuid_body_bytes", 0),
        "HPLT historical ingress seal omits a contributing original or eligible UUID",
    )
    result = {
        "schema": SEAL_SCHEMA,
        "binding": binding,
        "independently_ordered_archived_uuid_parity": True,
        "complete_frozen_ingress_uuid_scope": True,
        "complete_unfiltered_original_scope": False,
        "archive_empty_indices": schedule["verified_unchanged_empty_archived_indices"],
        "quarantined_707_checksum_discrepancy": schedule["quarantined_707_checksum_discrepancy"],
        "contributing_original_indices": [item["index"] for item in reports],
        "original_body_bytes_verified": schedule["exact_total_nonempty_original_bytes"],
        "historical_uuid_body_bytes_verified": sum(item["historical_uuid_body_bytes"] for item in reports),
        "projected_rows": sum(item["projected_rows"] for item in reports),
        "file_rows": [file["rows"] for file in files],
        "partitions": source_provider_projection.PARTITIONS,
        "tasks": [pin for _, pin in ranked],
    }
    publish_marker(root + "/_complete.json", result)
    return result


def main() -> None:
    """Execute or seal the reviewed frozen-ingress original coordinate plan."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("scan", "reconcile-deferred", "seal"))
    for name in (
        "schedule",
        "schedule-sha256",
        "original-plan",
        "archive-plan",
        "empty-proof",
        "pilot-proof",
        "output-root",
    ):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--maximum-new-original-body-bytes", type=int)
    parser.add_argument("--maximum-historical-uuid-body-bytes", type=int)
    parser.add_argument("--deferred-marker", nargs=2, action="append", default=[], metavar=("URI", "SHA256"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    pa.set_cpu_count(2)
    pa.set_io_thread_count(2)
    root = args.output_root.rstrip("/")
    require(root.startswith(original_rows.PRIVATE), "HPLT historical output must stay in east private storage")
    schedule = pinned_json(args.schedule, args.schedule_sha256, MAX_PLAN_BYTES)
    digest = schedule["source_plan"]["sha256"]
    original = hplt_projection.load_plan(args.original_plan, digest)
    archived = pinned_json(args.archive_plan, schedule["archive_footer_plan"]["sha256"], MAX_PLAN_BYTES)["files"]
    empty = pinned_json(args.empty_proof, schedule["archive_empty_audit"]["sha256"], MIB)["objects"]
    pilot = pinned_json(args.pilot_proof, schedule["already_computed_pilot_order_parity"]["sha256"], MIB)
    ingress.validate_archived_inventory(original, empty, archived)
    archives = {item["index"]: item for item in archived}
    file_binding = hplt_projection_wave.file_binding(original, digest)
    file_root = f"{root}/binding={file_binding}/files"
    require(
        schedule["original_file_binding_sha256"] == file_binding
        and schedule["provider_checkpoint_root"] == file_root
        and schedule["verified_unchanged_empty_archived_indices"] == [item["index"] for item in empty]
        and schedule["expected_eligible_original_occurrences"] == original["provider_eligibility"]["projected_rows"],
        "HPLT schedule changed the exact original file binding or archive-empty assignments",
    )
    verify_execution_plan(schedule, original, archives, file_root)
    binding = {
        "source": original["source"],
        "provider_inventory_sha256": source_provider_projection.provider_identity(original),
        "schedule_sha256": args.schedule_sha256,
        "archive_sha256": schedule["archive_footer_plan"]["sha256"],
        "archive_empty_sha256": schedule["archive_empty_audit"]["sha256"],
        "file_binding_sha256": file_binding,
        "worker_sha256": sha256(Path(__file__).read_bytes()),
    }
    root += f"/frozen-ingress/binding={sha256(stable_json(binding))}"
    if args.stage == "seal":
        receipt = seal(original, archives, schedule, binding, file_root, root)
        print(json.dumps({"path": root + "/_complete.json", "sha256": sha256(stable_json(receipt))}, sort_keys=True))
        return
    if args.stage == "reconcile-deferred":
        deferred = schedule.get("deferred_original_indices", [])
        marker_pins = args.deferred_marker
        require(
            len(marker_pins) == len(deferred) > 0
            and args.maximum_new_original_body_bytes == 0
            and args.maximum_historical_uuid_body_bytes == schedule["deferred_historical_uuid_body_bytes"]
            and all(
                path == f"{file_root}/file={index:06d}/_complete.json"
                for index, (path, _digest) in zip(deferred, marker_pins, strict=True)
            ),
            "Deferred HPLT files require exact completed, original-MD5-verified checkpoint pins",
        )
        task = {
            "rank": schedule["num_tasks"],
            "indices": deferred,
            "reused_original_markers": [
                {"index": i, "path": path, "sha256": digest}
                for i, (path, digest) in zip(deferred, marker_pins, strict=True)
            ],
            "maximum_historical_uuid_body_bytes": schedule["deferred_historical_uuid_body_bytes"],
        }
        with TemporaryDirectory(prefix="hero-hplt-frozen-ingress-deferred-") as work:
            project_rank(original, archives, pilot, task, binding, file_root, root, Path(work))
        return
    require(
        args.maximum_new_original_body_bytes == schedule["maximum_new_original_body_bytes"]
        and args.maximum_historical_uuid_body_bytes == schedule["maximum_historical_uuid_body_bytes"],
        "HPLT frozen-ingress projection needs exact reviewed original and archive byte caps",
    )
    info = get_job_info()
    require(info is not None and info.num_tasks == schedule["num_tasks"], "HPLT frozen ingress rank count changed")
    assert info is not None
    with TemporaryDirectory(prefix="hero-hplt-frozen-ingress-") as work:
        project_rank(
            original, archives, pilot, schedule["assignments"][info.task_index], binding, file_root, root, Path(work)
        )


if __name__ == "__main__":
    main()
