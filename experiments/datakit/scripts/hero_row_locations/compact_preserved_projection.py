# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Repartition previously verified complete original coordinates without rereading source records."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow as pa
from iris.cluster.client.job_info import get_job_info
from rigging.filesystem.buckets import filesystem_for

from experiments.datakit.scripts.hero_row_locations import (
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

MAX_EVIDENCE_BYTES = 16 * MIB
REUSE_MODE = "complete-canonical-file-projection"


def bind_prior_projection(carrier: dict, evidence: dict) -> list[dict]:
    """Bind the full old provider scan receipt list to the new standalone carrier."""
    legacy = evidence["legacy_completion"]
    seal = pinned_json(legacy["uri"], legacy["sha256"])
    plan = evidence["legacy_plan"]
    reports = evidence["file_receipts"]
    files = carrier["provider_files"]
    preserved_fields = ("source", "kind", "recipe", "normalized_main_output_dir", "expected_provider_rows")
    require(
        carrier["kind"] == "canonical-content"
        and seal["complete_source_locators"] is True
        and carrier["source"] == seal["source"]
        and sha256(stable_json(plan)) == seal["plan_sha256"]
        and all(carrier[field] == plan[field] for field in preserved_fields)
        and seal["provider_files"] == len(reports) == len(files)
        and sha256(stable_json(reports)) == seal["provider_receipts_sha256"]
        and sum(item["raw_rows"] for item in reports) == seal["provider_rows"] == carrier["expected_provider_rows"],
        "Preserved projection differs from its audited original file inventory",
    )
    for file, legacy_file, report in zip(files, plan["provider_files"], reports, strict=True):
        require(
            report["plan_sha256"] == seal["plan_sha256"]
            and report["file"] == legacy_file
            and legacy_file["rows"] is None
            and legacy_file == {k: None if k == "rows" else v for k, v in file.items() if k != "read_mode"}
            and file["read_mode"] == "verified-compressed"
            and file["rows"] == report["raw_rows"] == report["rows"]["rows"]
            and file["pin"]["size"] == file["original_pin"]["size"] == report["read_bytes"],
            "Preserved original file lacks a complete, byte-pinned coordinate projection",
        )
    return reports


def verified_file_coordinates(file: dict, report: dict) -> pa.Table:
    """Check the hash, schema, file index, and contiguous physical ordinal range."""
    table = original_rows.read_table(report["rows"], original_rows.PROVIDER_SCHEMA, original_rows.MAX_FILE_WITNESSES)
    require(
        len(table) == file["rows"]
        and table["provider_uuid"].null_count == 0
        and table["file_index"].null_count == 0
        and table["file_row"].null_count == 0
        and np.all(table["file_index"].to_numpy() == file["index"])
        and np.array_equal(table["file_row"].to_numpy(), np.arange(len(table), dtype=np.int64)),
        "Preserved original coordinates omit, repeat, or reorder physical rows",
    )
    return table


def project_reused_task(carrier: dict, reports: list[dict], binding: dict, root: str, rank: int, work: Path) -> None:
    """Repartition this task's verified original coordinate files by compact UUID prefix."""
    indices = range(rank, len(reports), binding["scan_tasks"])
    task_root = f"{root}/task={rank:05d}"
    marker = task_root + "/_complete.json"
    fs, key = filesystem_for(marker)
    if fs.exists(key):
        receipt = json.loads(read_bytes(marker, 2 * MIB))
        source_provider_projection._validate_task(receipt, carrier, binding, rank, root, verify_payload=True)
        return
    files = carrier["provider_files"]
    parts = partitioned_projection.write_partitioned_tables(
        (verified_file_coordinates(files[index], reports[index]) for index in indices),
        work,
        task_root,
        schema=original_rows.PROVIDER_SCHEMA,
        key_column="provider_uuid",
        partitions=source_provider_projection.PARTITIONS,
        max_part_bytes=source_provider_projection.MAX_PART_BYTES,
    )
    receipt = {
        "schema": source_provider_projection.TASK_SCHEMA,
        "binding": binding,
        "rank": rank,
        "files": [
            {
                "index": index,
                "raw_rows": files[index]["rows"],
                "projected_rows": files[index]["rows"],
                "read_bytes": reports[index]["read_bytes"],
            }
            for index in indices
        ],
        "parts": parts,
        "original_payload_bytes_read_this_task": 0,
    }
    source_provider_projection._validate_task(receipt, carrier, binding, rank, root, verify_payload=False)
    publish_marker(marker, receipt)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("canary", "task", "seal"))
    parser.add_argument("--carrier-plan", required=True)
    parser.add_argument("--carrier-plan-sha256", required=True)
    parser.add_argument("--prior-evidence", required=True)
    parser.add_argument("--prior-evidence-sha256", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--scan-tasks", required=True, type=int)
    args = parser.parse_args()
    carrier = source_provider_projection.load_carrier(args.carrier_plan, args.carrier_plan_sha256, None)
    evidence = pinned_json(args.prior_evidence, args.prior_evidence_sha256, MAX_EVIDENCE_BYTES)
    reports = bind_prior_projection(carrier, evidence)
    require(
        args.output_root.startswith(original_rows.PRIVATE) and 0 < args.scan_tasks <= len(reports),
        "Preserved projections require a private output root and bounded complete task assignment",
    )
    binding = {
        "source": carrier["source"],
        "scan_tasks": args.scan_tasks,
        "partitions": source_provider_projection.PARTITIONS,
        "provider_inventory_sha256": source_provider_projection.provider_identity(carrier),
        "projection_mode": REUSE_MODE,
        "prior_evidence_sha256": args.prior_evidence_sha256,
        "legacy_completion_sha256": evidence["legacy_completion"]["sha256"],
        "worker_sha256": sha256(Path(__file__).read_bytes()),
        "partition_writer_sha256": sha256(Path(partitioned_projection.__file__).read_bytes()),
        "provider_worker_sha256": sha256(Path(source_provider_projection.__file__).read_bytes()),
    }
    root = f"{args.output_root.rstrip('/')}/binding={sha256(stable_json(binding))}"
    if args.stage == "canary":
        file = min(carrier["provider_files"], key=lambda entry: entry["original_pin"]["size"])
        table = verified_file_coordinates(file, reports[file["index"]])
        print(json.dumps({"file_index": file["index"], "verified_rows": len(table), "binding": binding, "root": root}))
        return
    if args.stage == "seal":
        receipt = source_provider_projection.seal_projection(carrier, binding, root)
        print(json.dumps({"path": root + "/_complete.json", "sha256": sha256(stable_json(receipt))}))
        return
    job = get_job_info()
    assert job is not None and job.num_tasks == args.scan_tasks
    with TemporaryDirectory(prefix="hero-preserved-original-coordinates-") as temp:
        project_reused_task(carrier, reports, binding, root, job.task_index, Path(temp))


if __name__ == "__main__":
    main()
