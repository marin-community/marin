# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Partition verified Stack v3 file projections without reopening original text."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from iris.cluster.client.job_info import get_job_info
from rigging.filesystem.buckets import filesystem_for

from experiments.datakit.scripts.hero_row_locations.nemotron_v21.uuid_index import (
    MIB,
    pinned_json,
    publish_marker,
    read_bytes,
    require,
    sha256,
    stable_json,
)
from experiments.datakit.scripts.hero_row_locations.partitioned_projection import write_partitioned_tables
from experiments.datakit.scripts.hero_row_locations.software_heritage.compact_replay import checked_parts
from experiments.datakit.scripts.hero_row_locations.software_heritage.replay import read_table
from experiments.datakit.scripts.hero_row_locations.stack_v3 import compact_keys, projection

TASK_SCHEMA = "hero-stack-v3-compact-projection-task-v1"
SEAL_SCHEMA = "hero-stack-v3-compact-projection-seal-v1"
PROVIDER = projection.SCHEMA.append(pa.field("file_index", pa.int32(), nullable=False))


def read_file(index: int, pin: dict, root: str, binding: dict) -> tuple[dict, pa.Table]:
    """Verify a pinned original file's projected metadata and retain physical coordinates."""
    prefix = f"{root}/file={index:05d}"
    marker = f"{prefix}/_complete.json"
    raw = read_bytes(marker, projection.MAX_RECEIPT_BYTES)
    report = json.loads(raw)
    ref = report["projection"]
    require(
        report["schema"] == projection.FILE_SCHEMA
        and report["binding"] == binding
        and report["pin"] == pin
        and report["file_index"] == index
        and ref["path"] == f"{prefix}/sha256={ref['sha256']}/rows.parquet"
        and report["rows"] > 0,
        "Original Stack v3 projection differs from the frozen file",
    )
    table = read_table({**ref, "rows": report["rows"]}, projection.SCHEMA, projection.MAX_PROJECTION_BYTES)
    require(
        table["repo_id"].null_count == table["file_row"].null_count == 0
        and np.array_equal(table["file_row"].to_numpy(), np.arange(len(table))),
        "Original Stack v3 projection does not retain every physical ordinal in order",
    )
    eligible = table.filter(pc.is_valid(table["id"]))
    eligible = eligible.append_column(
        PROVIDER.field("file_index"), pa.repeat(pa.scalar(index, pa.int32()), len(eligible))
    )
    return {
        "index": index,
        "rows": len(table),
        "eligible_rows": len(eligible),
        "marker": {"uri": marker, "sha256": sha256(raw)},
    }, eligible


def project_task(files: list[dict], binding: dict, root: str, rank: int, work: Path) -> None:
    """Read each assigned original projection exactly once and partition by canonical ID."""
    prefix = f"{root}/task={rank:05d}"
    marker = prefix + "/_complete.json"
    fs, key = filesystem_for(marker)
    if fs.exists(key):
        return
    members = []

    def tables():
        for index in range(rank, len(files), binding["task_count"]):
            witness, table = read_file(index, files[index], binding["origin_root"], binding["origin_binding"])
            members.append(witness)
            yield table

    parts = write_partitioned_tables(
        tables(),
        work,
        prefix,
        schema=PROVIDER,
        key_column="id",
        partitions=compact_keys.PARTITIONS,
        max_part_bytes=compact_keys.MAX_PART_BYTES,
    )
    require(sum(v["eligible_rows"] for v in members) == sum(v["rows"] for v in parts.values()), "Lost Stack v3 rows")
    publish_marker(marker, {"schema": TASK_SCHEMA, "binding": binding, "rank": rank, "files": members, "parts": parts})


def seal(files: list[dict], binding: dict, root: str) -> dict:
    """Reconcile stable file and partition receipts from every independent projection task."""
    tasks = binding["task_count"]

    def read_task(rank: int) -> tuple[dict, dict]:
        prefix = f"{root}/task={rank:05d}"
        uri = prefix + "/_complete.json"
        raw = read_bytes(uri, 2 * MIB)
        report = json.loads(raw)
        require(
            report["schema"] == TASK_SCHEMA
            and report["binding"] == binding
            and report["rank"] == rank
            and [item["index"] for item in report["files"]] == list(range(rank, len(files), tasks)),
            "Stack v3 task did not cover the exact original file assignment",
        )
        for item in report["files"]:
            require(
                0 <= item["eligible_rows"] <= item["rows"]
                and item["rows"] > 0
                and item["marker"]["uri"] == f"{binding['origin_root']}/file={item['index']:05d}/_complete.json"
                and len(item["marker"]["sha256"]) == 64,
                "Stack v3 original projection evidence changed",
            )
        parts = checked_parts(report, prefix)
        require(sum(v["rows"] for v in parts.values()) == sum(v["eligible_rows"] for v in report["files"]), "Lost rows")
        return {"uri": uri, "sha256": sha256(raw)}, report

    with ThreadPoolExecutor(max_workers=12) as pool:
        pins, reports = zip(*pool.map(read_task, range(tasks)), strict=True)
    file_rows = sorted((item for report in reports for item in report["files"]), key=lambda item: item["index"])
    receipt = {
        "schema": SEAL_SCHEMA,
        "binding": binding,
        "tasks": list(pins),
        "original_files": len(file_rows),
        "original_rows": sum(item["rows"] for item in file_rows),
        "eligible_rows": sum(item["eligible_rows"] for item in file_rows),
        "file_rows": [item["rows"] for item in file_rows],
        "complete_provider_projection": True,
    }
    uri = root + "/_complete.json"
    publish_marker(uri, receipt)
    return {"uri": uri, "sha256": sha256(stable_json(receipt))}


def main() -> None:
    """Open the complete original scan configuration and project verified metadata partitions."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("project", "seal"))
    parser.add_argument("--scan-wave", nargs=2, required=True, metavar=("URI", "SHA256"))
    parser.add_argument("--origin-root", required=True)
    parser.add_argument("--origin-worker-sha256", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--task-count", type=int, required=True)
    args = parser.parse_args()
    wave_uri, wave_digest = args.scan_wave
    wave = pinned_json(wave_uri, wave_digest, projection.CONFIG_LIMIT)
    config_pin = wave["config"]
    config = pinned_json(config_pin["uri"], config_pin["sha256"], projection.CONFIG_LIMIT)
    files = config["files"]
    origin_binding = {
        "config": config_pin,
        "snapshot_sha256": config["snapshot_sha256"],
        "worker_sha256": args.origin_worker_sha256,
    }
    require(
        wave["schema"] == projection.WAVE_SCHEMA
        and wave["indexes"] == list(range(len(files)))
        and sum(item["size"] for item in files) == wave["original_bytes"]
        and 0 < args.task_count <= len(files)
        and args.origin_root.startswith(projection.PRIVATE)
        and args.origin_root.endswith(f"/binding={sha256(stable_json(origin_binding))}")
        and args.output_root.startswith(projection.PRIVATE),
        "Stack v3 compact projection requires the complete pinned original inventory and private outputs",
    )
    binding = {
        "origin_binding": origin_binding,
        "origin_root": args.origin_root,
        "task_count": args.task_count,
        "scan_wave_sha256": wave_digest,
        "worker_sha256": sha256(Path(__file__).read_bytes()),
    }
    root = f"{args.output_root.rstrip('/')}/binding={sha256(stable_json(binding))}"
    if args.stage == "seal":
        print(json.dumps(seal(files, binding, root)))
        return
    job = get_job_info()
    require(job is not None and job.num_tasks == args.task_count, "Iris replicas differ from the Stack v3 projection")
    assert job is not None
    with TemporaryDirectory(prefix="stack-v3-compact-projection-") as work:
        project_task(files, binding, root, job.task_index, Path(work))


if __name__ == "__main__":
    main()
