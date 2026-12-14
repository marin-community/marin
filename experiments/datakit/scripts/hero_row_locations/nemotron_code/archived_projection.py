# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Repack a verified Nemotron UUID archive from retained original row coordinates."""

import argparse
import json
import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from iris.cluster.client.job_info import get_job_info
from rigging.filesystem.buckets import filesystem_for

from experiments.datakit.scripts.hero_row_locations import original_rows, partitioned_projection
from experiments.datakit.scripts.hero_row_locations import source_provider_projection as projection
from experiments.datakit.scripts.hero_row_locations.nemotron_code import project
from experiments.datakit.scripts.hero_row_locations.nemotron_v21.uuid_index import (
    MIB,
    pinned_json,
    publish_marker,
    read_bytes,
    require,
    sha256,
    stable_json,
)

LOG = logging.getLogger(__name__)


def binding_for(carrier: dict, workers: int) -> dict:
    worker = Path(__file__)
    scripts = worker.parent.parent
    return {
        "source": carrier["source"],
        "scan_tasks": workers,
        "partitions": projection.PARTITIONS,
        "provider_inventory_sha256": projection.provider_identity(carrier),
        "worker_sha256": sha256(worker.read_bytes()),
        "partition_writer_sha256": sha256((scripts / "partitioned_projection.py").read_bytes()),
        "provider_worker_sha256": sha256((scripts / "original_rows.py").read_bytes()),
        "archived_join_plan": carrier["archived_join_plan"],
        "archived_projection_proof_sha256": carrier["archived_projection_proof_sha256"],
    }


def validate_archive(carrier: dict) -> dict:
    """Check the accepted archive covers exactly the input coordinates and row counts."""
    source = carrier["source"]
    require(
        source in project.PROVIDER_LAYOUTS and carrier["kind"] == "native-uuid",
        "Unexpected archived Nemotron source",
    )
    proof = carrier["archived_join_plan"]
    archive = pinned_json(proof["uri"], proof["sha256"], 32 * MIB)
    files = carrier["provider_files"]
    require(
        archive["source"] == source
        and archive["provider_inventory_sha256"] == carrier["historical_manifest_sha256"]
        and len(files) == len(archive["provider_markers"]) == project.PROVIDER_LAYOUTS[source].files
        and archive["provider_rows"] == [file["rows"] for file in files]
        and sum(archive["provider_rows"]) == carrier["expected_provider_rows"],
        "Archive proof does not exhaust the exact raw file inventory",
    )
    return archive


def read_file(carrier: dict, archive: dict, index: int) -> tuple[pa.Table, int, int]:
    """Verify each archived payload digest, exact old partition, and original row ordinal."""
    file = carrier["provider_files"][index]
    pin = archive["provider_markers"][index]
    marker = pinned_json(pin["uri"], pin["sha256"], project.MARKER_CAP)
    previous = project.marker_binding(
        {
            "source": carrier["source"],
            "target_cluster": archive.get("provider_projection_cluster", archive["cluster"]),
            "file_index": index,
            "path": file["uri"],
            "provider_snapshot": file["pin"],
            "historical_marker_sha256": file["historical_marker_sha256"],
            "provider_uuid_field": carrier["provider_field"],
            "raw_rows": file["rows"],
        },
        carrier["historical_manifest_sha256"],
        carrier["legacy_config_sha256"],
    )
    project.validate_marker(marker, previous, pin["uri"].removesuffix("/_complete.json"), verify_parts=False)
    for part in marker["parts"]:
        require(
            part in archive["parts"][part["partition"]]["provider"],
            "Archived UUID part differs from accepted join input",
        )

    def read_part(part):
        table = original_rows.read_table({**part, "path": part["uri"]}, project.UUID_SCHEMA, project.OUTPUT_CAP)
        offsets = table["file_row"].to_numpy()
        require(
            np.all(table["file_index"].to_numpy() == index)
            and np.all((0 <= offsets) & (offsets < file["rows"]))
            and np.all(np.diff(offsets) > 0),
            "Archived provider partition changed physical file or original offsets",
        )
        for bucket, _ in partitioned_projection.partition_tables(table, "provider_uuid", project.PARTITIONS):
            require(bucket == part["partition"], "Archived provider UUID is in the wrong original partition")
        return table.cast(original_rows.PROVIDER_SCHEMA)

    with ThreadPoolExecutor(max_workers=8) as pool:
        tables = list(pool.map(read_part, marker["parts"]))
    combined = pa.concat_tables(tables)
    require(
        len(combined) == file["rows"]
        and np.array_equal(np.sort(combined["file_row"].to_numpy()), np.arange(file["rows"])),
        "Archived provider rows omit or repeat original offsets",
    )
    return combined, marker["provider_range_read_bytes"], marker["output_bytes"]


def repack(carrier: dict, archive: dict, binding: dict, rank: int, root: str, work: Path) -> dict:
    """Read every assigned archived byte once and write the standard projection protocol."""
    prefix = f"{root}/task={rank:05d}"
    marker = prefix + "/_complete.json"
    fs, key = filesystem_for(marker)
    if fs.exists(key):
        receipt = json.loads(read_bytes(marker, 2 * MIB))
        projection._validate_task(receipt, carrier, binding, rank, root, verify_payload=True)
        return receipt
    reports = []

    def tables():
        for index in range(rank, len(carrier["provider_files"]), binding["scan_tasks"]):
            table, original_read, archived_read = read_file(carrier, archive, index)
            reports.append(
                {
                    "index": index,
                    "raw_rows": len(table),
                    "read_bytes": original_read,
                    "reused_archived_bytes": archived_read,
                }
            )
            LOG.info("Verified %d archived original coordinates for original file %d", len(table), index)
            yield table

    parts = partitioned_projection.write_partitioned_tables(
        tables(),
        work,
        prefix,
        schema=original_rows.PROVIDER_SCHEMA,
        key_column="provider_uuid",
        partitions=projection.PARTITIONS,
        max_part_bytes=projection.MAX_PART_BYTES,
    )
    receipt = {
        "schema": projection.TASK_SCHEMA,
        "binding": binding,
        "rank": rank,
        "files": reports,
        "parts": parts,
        "original_provider_read_this_run": False,
    }
    projection._validate_task(receipt, carrier, binding, rank, root, verify_payload=False)
    publish_marker(marker, receipt)
    return receipt


def canary(carrier: dict, archive: dict, index: int, work: Path) -> dict:
    """Round-trip all UUIDs and offsets from one complete archived original file."""
    table, historical_read, archived_read = read_file(carrier, archive, index)
    parts = []
    for _, rows in partitioned_projection.partition_tables(table, "provider_uuid", projection.PARTITIONS):
        path = work / "partition.parquet"
        pq.write_table(rows, path, compression="zstd")
        readback = pq.read_table(path)
        require(readback.equals(rows), "Repartitioned UUID part changed during Parquet round-trip")
        parts.append(readback)
    require(
        pa.concat_tables(parts).sort_by("file_row").equals(table.sort_by("file_row")),
        "Repartition changed or omitted original coordinates",
    )
    return {
        "source": carrier["source"],
        "file_index": index,
        "provider_rows": len(table),
        "output_partitions": len(parts),
        "archived_bytes_read": archived_read,
        "historical_original_uuid_read_bytes": historical_read,
        "original_provider_read_this_run": False,
    }


def main() -> None:
    """Run the immutable archived original-coordinate projection."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("canary", "repack", "seal"))
    parser.add_argument("--plan", required=True)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--legacy-config", type=Path, required=True)
    parser.add_argument("--scan-tasks", type=int, required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--file-index", type=int)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    pa.set_cpu_count(2)
    pa.set_io_thread_count(2)
    require(args.output_root.startswith(original_rows.PRIVATE), "Archived projection requires a private output root")
    carrier = projection.load_carrier(args.plan, args.plan_sha256, args.legacy_config)
    archive = validate_archive(carrier)
    binding = binding_for(carrier, args.scan_tasks)
    root = f"{args.output_root.rstrip('/')}/binding={sha256(stable_json(binding))}"
    if args.stage == "seal":
        receipt = projection.seal_projection(carrier, binding, root)
        print(json.dumps({"path": root + "/_complete.json", "sha256": sha256(stable_json(receipt))}))
        return
    with TemporaryDirectory(prefix="hero-nemotron-code-repack-") as directory:
        if args.stage == "canary":
            require(
                args.file_index is not None and 0 <= args.file_index < len(carrier["provider_files"]),
                "Specify canary file",
            )
            result = canary(carrier, archive, args.file_index, Path(directory))
            print(json.dumps({**result, "plan_sha256": args.plan_sha256, "binding": binding}))
            return
        job = get_job_info()
        require(job is not None and job.num_tasks == args.scan_tasks, "Iris tasks differ from the immutable plan")
        assert job is not None
        repack(carrier, archive, binding, job.task_index, root, Path(directory))


if __name__ == "__main__":
    main()
