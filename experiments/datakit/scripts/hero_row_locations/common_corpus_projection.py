# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Checkpoint original Common Corpus coordinates once and pack them for compact joins."""

import argparse
import json
import resource
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, sleep

import psutil
from iris.cluster.client.job_info import get_job_info
from rigging.filesystem.buckets import filesystem_for

from experiments.datakit.scripts.hero_row_locations import (
    original_rows,
    partitioned_projection,
    source_provider_projection,
)
from experiments.datakit.scripts.hero_row_locations.common_corpus_capacity import RETAINED_BLOCK_BYTES, project_original
from experiments.datakit.scripts.hero_row_locations.compact_selection_keys import read_artifact
from experiments.datakit.scripts.hero_row_locations.finetranslations_resolver import ScheduledResolver
from experiments.datakit.scripts.hero_row_locations.nemotron_v21.uuid_index import (
    MIB,
    pinned_json,
    publish_marker,
    read_bytes,
    require,
    sha256,
    stable_json,
    upload_content,
)

PLAN_SCHEMA = "hero-common-corpus-original-projection-plan-v1"
FILE_SCHEMA = "hero-common-corpus-original-file-coordinates-v1"
SCAN_SCHEMA = "hero-common-corpus-original-file-seal-v1"
ASSIGNMENT_SCHEMA = "hero-common-corpus-disjoint-original-file-assignment-v1"
MAX_INDEX_BYTES = 32 * MIB
SOURCE = source_provider_projection.COMMON_CORPUS_SOURCE


def file_marker(root: str, index: int) -> str:
    return f"{root}/file={index:05d}/_complete.json"


def load_file_receipt(plan: dict, digest: str, root: str, index: int) -> dict:
    receipt = json.loads(read_bytes(file_marker(root, index), MIB))
    file = plan["files"][index]
    require(
        receipt["schema"] == FILE_SCHEMA
        and receipt["plan_sha256"] == digest
        and receipt["file"] == file
        and 0 <= receipt["projected_rows"] == receipt["coordinates"]["rows"] <= receipt["physical_rows"]
        and 0 < receipt["read_bytes"] <= file["payload_read_cap"] + file["retry_read_cap"],
        f"Original Common Corpus file receipt drifted at index {index}",
    )
    return receipt


def wave_assignment(plan: dict, wave: int, cohorts: int, first: int, stop: int) -> list[int]:
    """Choose disjoint cohorts within a frozen wave without changing checkpointer identity."""
    candidates = plan["waves"][wave]
    require(0 <= first < stop <= cohorts <= len(candidates), "Invalid frozen wave cohort range")
    return [index for position, index in enumerate(candidates) if first <= position % cohorts < stop]


def scan_wave(
    plan: dict,
    digest: str,
    root: str,
    indices: list[int],
    rank: int,
    ranks: int,
    work: Path,
    *,
    resolver: ScheduledResolver | None = None,
    cache_block_size: int | None = None,
    process: psutil.Process | None = None,
) -> None:
    next_file = monotonic()
    for index in indices[rank::ranks]:
        marker = file_marker(root, index)
        fs, key = filesystem_for(marker)
        if fs.exists(key):
            receipt = load_file_receipt(plan, digest, root, index)
            original_rows.read_table(
                receipt["coordinates"], original_rows.PROVIDER_SCHEMA, original_rows.MAX_FILE_WITNESSES
            )
            continue
        sleep(max(0.0, next_file - monotonic()))
        started = monotonic()
        next_file = started + plan["minimum_seconds_between_file_starts"]
        rss_before = process.memory_info().rss if process is not None else None
        file = plan["files"][index]
        attempts_before = resolver.requests if resolver is not None else 0
        throttles_before = resolver.throttles if resolver is not None else 0
        table, proof = project_original(plan["scope"], file, resolver=resolver, cache_block_size=cache_block_size)
        if anchor := file.get("capacity_anchor"):
            require(
                proof["ordered_coordinate_sha256"] == anchor["ordered_coordinate_sha256"]
                and proof["projected_rows"] == anchor["projected_rows"]
                and proof["physical_rows"] == anchor["physical_rows"],
                f"Original Common Corpus replay differed from capacity proof at index {index}",
            )
        ref = original_rows.write_table(
            table, work, "coordinates.parquet", marker.rsplit("/", 1)[0], original_rows.MAX_FILE_WITNESSES
        )
        receipt = {
            "schema": FILE_SCHEMA,
            "plan_sha256": digest,
            "file": file,
            "physical_rows": proof["physical_rows"],
            "projected_rows": proof["projected_rows"],
            "read_bytes": proof["transfer"]["provider_range_response_body_bytes"],
            "transient_errors": proof["transfer"]["provider_range_transient_errors"],
            "throttles": proof["transfer"]["provider_range_throttles"],
            "ordered_coordinate_sha256": proof["ordered_coordinate_sha256"],
            "coordinates": ref,
        }
        if resolver is not None:
            receipt["resolver_attempts"] = resolver.requests - attempts_before
            receipt["resolver_throttles"] = resolver.throttles - throttles_before
        if cache_block_size is not None:
            receipt["retained_block_bytes"] = cache_block_size
        if process is not None:
            receipt["runtime"] = {
                "elapsed_file_seconds": monotonic() - started,
                "rss_before_file_bytes": rss_before,
                "rss_after_coordinates_bytes": process.memory_info().rss,
                "peak_rss_bytes": (
                    resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1024 if sys.platform == "linux" else 1)
                ),
            }
        publish_marker(marker, receipt)
        print(json.dumps({"file_index": index, "rows": receipt["projected_rows"], "read_bytes": receipt["read_bytes"]}))


def publish_index(value: dict, work: Path, root: str, name: str) -> dict:
    path = work / name
    path.write_bytes(stable_json(value))
    return upload_content(path, root, name, MAX_INDEX_BYTES)


def compact_carrier(plan: dict, digest: str) -> dict:
    """Keep canonical key identity stable before and after original file replay."""
    return {
        "schema": source_provider_projection.CARRIER_SCHEMA,
        "source": SOURCE,
        "kind": "canonical-content",
        "provider_files": [
            {
                **file,
                "read_mode": source_provider_projection.COMMON_CORPUS_READ_MODE,
                "max_bytes": file["payload_read_cap"] + file["retry_read_cap"],
            }
            for file in plan["files"]
        ],
        "hub_provider": plan["scope"],
        "recipe": plan["recipe"],
        "normalized_main_output_dir": plan["normalized_main_output_dir"],
        "expected_provider_rows": plan["expected_provider_rows"],
        "common_corpus_plan_sha256": digest,
    }


def seal_original_files(plan: dict, digest: str, root: str, work: Path) -> dict:
    with ThreadPoolExecutor(max_workers=16) as pool:
        receipts = list(pool.map(lambda index: load_file_receipt(plan, digest, root, index), range(len(plan["files"]))))
    physical_rows = [item["physical_rows"] for item in receipts]
    projected_rows = sum(item["projected_rows"] for item in receipts)
    transferred = sum(item["read_bytes"] for item in receipts)
    require(sum(physical_rows) == plan["expected_provider_rows"], "Common Corpus physical row count changed")
    require(
        all(
            file["rows"] is None or file["rows"] == count
            for file, count in zip(plan["files"], physical_rows, strict=True)
        ),
        "Common Corpus receipt differs from a pinned original footer count",
    )
    require(projected_rows >= plan["normalized_rows"], "Common Corpus projection is smaller than normalized census")
    require(transferred <= plan["maximum_range_response_bytes"], "Common Corpus provider byte allowance was exceeded")
    carrier = compact_carrier(plan, digest)
    scan = {
        "schema": SCAN_SCHEMA,
        "source": SOURCE,
        "plan_sha256": digest,
        "carrier": publish_index(carrier, work, root, "carrier.json"),
        "provider_identity": source_provider_projection.provider_identity(carrier),
        "files": [
            {
                "index": item["file"]["index"],
                "raw_rows": item["physical_rows"],
                "projected_rows": item["projected_rows"],
                "read_bytes": item["read_bytes"],
                "coordinates": item["coordinates"],
            }
            for item in receipts
        ],
        "projected_rows": projected_rows,
        "physical_rows": sum(physical_rows),
        "provider_bytes_read": transferred,
    }
    return publish_index(scan, work, root, "original-files.json")


def pack_projection(scan: dict, scan_pin: dict, root: str, rank: int, ranks: int, work: Path) -> None:
    binding = {
        "source": scan.get("source", SOURCE),
        "original_file_seal": scan_pin,
        "provider_inventory_sha256": scan["provider_identity"],
        "partitions": source_provider_projection.PARTITIONS,
        "scan_tasks": ranks,
    }
    path = f"{root}/pack/task={rank:05d}"
    markers = scan["files"][rank::ranks]
    parts = partitioned_projection.write_partitioned_tables(
        (
            original_rows.read_table(
                item["coordinates"], original_rows.PROVIDER_SCHEMA, original_rows.MAX_FILE_WITNESSES
            )
            for item in markers
        ),
        work,
        path,
        schema=original_rows.PROVIDER_SCHEMA,
        key_column="provider_uuid",
        partitions=source_provider_projection.PARTITIONS,
        max_part_bytes=source_provider_projection.MAX_PART_BYTES,
    )
    receipt = {
        "schema": source_provider_projection.TASK_SCHEMA,
        "binding": binding,
        "rank": rank,
        "files": [{key: value for key, value in item.items() if key != "coordinates"} for item in markers],
        "parts": parts,
    }
    assert sum(ref["rows"] for ref in parts.values()) == sum(item["projected_rows"] for item in markers)
    publish_marker(path + "/_complete.json", receipt)


def seal_packed_projection(scan: dict, scan_pin: dict, root: str, ranks: int) -> dict:
    binding, tasks = None, []
    for rank in range(ranks):
        path = f"{root}/pack/task={rank:05d}/_complete.json"
        raw = read_bytes(path, 2 * MIB)
        receipt = json.loads(raw)
        expected = [
            {key: value for key, value in item.items() if key != "coordinates"} for item in scan["files"][rank::ranks]
        ]
        assert receipt["schema"] == source_provider_projection.TASK_SCHEMA and receipt["rank"] == rank
        assert receipt["files"] == expected
        assert sum(ref["rows"] for ref in receipt["parts"].values()) == sum(item["projected_rows"] for item in expected)
        assert receipt["binding"]["original_file_seal"] == scan_pin
        assert receipt["binding"]["provider_inventory_sha256"] == scan["provider_identity"]
        if binding is None:
            binding = receipt["binding"]
        assert binding == receipt["binding"]
        tasks.append({"path": path, "size": len(raw), "sha256": sha256(raw)})
    seal = {
        "schema": source_provider_projection.SEAL_SCHEMA,
        "binding": binding,
        "files": len(scan["files"]),
        "provider_rows": scan["physical_rows"],
        "projected_rows": scan["projected_rows"],
        "provider_bytes_read": scan["provider_bytes_read"],
        "file_rows": [item["raw_rows"] for item in scan["files"]],
        "partitions": source_provider_projection.PARTITIONS,
        "tasks": tasks,
    }
    path = root + "/_complete.json"
    publish_marker(path, seal)
    return {"path": path, "sha256": sha256(stable_json(seal)), "carrier": scan["carrier"]}


def disjoint_file_assignment(plan: dict, digest: str, assignment: dict, ranks: int) -> list[int]:
    """Validate the per-file response cap of an independently scoped original scan."""
    indices = assignment["indices"]
    require(
        assignment["schema"] == ASSIGNMENT_SCHEMA
        and assignment["plan_sha256"] == digest
        and len(indices) == len(set(indices)) >= assignment["ranks"] == ranks > 0
        and min(indices) >= 0
        and max(indices) < len(plan["files"]),
        "Original file assignment differs from the immutable scan scope",
    )
    require(
        sum(plan["files"][index]["payload_read_cap"] + plan["files"][index]["retry_read_cap"] for index in indices)
        == assignment["maximum_range_response_bytes"],
        "Original file assignment exceeds its approved byte scope",
    )
    return indices


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("scan", "seal-files", "pack", "seal"))
    parser.add_argument("--plan", required=True)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--wave", type=int)
    parser.add_argument("--cohorts", type=int, default=1)
    parser.add_argument("--first-cohort", type=int, default=0)
    parser.add_argument("--stop-cohort", type=int)
    parser.add_argument("--resolver-phase-seconds", type=float)
    parser.add_argument("--file-assignment", nargs=2, metavar=("PATH", "SHA256"))
    parser.add_argument("--capture-file-runtime", action="store_true")
    parser.add_argument("--original-file-seal", nargs=3, metavar=("PATH", "SHA256", "SIZE"))
    args = parser.parse_args()
    plan = pinned_json(args.plan, args.plan_sha256, MAX_INDEX_BYTES)
    assert plan["schema"] == PLAN_SCHEMA and plan["source"] == SOURCE
    assert sorted(index for wave in plan["waves"] for index in wave) == list(range(len(plan["files"])))
    assert args.output_root.startswith(original_rows.PRIVATE)
    root = f"{args.output_root.rstrip('/')}/plan={args.plan_sha256}"
    with TemporaryDirectory(prefix="hero-common-corpus-projection-") as temporary:
        work = Path(temporary)
        if args.stage == "scan":
            job = get_job_info()
            assert job is not None
            cache_block_size = None
            if args.file_assignment is not None:
                require(
                    args.wave is None and args.resolver_phase_seconds is not None,
                    "Standalone original scopes require an explicit resolver phase",
                )
                assignment = pinned_json(*args.file_assignment)
                indices = disjoint_file_assignment(plan, args.plan_sha256, assignment, job.num_tasks)
                cache_block_size = RETAINED_BLOCK_BYTES
            else:
                assert job.num_tasks in plan["allowed_concurrent_scan_ranks"]
                assert args.wave is not None and 0 <= args.wave < len(plan["waves"])
                stop = args.cohorts if args.stop_cohort is None else args.stop_cohort
                indices = wave_assignment(plan, args.wave, args.cohorts, args.first_cohort, stop)
            phase = args.resolver_phase_seconds
            resolver = None if phase is None else ScheduledResolver(job.task_index, job.num_tasks, phase_seconds=phase)
            scan_wave(
                plan,
                args.plan_sha256,
                root,
                indices,
                job.task_index,
                job.num_tasks,
                work,
                resolver=resolver,
                cache_block_size=cache_block_size,
                process=psutil.Process() if args.capture_file_runtime else None,
            )
            return
        if args.stage == "seal-files":
            print(json.dumps(seal_original_files(plan, args.plan_sha256, root, work)))
            return
        assert args.original_file_seal
        path, digest, size = args.original_file_seal
        pin = {"path": path, "sha256": digest, "size": int(size)}
        scan = json.loads(read_artifact(pin, MAX_INDEX_BYTES))
        assert scan["schema"] == SCAN_SCHEMA and scan["plan_sha256"] == args.plan_sha256
        if args.stage == "pack":
            job = get_job_info()
            assert job is not None and job.num_tasks == plan["pack_ranks"]
            pack_projection(scan, pin, root, job.task_index, job.num_tasks, work)
            return
        print(json.dumps(seal_packed_projection(scan, pin, root, plan["pack_ranks"])))


if __name__ == "__main__":
    main()
