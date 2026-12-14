# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Replay immutable Dolma4PDFs originals into resumable per-file coordinate checkpoints."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow as pa
from iris.cluster.client.job_info import get_job_info
from rigging.filesystem.buckets import filesystem_for

from experiments.datakit.scripts.hero_row_locations import original_rows, source_provider_projection
from experiments.datakit.scripts.hero_row_locations.common_corpus_projection import (
    file_marker,
    pack_projection,
    seal_packed_projection,
)
from experiments.datakit.scripts.hero_row_locations.compact_selection_keys import read_artifact
from experiments.datakit.scripts.hero_row_locations.nemotron_v21.uuid_index import (
    GIB,
    MIB,
    pinned_json,
    publish_marker,
    read_bytes,
    require,
    sha256,
    stable_json,
    upload_content,
)

PLAN_SCHEMA = "hero-dolma4pdfs-original-projection-plan-v1"
FILE_SCHEMA = "hero-dolma4pdfs-original-file-coordinates-v1"
SCAN_SCHEMA = "hero-dolma4pdfs-original-file-seal-v1"
MAX_INDEX_BYTES = 64 * MIB
SOURCE = "dolma4pdfs"


def original_spec(plan: dict, index: int) -> dict:
    file = plan["files"][index]
    return {
        "index": index,
        "uri": f"{plan['archive_root']}/{file['repository_path']}",
        "rows": None,
        "pin": {"size": file["size"], "ETag": file["etag"]},
        "max_bytes": file["size"],
        "original_pin": {"size": file["size"], "sha256": file["sha256"]},
        "range_readahead_bytes": original_rows.COMPRESSED_CONDITIONAL_READAHEAD_BYTES,
    }


def load_receipt(plan: dict, digest: str, root: str, index: int) -> dict:
    receipt = json.loads(read_bytes(file_marker(root, index), MIB))
    expected = plan["files"][index]
    require(
        receipt["schema"] == FILE_SCHEMA
        and receipt["plan_sha256"] == digest
        and receipt["file"] == expected
        and receipt["full_original_sha256_verified"] is True
        and receipt["read_bytes"] == expected["size"]
        and 0 <= receipt["projected_rows"] == receipt["coordinates"]["rows"] <= receipt["physical_rows"],
        f"Dolma4PDFs checkpoint drifted at file {index}",
    )
    return receipt


def scan_originals(plan: dict, digest: str, root: str, rank: int, ranks: int, work: Path) -> None:
    for group in plan["groups"][rank::ranks]:
        for index in group:
            marker = file_marker(root, index)
            fs, key = filesystem_for(marker)
            if fs.exists(key):
                previous = load_receipt(plan, digest, root, index)
                original_rows.read_table(
                    previous["coordinates"], original_rows.PROVIDER_SCHEMA, original_rows.MAX_FILE_WITNESSES
                )
                continue
            file = plan["files"][index]
            spec = original_spec(plan, index)
            coordinates, read_bytes_count, physical_rows = original_rows.provider_matches(plan, spec, None)
            require(read_bytes_count == file["size"], f"Dolma4PDFs physical bytes changed at file {index}")
            require(len(coordinates) <= physical_rows, f"Dolma4PDFs physical row count changed at file {index}")
            if anchor := file.get("capacity_anchor"):
                sink = pa.BufferOutputStream()
                with pa.ipc.new_stream(sink, coordinates.schema) as stream:
                    stream.write_table(coordinates)
                require(
                    sha256(sink.getvalue().to_pybytes()) == anchor["ordered_coordinate_sha256"]
                    and physical_rows == anchor["physical_rows"]
                    and len(coordinates) == anchor["projected_rows"],
                    f"Dolma4PDFs replay differed from the exact capacity coordinates at file {index}",
                )
            ref = original_rows.write_table(
                coordinates, work, "coordinates.parquet", marker.rsplit("/", 1)[0], original_rows.MAX_FILE_WITNESSES
            )
            receipt = {
                "schema": FILE_SCHEMA,
                "plan_sha256": digest,
                "file": file,
                "full_original_sha256_verified": True,
                "physical_rows": physical_rows,
                "projected_rows": len(coordinates),
                "read_bytes": read_bytes_count,
                "coordinates": ref,
            }
            publish_marker(marker, receipt)
            print(json.dumps({"file_index": index, "rows": len(coordinates), "read_bytes": read_bytes_count}))


def upload_index(value: dict, work: Path, root: str, name: str, cap: int) -> dict:
    path = work / name
    path.write_bytes(stable_json(value))
    return upload_content(path, root, name, cap)


def seal_original_files(plan: dict, digest: str, root: str, work: Path) -> dict:
    with ThreadPoolExecutor(max_workers=24) as pool:
        receipts = list(pool.map(lambda index: load_receipt(plan, digest, root, index), range(len(plan["files"]))))
    counts = [item["physical_rows"] for item in receipts]
    projected = sum(item["projected_rows"] for item in receipts)
    bytes_read = sum(item["read_bytes"] for item in receipts)
    require(bytes_read == plan["provider_total_bytes"], "Dolma4PDFs full source compressed byte total changed")
    require(projected >= plan["normalized_rows"], "Dolma4PDFs projection is smaller than the frozen normalized census")
    carrier = {
        "schema": source_provider_projection.CARRIER_SCHEMA,
        "source": SOURCE,
        "kind": "canonical-content",
        "provider_files": [{**original_spec(plan, index), "rows": count} for index, count in enumerate(counts)],
        "expected_provider_rows": sum(counts),
        "normalized_main_output_dir": plan["normalized_main_output_dir"],
        "recipe": plan["recipe"],
        "original_inventory_sha256": plan["provider_tree_sha256"],
    }
    scan = {
        "schema": SCAN_SCHEMA,
        "source": SOURCE,
        "plan_sha256": digest,
        "carrier": upload_index(carrier, work, root, "carrier.json", source_provider_projection.MAX_CARRIER_BYTES),
        "provider_identity": source_provider_projection.provider_identity(carrier),
        "files": [
            {
                "index": index,
                "raw_rows": receipt["physical_rows"],
                "projected_rows": receipt["projected_rows"],
                "read_bytes": receipt["read_bytes"],
                "coordinates": receipt["coordinates"],
            }
            for index, receipt in enumerate(receipts)
        ],
        "physical_rows": sum(counts),
        "projected_rows": projected,
        "provider_bytes_read": bytes_read,
    }
    return upload_index(scan, work, root, "original-files.json", MAX_INDEX_BYTES)


def validate_assignment(plan: dict) -> None:
    groups, files = plan["groups"], plan["files"]
    require(
        len(files) == 38_944
        and sum(file["size"] for file in files) == 2_331_064_186_002 == plan["provider_total_bytes"]
        and len(groups) == 576
        and sorted(index for group in groups for index in group) == list(range(len(files)))
        and all(sum(files[index]["size"] for index in group) <= 4 * GIB for group in groups),
        "Dolma4PDFs logical groups differ from the complete byte-bounded archive",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("scan", "seal-files", "pack", "seal"))
    parser.add_argument("--plan", required=True)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--original-file-seal", nargs=3, metavar=("PATH", "SHA256", "SIZE"))
    args = parser.parse_args()
    plan = pinned_json(args.plan, args.plan_sha256, MAX_INDEX_BYTES)
    assert plan["schema"] == PLAN_SCHEMA and plan["source"] == SOURCE
    assert args.output_root.startswith(original_rows.PRIVATE)
    validate_assignment(plan)
    root = f"{args.output_root.rstrip('/')}/plan={args.plan_sha256}"
    with TemporaryDirectory(prefix="hero-dolma4pdfs-projection-") as temporary:
        work = Path(temporary)
        if args.stage == "scan":
            job = get_job_info()
            assert job is not None and job.num_tasks in plan["physical_scan_ranks"]
            scan_originals(plan, args.plan_sha256, root, job.task_index, job.num_tasks, work)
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
