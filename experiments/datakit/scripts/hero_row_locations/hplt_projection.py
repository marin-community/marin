# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Project native HPLT IDs and physical line locations from original release files."""

import argparse
import hashlib
import io
import json
import logging
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import pyarrow as pa
import pyarrow.parquet as pq
import requests
import zstandard
from iris.cluster.client.job_info import get_job_info
from marin.datakit.download import hplt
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
from experiments.datakit.scripts.metadata_cluster_reconstruction import _candidate_digest, _recipe
from experiments.datakit.store.normalized_provider_uuids import provider_identity_key
from experiments.datakit.store.provider_reconstruction import provider_normalizer

PLAN_SCHEMA = "hero-hplt-v3-original-projection-plan-v1"
FILE_SCHEMA = "hero-hplt-v3-original-projection-file-v1"
ELIGIBILITY = "hplt-v3-wide-survey-quality-v1"
MAX_PLAN = 8 * MIB
MAX_FILE_PAYLOAD = 192 * MIB
HEADERS = {"Accept-Encoding": "identity", "User-Agent": "marin-hplt-row-location/1.0"}
TIMEOUT = (12, 90)
RAW_ORIGIN = re.compile(r"https://data\.hplt-project\.org/three/sorted/eng_Latn/(5|6|7|8|9|10)_\d+\.jsonl\.zst")
LOG = logging.getLogger(__name__)


def load_plan(path: str, digest: str) -> dict:
    """Verify complete original paths, compressed-byte pins, and frozen eligibility."""
    plan = pinned_json(path, digest, MAX_PLAN)
    files = plan["provider_files"]
    eligibility = plan["provider_eligibility"]
    require(
        plan["schema"] == PLAN_SCHEMA
        and plan["source"] == "hplt_v3"
        and plan["kind"] == "native-uuid"
        and eligibility["policy"] == ELIGIBILITY
        and eligibility["implementation_sha256"] == sha256(Path(hplt.__file__).read_bytes())
        and len(files) == sum(hplt.HPLT_SHARD_COUNTS.values())
        and [file["index"] for file in files] == list(range(len(files)))
        and len({file["uri"] for file in files}) == len(files)
        and sum(file["rows"] for file in files) == plan["expected_provider_rows"]
        and sum(file["max_bytes"] for file in files) == plan["expected_provider_body_bytes"],
        "Invalid frozen HPLT release plan or eligibility implementation",
    )
    for file in files:
        origin = RAW_ORIGIN.fullmatch(file["uri"])
        pin = file["original_pin"]
        require(
            origin is not None
            and file["tier"] == int(origin[1])
            and file["rows"] > 0
            and file["max_bytes"] == pin["size"] > 0
            and re.fullmatch(r"[a-f0-9]{32}", pin["md5"]) is not None
            and pin["ETag"].startswith('"'),
            "Missing HPLT original compressed file identity",
        )
    return plan


class HpltCompressedStream(original_rows.DigestingProviderFile):
    """Hash and meter each original compressed byte in transport order."""

    def __init__(self, stream, size: int):
        super().__init__(stream, size, size)
        self.digest = hashlib.md5(usedforsecurity=False)
        self.network_seconds = 0.0
        self.reads = 0

    def read(self, size: int = -1) -> bytes:
        started = monotonic()
        data = super().read(size)
        self.network_seconds += monotonic() - started
        self.reads += 1
        return data


def project_stream(reader, file: dict, recipe, anchors: dict[str, str]) -> tuple[pa.Table, dict]:
    """Replay frozen ingest eligibility while retaining the original zero-based line number."""
    ids, offsets, matches = [], [], []
    replay = provider_normalizer(recipe) if anchors else None
    raw_rows = 0
    with zstandard.ZstdDecompressor().stream_reader(reader, read_across_frames=True, closefd=False) as decoded:
        with io.BufferedReader(decoded, buffer_size=MIB) as stream:
            for raw_rows, line in enumerate(stream, start=1):
                row = json.loads(line)
                eligible = hplt._is_non_cc_source(row.get("crawl_id", "")) and hplt.passes_quality_filter(
                    row, file["tier"]
                )
                if eligible:
                    ids.append(provider_identity_key(row["id"]))
                    offsets.append(raw_rows - 1)
                if replay is not None:
                    for doc in replay([row]):
                        digest = anchors.get(doc["id"])
                        if digest is not None:
                            require(sha256(doc["text"].encode()) == digest, "Archived HPLT canonical text differs")
                            matches.append(
                                {
                                    "canonical_id": doc["id"],
                                    "text_sha256": digest,
                                    "provider_uuid": provider_identity_key(row["id"]).hex(),
                                    "file_row": raw_rows - 1,
                                    "frozen_eligible": eligible,
                                }
                            )
    pin = file["original_pin"]
    require(raw_rows == file["rows"], "Original HPLT physical row count differs from its archived scan")
    require(
        reader.bytes_read == pin["size"] and reader.digest.hexdigest() == pin["md5"],
        "Original HPLT compressed MD5 or byte size differs",
    )
    table = pa.Table.from_arrays([ids, [file["index"]] * len(ids), offsets], schema=original_rows.PROVIDER_SCHEMA)
    return table, {
        "raw_rows": raw_rows,
        "projected_rows": len(table),
        "read_bytes": reader.bytes_read,
        "original_md5": reader.digest.hexdigest(),
        "stream_read_calls": reader.reads,
        "network_seconds": reader.network_seconds,
        "anchor_matches": matches,
    }


def assert_http_pin(response: requests.Response, file: dict) -> None:
    """Reject redirects, denied reads, partial responses, and altered byte identities."""
    pin = file["original_pin"]
    require(
        response.status_code == 200
        and response.headers.get("Content-Length") == str(pin["size"])
        and response.headers.get("ETag") == pin["ETag"]
        and response.headers.get("Content-Encoding", "identity") == "identity",
        f"HPLT original file {file['index']} HTTP {response.status_code} differed from its size, ETag, or encoding pin",
    )


def project_file(session: requests.Session, file: dict, recipe, anchors: dict[str, str]) -> tuple[pa.Table, dict]:
    """Read one complete pinned original without resubmitting a started body."""
    url = file["uri"]
    headers = {**HEADERS, "If-Match": file["original_pin"]["ETag"]}
    with session.head(url, timeout=TIMEOUT, allow_redirects=False, headers=headers) as before:
        assert_http_pin(before, file)
    started = monotonic()
    with session.get(url, timeout=TIMEOUT, stream=True, allow_redirects=False, headers=headers) as response:
        assert_http_pin(response, file)
        with HpltCompressedStream(response.raw, file["original_pin"]["size"]) as reader:
            table, report = project_stream(reader, file, recipe, anchors)
    elapsed = monotonic() - started
    with session.head(url, timeout=TIMEOUT, allow_redirects=False, headers=headers) as after:
        assert_http_pin(after, file)
    return table, {**report, "elapsed_seconds": elapsed, "HTTP_body_requests": 1, "HTTP_HEAD_requests": 2}


def archived_anchors(file: dict) -> tuple[dict[str, str], int]:
    """Verify the archived C22 candidate text hashes without retaining text in the projection."""
    ref = file["archive_marker"]
    archive = pinned_json(ref["path"], ref["sha256"], MIB)
    raw = read_bytes(archive["candidates"], 16 * MIB)
    table = pq.read_table(pa.BufferReader(raw), columns=["id", "text"], use_threads=False)
    digest = hashlib.sha256()
    anchors = {}
    for row in table.to_pylist():
        _candidate_digest(digest, row["id"], row["text"])
        anchors[row["id"]] = sha256(row["text"].encode())
    require(
        len(anchors) == len(table) == archive["candidate_rows"] > 0
        and digest.hexdigest() == archive["candidate_digest"],
        "The earlier HPLT canonical witnesses changed",
    )
    return anchors, archive["matching_provider_outputs"]


def validate_file_report(receipt: dict, file: dict, binding: str, path: str) -> dict:
    """Check that a completed file consumed its original bytes, rows, and eligibility rules."""
    payload = receipt["payload"]
    require(
        receipt["schema"] == FILE_SCHEMA
        and receipt["file"] == file
        and receipt["binding_sha256"] == binding
        and receipt["raw_rows"] == file["rows"]
        and 0 <= receipt["projected_rows"] == payload["rows"] <= file["rows"]
        and receipt["read_bytes"] == file["original_pin"]["size"]
        and receipt["original_md5"] == file["original_pin"]["md5"]
        and payload["path"] == f"{path}/sha256={payload['sha256']}/rows.parquet"
        and 0 < payload["size"] <= MAX_FILE_PAYLOAD,
        "Invalid original HPLT file MD5, raw rows or coordinate checkpoint",
    )
    return {key: receipt[key] for key in ("raw_rows", "projected_rows", "read_bytes", "original_md5")}


def checkpoint_file(
    plan: dict, binding: str, root: str, index: int, work: Path, *, canary: bool, session
) -> tuple[pa.Table, dict]:
    """Resume from a verified file checkpoint or publish only its complete coordinate output."""
    file = plan["provider_files"][index]
    prefix = f"{root}/file={index:06d}"
    marker = prefix + "/_complete.json"
    fs, key = filesystem_for(marker)
    anchors, physical_hits = archived_anchors(file) if canary else ({}, 0)
    receipt: dict
    if fs.exists(key):
        receipt = json.loads(read_bytes(marker, MIB))
        validate_file_report(receipt, file, binding, prefix)
        table = original_rows.read_table(receipt["payload"], original_rows.PROVIDER_SCHEMA, MAX_FILE_PAYLOAD)
    else:
        recipe = _recipe(plan["recipe"])
        table, observed = project_file(session, file, recipe, anchors)
        receipt = {
            "schema": FILE_SCHEMA,
            "binding_sha256": binding,
            "file": file,
            **observed,
            "payload": original_rows.write_table(table, work, "rows.parquet", prefix, MAX_FILE_PAYLOAD),
        }
    report = validate_file_report(receipt, file, binding, prefix)
    rows = table["file_row"].combine_chunks().to_numpy()
    require(
        all(not table[column].null_count for column in original_rows.PROVIDER_SCHEMA.names)
        and (table["file_index"].combine_chunks().to_numpy() == index).all()
        and (not len(rows) or (0 <= rows[0] <= rows[-1] < file["rows"] and (rows[1:] > rows[:-1]).all())),
        "Invalid HPLT original line ordinals",
    )
    if canary:
        matches = receipt["anchor_matches"]
        require(
            len(matches) == physical_hits and {item["canonical_id"]: item["text_sha256"] for item in matches} == anchors,
            "The HPLT original file does not reproduce every archived physical C22 match",
        )
    publish_marker(marker, receipt)
    return table, {"index": index, "marker_sha256": sha256(stable_json(receipt)), **report}


def scan_task(plan: dict, binding: dict, root: str, file_root: str, file_binding: str, rank: int, work: Path) -> None:
    """Project all assigned originals once with deterministic partitioning and durable file checkpoints."""
    prefix = f"{root}/task={rank:05d}"
    marker = prefix + "/_complete.json"
    fs, key = filesystem_for(marker)
    if fs.exists(key):
        verify_task(plan, binding, root, file_root, file_binding, rank, verify_payloads=True)
        return
    reports = []
    with requests.Session() as session:

        def tables():
            for index in range(rank, len(plan["provider_files"]), binding["scan_tasks"]):
                table, report = checkpoint_file(
                    plan, file_binding, file_root, index, work, canary=False, session=session
                )
                reports.append(report)
                LOG.info(
                    "Original HPLT file %d: %d eligible documents from %d physical rows",
                    index,
                    len(table),
                    report["raw_rows"],
                )
                yield table

        parts = partitioned_projection.write_partitioned_tables(
            tables(),
            work,
            prefix,
            schema=original_rows.PROVIDER_SCHEMA,
            key_column="provider_uuid",
            partitions=binding["partitions"],
            max_part_bytes=source_provider_projection.MAX_PART_BYTES,
        )
    publish_marker(
        marker,
        {
            "schema": source_provider_projection.TASK_SCHEMA,
            "binding": binding,
            "rank": rank,
            "files": reports,
            "parts": parts,
        },
    )


def verify_task(
    plan: dict, binding: dict, root: str, file_root: str, file_binding: str, rank: int, *, verify_payloads: bool
) -> tuple[dict, dict]:
    """Bind task partitions and every file checkpoint to the pinned original inventory."""
    prefix = f"{root}/task={rank:05d}"
    path = prefix + "/_complete.json"
    raw = read_bytes(path, MIB)
    receipt = json.loads(raw)
    files = plan["provider_files"]
    indices = range(rank, len(files), binding["scan_tasks"])
    require(
        receipt["schema"] == source_provider_projection.TASK_SCHEMA
        and receipt["binding"] == binding
        and receipt["rank"] == rank
        and [item["index"] for item in receipt["files"]] == list(indices)
        and sum(part["rows"] for part in receipt["parts"].values())
        == sum(item["projected_rows"] for item in receipt["files"]),
        "HPLT task receipt omits part of its source assignment",
    )
    for observed in receipt["files"]:
        index = observed["index"]
        file_prefix = f"{file_root}/file={index:06d}"
        proof = pinned_json(file_prefix + "/_complete.json", observed["marker_sha256"], MIB)
        expected = validate_file_report(proof, files[index], file_binding, file_prefix)
        require(all(observed[field] == value for field, value in expected.items()), "HPLT file receipt changed")
    for key, part in receipt["parts"].items():
        index = int(key)
        require(
            str(index) == key
            and 0 <= index < binding["partitions"]
            and part["path"] == f"{prefix}/partition={index:03d}/sha256={part['sha256']}/part-{index:03d}.parquet"
            and 0 < part["size"] <= source_provider_projection.MAX_PART_BYTES
            and part["rows"] > 0,
            "HPLT task partition pin changed",
        )
        if verify_payloads:
            original_rows.read_table(part, original_rows.PROVIDER_SCHEMA, source_provider_projection.MAX_PART_BYTES)
    return receipt, {"path": path, "sha256": sha256(raw), "size": len(raw)}


def seal(plan: dict, binding: dict, root: str, file_root: str, file_binding: str) -> dict:
    """Seal only if original reads exhaust the 1,294 files and match frozen eligible rows."""

    def verify(rank):
        return verify_task(plan, binding, root, file_root, file_binding, rank, verify_payloads=False)

    with ThreadPoolExecutor(max_workers=12) as executor:
        results = list(executor.map(verify, range(binding["scan_tasks"])))
    files = [item for receipt, _ in results for item in receipt["files"]]
    projected = sum(item["projected_rows"] for item in files)
    raw = sum(item["raw_rows"] for item in files)
    body = sum(item["read_bytes"] for item in files)
    require(
        raw == plan["expected_provider_rows"]
        and projected == plan["provider_eligibility"]["projected_rows"]
        and body == plan["expected_provider_body_bytes"],
        "HPLT raw coverage or eligible-row totals differ from the frozen ingress",
    )
    receipt = {
        "schema": source_provider_projection.SEAL_SCHEMA,
        "binding": binding,
        "files": len(files),
        "provider_rows": raw,
        "projected_rows": projected,
        "provider_bytes_read": body,
        "file_rows": [file["rows"] for file in plan["provider_files"]],
        "partitions": binding["partitions"],
        "tasks": [ref for _, ref in results],
    }
    publish_marker(root + "/_complete.json", receipt)
    return receipt


def main() -> None:
    """Run a bounded original canary, a full all-cluster task, or a seal."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("canary", "scan", "seal"))
    parser.add_argument("--plan", required=True)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--maximum-provider-body-bytes", type=int)
    parser.add_argument("--tasks", type=int)
    parser.add_argument("--rank", type=int)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    pa.set_cpu_count(2)
    pa.set_io_thread_count(2)
    plan = load_plan(args.plan, args.plan_sha256)
    require(
        args.output_root.startswith(original_rows.PRIVATE), "HPLT projections must remain private in east-region storage"
    )
    base_binding = {
        "source": plan["source"],
        "provider_eligibility": plan["provider_eligibility"],
        "provider_inventory_sha256": source_provider_projection.provider_identity(plan),
        "worker_sha256": sha256(Path(__file__).read_bytes()),
        "plan_sha256": args.plan_sha256,
    }
    file_binding = sha256(stable_json(base_binding))
    file_root = f"{args.output_root.rstrip('/')}/binding={file_binding}/files"
    if args.stage == "canary":
        index = plan["canary_file_index"]
        file = plan["provider_files"][index]
        require(args.maximum_provider_body_bytes == file["max_bytes"], "Canary needs the exact single-file read cap")
        with TemporaryDirectory(prefix="hero-hplt-canary-") as temp, requests.Session() as session:
            _, report = checkpoint_file(plan, file_binding, file_root, index, Path(temp), canary=True, session=session)
        path = f"{file_root}/file={index:06d}/_complete.json"
        print(json.dumps({"path": path, "sha256": report["marker_sha256"]}, sort_keys=True))
        return
    require(args.tasks is not None and 0 < args.tasks <= len(plan["provider_files"]), "Invalid HPLT scan rank count")
    binding = {
        **base_binding,
        "scan_tasks": args.tasks,
        "partitions": source_provider_projection.PARTITIONS,
        "partition_writer_sha256": sha256(Path(partitioned_projection.__file__).read_bytes()),
    }
    root = f"{args.output_root.rstrip('/')}/binding={file_binding}/tasks={args.tasks:05d}"
    if args.stage == "seal":
        receipt = seal(plan, binding, root, file_root, file_binding)
        print(json.dumps({"path": root + "/_complete.json", "sha256": sha256(stable_json(receipt))}, sort_keys=True))
        return
    require(
        args.maximum_provider_body_bytes == plan["expected_provider_body_bytes"],
        "Full HPLT needs the exact original byte cap",
    )
    rank = args.rank
    if rank is None:
        job = get_job_info()
        require(job is not None and job.num_tasks == args.tasks, "Iris tasks differ from the HPLT source assignment")
        assert job is not None
        rank = job.task_index
    require(0 <= rank < args.tasks, "Invalid original HPLT task rank")
    with TemporaryDirectory(prefix="hero-hplt-projection-") as temp:
        scan_task(plan, binding, root, file_root, file_binding, rank, Path(temp))


if __name__ == "__main__":
    main()
