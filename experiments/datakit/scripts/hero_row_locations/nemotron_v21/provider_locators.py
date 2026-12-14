# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Project and reconcile native Nemotron provider coordinates for a frozen Hero cluster."""

import argparse
import json
import os
import sqlite3
from contextlib import closing, contextmanager
from dataclasses import asdict, dataclass
from functools import cached_property
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, sleep
from unittest.mock import patch
from urllib.parse import urlsplit

import httpx
import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import HfApi, get_hf_file_metadata, get_session, hf_hub_url
from huggingface_hub.hf_file_system import HfFileSystemFile
from huggingface_hub.utils import HfHubHTTPError, build_hf_headers
from rigging.filesystem.buckets import filesystem_for

from experiments.datakit.store.normalized_provider_uuids import (
    NATIVE_UUID_LOCATOR_SCHEMA,
    native_uuid_selected_id_set_digest,
    project_provider_uuid_locators,
    summarize_provider_uuid_index,
)
from experiments.datakit.store.source_locator_index import (
    append_native_source_locator_file,
    initialize_native_source_locator_index,
)
from experiments.datakit.store.upstream_locators import SourceFile, SourceManifest, SourceRef

from .uuid_index import (
    HISTORICAL_TARGET_CLUSTER,
    MIB,
    download,
    pinned_json,
    publish_marker,
    read_bytes,
    require,
    sha256,
    stable_json,
    upload_content,
)

# isort: split

SCHEMA = "hero-cluster22-native-provider-locators-v1"
MAX_INDEX_BYTES = 512 * MIB
MAX_OUTPUT_BYTES = 8 * MIB
MAX_SOURCE_MARKER_BYTES = 16 * MIB
FILE_MARKER_CAP = 64 * 1024
STANDARD_ROWS = 2_000_000
LARGE_ROWS = 3_000_000
HUB_API_BATCH = 16
RETRIES = 5
TRANSIENT_STATUSES = {429, 500, 502, 503, 504}
RANGE_OVERHEAD_BYTES = 2 * MIB
SIGNED_CDN_TRANSPORT = "signed-cdn"
SIGNED_CDN_RANGE_INTERVAL = 0.25


@dataclass(frozen=True)
class LocatorRun:
    source: dict
    inventory: dict
    manifest: SourceManifest
    partitions: list
    large_footers: dict
    uuid_marker: str
    uuid_sha: str
    uuid_audit_sha: str
    uuid: dict
    root: str
    plan_sha256: str
    worker_sha256: str

    @cached_property
    def binding(self):
        return {
            "schema": SCHEMA,
            "source": self.inventory["source"],
            "source_sha256": self.inventory["source_sha256"],
            "plan_sha256": self.inventory["plan_sha256"],
            "production_plan_sha256": self.plan_sha256,
            "provider_inventory_sha256": self.source["provider_manifest"]["sha256"],
            "source_manifest_sha256": self.manifest.sha256,
            "uuid_index_marker": self.uuid_marker,
            "uuid_index_marker_sha256": self.uuid_sha,
            "uuid_index_audit_sha256": self.uuid_audit_sha,
            "worker_sha256": self.worker_sha256,
        }

    @cached_property
    def binding_sha(self):
        return sha256(stable_json(self.binding))

    @cached_property
    def output(self):
        return f"{self.root}/provider-locators/binding={self.binding_sha}"


def load_inventory(plan_path, plan_sha, source_name):
    plan = pinned_json(plan_path, plan_sha)
    target_cluster = plan.get("target_cluster", HISTORICAL_TARGET_CLUSTER)
    require(type(target_cluster) is int and target_cluster >= 0, "Invalid frozen target cluster")
    (source,) = (row for row in plan["sources"] if row["source"] == source_name)
    provider_ref = source["provider_manifest"]
    inventory = pinned_json(plan_path.parent / Path(provider_ref["path"]).name, provider_ref["sha256"], 32 * MIB)
    require(
        inventory["source"] == source_name
        and inventory["source_sha256"] == source["source_sha256"]
        and inventory["plan_sha256"] == plan["plan_sha256"]
        and inventory["provider_rows"] == source["provider_rows"]
        and inventory["selected_occurrences"] == source["selected_occurrences"],
        "Provider inventory diverges from frozen plan",
    )
    files = inventory["files"]
    partitions = inventory["provider_partitions"] + source["large_provider_batches"]
    all_indices = [item for batch in partitions for item in batch["items"]]
    require(
        [file["index"] for file in files] == list(range(source["provider_files"]))
        and sorted(all_indices) == list(range(len(files)))
        and len(partitions) == source["provider_partitions"]
        and sum(file["expected_provider_rows"] for file in files) == inventory["provider_rows"]
        and sum(file["expected_physical_matching_rows"] for file in files)
        == inventory["historical_physical_matching_rows"],
        "Frozen provider inventory partition, row count, or witness count differs",
    )
    large = {}
    if source["large_provider_footer_proof"]:
        reference = source["large_provider_footer_proof"]
        footer = pinned_json(plan_path.parent / Path(reference["path"]).name, reference["sha256"])
        require(footer["source_sha256"] == inventory["source_sha256"], "Large-file footer proof is for another source")
        large = {row["index"]: row for row in footer["files"]}
    large_indices = {item for batch in source["large_provider_batches"] for item in batch["items"]}
    require(large_indices == large.keys(), "Large provider partitions are missing footer proofs")
    for partition in partitions:
        require(
            len(partition["items"]) <= 16
            and partition["provisioned_bytes"]
            == sum(
                large[i]["uuid_column_compressed_bytes"] if i in large else files[i]["provisioned_uuid_column_bytes"]
                for i in partition["items"]
            )
            and partition["provisioned_bytes"] <= 1024 * MIB,
            "Provider partition exceeds its pinned budget",
        )
    for file in files:
        expected_uri = f"hf://datasets/{inventory['dataset']}@{inventory['provider_revision']}/{file['repository_path']}"
        require(
            file["uri"] == expected_uri
            and 0 < file["provisioned_uuid_column_bytes"] <= 64 * MIB
            and 0 < file["expected_provider_rows"] <= (LARGE_ROWS if file["index"] in large else STANDARD_ROWS),
            f"Invalid frozen source coordinate or budget for file {file['index']}",
        )
    manifest = SourceManifest(
        SourceRef(
            inventory["dataset"], files[0]["repository_path"].split("/", 1)[0], "train", inventory["provider_revision"]
        ),
        tuple(SourceFile(file["repository_path"], file["expected_provider_rows"]) for file in files),
        f"Original provider Parquet paths and row counts in verified frozen Hero cluster {target_cluster} "
        "reconstruction file order.",
    )
    return source, inventory, manifest, partitions, large


def load_run(plan_path, plan_sha, source_name, uuid_marker, uuid_sha, uuid_audit_sha, *, historical_worker_sha=None):
    """Bind a provider scan to the independently audited UUID index and frozen plan."""
    source, inventory, manifest, partitions, large = load_inventory(plan_path, plan_sha, source_name)
    uuid = pinned_json(uuid_marker, uuid_sha)
    binding = uuid["binding"]
    expected_index_root = source["reserved_output_prefix"] + "/uuid-index/binding=" + sha256(stable_json(binding))
    require(
        uuid_marker == f"{expected_index_root}/_complete.json"
        and uuid["binding_sha256"] == sha256(stable_json(binding))
        and uuid["complete_uuid_index"] is True
        and uuid["historical_selected_multiset_verified"] is True
        and binding["source"] == source_name
        and binding["source_sha256"] == inventory["source_sha256"]
        and binding["plan_sha256"] == inventory["plan_sha256"]
        and binding["production_plan_sha256"] == plan_sha
        and binding["provider_inventory_sha256"] == source["provider_manifest"]["sha256"]
        and uuid["summary"]["selected_main_rows"] == source["selected_occurrences"]
        and uuid["summary"]["indexed_shards"] == source["selected_ledgers"]
        and uuid["quality_counts"] == source["expected_quality_counts"]
        and uuid["index"]["path"] == f"{expected_index_root}/sha256={uuid['index']['sha256']}/uuid.sqlite",
        "UUID index does not bind the full frozen selection and provider inventory",
    )
    audit = pinned_json(expected_index_root + "/independent-index-audit.json", uuid_audit_sha)
    require(
        audit["source"] == source_name
        and audit["binding_sha256"] == uuid["binding_sha256"]
        and audit["uuid_completion_marker"] == uuid_marker
        and audit["uuid_completion_marker_sha256"] == uuid_sha
        and audit["index"] == uuid["index"]
        and audit["batches"] == source["normalized_uuid_partitions"]
        and audit["ledgers"] == source["selected_ledgers"]
        and audit["selected_occurrences"] == source["selected_occurrences"]
        and audit["selected_distinct_ids"] == uuid["historical_distinct_ids"]
        and audit["retained_duplicate_rows"] == uuid["summary"]["duplicate_rows"]
        and audit["quality_counts"] == source["expected_quality_counts"]
        and audit["archived_selected_multiset_verified_by_reducer"] is True
        and audit["independent_index_readback_verified"] is True
        and audit["complete_source_locators"] is False,
        "Independent UUID audit does not bind the exact frozen source",
    )
    return LocatorRun(
        source,
        inventory,
        manifest,
        partitions,
        large,
        uuid_marker,
        uuid_sha,
        uuid_audit_sha,
        uuid,
        source["reserved_output_prefix"],
        plan_sha,
        historical_worker_sha or sha256(Path(__file__).read_bytes()),
    )


def wait_retry(attempt, response):
    retry_after = response.headers.get("Retry-After", "") if response is not None else ""
    delay = max(2**attempt, min(int(retry_after), 55)) if retry_after.isdecimal() else 2**attempt
    sleep(delay)


def verify_provider_pins(inventory, indices, *, verify_xet=True):
    api = HfApi(token=True)
    for start in range(0, len(indices), HUB_API_BATCH):
        files = [inventory["files"][i] for i in indices[start : start + HUB_API_BATCH]]
        expected = {file["repository_path"]: file for file in files}
        for attempt in range(RETRIES):
            try:
                live = api.get_paths_info(
                    inventory["dataset"],
                    list(expected),
                    repo_type="dataset",
                    revision=inventory["provider_revision"],
                    token=True,
                )
                break
            except (httpx.TransportError, HfHubHTTPError) as error:
                response = getattr(error, "response", None)
                if attempt == RETRIES - 1 or (response is not None and response.status_code not in TRANSIENT_STATUSES):
                    raise
                wait_retry(attempt, response)
        require({row.path for row in live} == expected.keys(), "Pinned provider metadata returned the wrong file set")
        for row in live:
            file = expected[row.path]
            require(
                row.size == file["provider_size"]
                and row.blob_id == file["provider_git_blob"]
                and (not verify_xet or row.xet_hash == file["provider_xet_hash"])
                and row.lfs is not None
                and row.lfs.sha256 == file["provider_sha256"]
                and row.lfs.size == row.size,
                f"Pinned Hugging Face file identity changed: {row.path}",
            )


def verified_cdn_location(scope: dict, file: dict) -> str:
    """Resolve one authenticated, pinned original file into its signed CDN location."""
    url = hf_hub_url(scope["dataset"], file["repository_path"], repo_type="dataset", revision=scope["provider_revision"])
    metadata = get_hf_file_metadata(url, token=True, timeout=45)
    location = urlsplit(metadata.location)
    require(
        metadata.commit_hash == scope["provider_revision"]
        and metadata.etag == file["provider_sha256"]
        and metadata.size == file["provider_size"]
        and location.scheme == "https"
        and location.hostname in {"us.aws.cdn.hf.co", "cas-bridge.xethub.hf.co"}
        and location.username is None
        and location.password is None
        and location.port in {None, 443}
        and location.query,
        f"Signed provider location does not bind the pinned original file {file['index']}",
    )
    return metadata.location


@contextmanager
def bound_provider_ranges(
    inventory,
    file,
    *,
    signed_location: str | None = None,
    request_interval: float = 0.0,
    retry_body_bytes: int = RANGE_OVERHEAD_BYTES,
):
    """Require actual 206 ranges and hard-bound all payload bytes including retries."""
    endpoint = signed_location or hf_hub_url(
        inventory["dataset"], file["repository_path"], repo_type="dataset", revision=inventory["provider_revision"]
    )
    hub = signed_location is None
    size = file["provider_size"]
    limit = file["provisioned_uuid_column_bytes"] + retry_body_bytes
    transfer = {"provider_range_response_body_bytes": 0, "provider_range_requests": 0}
    if not hub:
        transfer.update(provider_range_throttles=0, provider_range_transient_errors=0)
    next_request = 0.0

    def fetch(_stream, start, end):
        nonlocal next_request
        end = min(size, end)
        count = end - start
        for attempt in range(RETRIES):
            require(
                0 < count <= limit - transfer["provider_range_response_body_bytes"],
                f"Provider transport projection exceeds pinned file budget {file['index']}",
            )
            delay = next_request - monotonic()
            if delay > 0:
                sleep(delay)
            next_request = monotonic() + request_interval
            headers = build_hf_headers(token=True) if hub else {}
            headers.update({"Range": f"bytes={start}-{end - 1}", "Accept-Encoding": "identity"})
            transfer["provider_range_requests"] += 1
            response = None
            try:
                with get_session().stream(
                    "GET", endpoint, headers=headers, follow_redirects=hub, timeout=45
                ) as response:
                    if response.status_code not in TRANSIENT_STATUSES:
                        require(
                            response.status_code == 206
                            and response.headers.get("Content-Range") == f"bytes {start}-{end - 1}/{size}",
                            f"Original provider range rejected for file {file['index']}: HTTP {response.status_code}",
                        )
                        chunks = bytearray()
                        for chunk in response.iter_raw(chunk_size=65536):
                            transfer["provider_range_response_body_bytes"] += len(chunk)
                            require(
                                len(chunks) + len(chunk) <= count
                                and transfer["provider_range_response_body_bytes"] <= limit,
                                f"Provider reply exceeded declared range for file {file['index']}",
                            )
                            chunks.extend(chunk)
                        require(len(chunks) == count, f"Provider range truncated for file {file['index']}")
                        return bytes(chunks)
                    if not hub:
                        key = (
                            "provider_range_throttles"
                            if response.status_code == 429
                            else "provider_range_transient_errors"
                        )
                        transfer[key] += 1
            except httpx.TransportError:
                if not hub:
                    transfer["provider_range_transient_errors"] += 1
                if attempt == RETRIES - 1:
                    if not hub:
                        # The capability is only for this file and must stay out of logs.
                        raise RuntimeError(f"Signed original range failed for file {file['index']}") from None
                    raise
            if attempt == RETRIES - 1:
                raise RuntimeError(f"Provider range retry budget exhausted for file {file['index']}")
            wait_retry(attempt, response)
        raise AssertionError("range retry loop ended without result")

    with patch.object(HfFileSystemFile, "_fetch_range", fetch):
        yield transfer


def file_prefix(run, index):
    return f"{run.output}/files/{index:06d}"


def check_file_report(run, file, report):
    expected = {
        "complete_provider_file": True,
        "proof_type": "retained_provider_uuid",
        "index": file["index"],
        "provider_path": file["repository_path"],
        "provider_uri": file["uri"],
        "binding_sha256": run.uuid["binding_sha256"],
        "locator_binding_sha256": run.binding_sha,
        "source_manifest_sha256": run.manifest.sha256,
        "provider_rows": file["expected_provider_rows"],
        "matching_provider_rows": file["expected_physical_matching_rows"],
        "distinct_selected_ids": file["expected_distinct_selected_ids"],
        "selected_id_set_sha256": file["expected_selected_id_set_sha256"],
        "archived_candidate_marker_sha256": file["historical_marker_sha256"],
        "text_read": False,
    }
    mismatches = {key: (value, report.get(key)) for key, value in expected.items() if report.get(key) != value}
    require(not mismatches, f"Provider file {file['index']} diverges from archived expectations: {mismatches}")
    if file["index"] in run.large_footers:
        footer_bytes = run.large_footers[file["index"]]["uuid_column_compressed_bytes"]
        require(report["projected_column_bytes"] == footer_bytes, "Large provider UUID footer changed")


def read_file_report(run, file):
    marker = file_prefix(run, file["index"]) + "/_complete.json"
    raw = read_bytes(marker, FILE_MARKER_CAP)

    report = json.loads(raw)
    check_file_report(run, file, report)
    require(
        report["matches"] == f"{file_prefix(run, file['index'])}/sha256={report['matches_sha256']}/locators.parquet"
        and 0 < report["matches_size"] <= MAX_OUTPUT_BYTES,
        "Invalid sealed locator payload",
    )
    return marker, sha256(raw), report


def scan_file(run, file, index_path, work):
    prefix = file_prefix(run, file["index"])
    marker = prefix + "/_complete.json"
    fs, key = filesystem_for(marker)
    if fs.exists(key):
        read_file_report(run, file)
        return
    temp = work / f"{file['index']}.parquet"
    with bound_provider_ranges(run.inventory, file) as transfer:
        proof = project_provider_uuid_locators(
            file["uri"],
            run.inventory["provider_uuid_field"],
            str(index_path),
            run.uuid["binding_sha256"],
            str(temp),
            expected_provider_rows=file["expected_provider_rows"],
            max_read_bytes=file["provisioned_uuid_column_bytes"],
            max_sort_rows=LARGE_ROWS if file["index"] in run.large_footers else STANDARD_ROWS,
        )
    proof.update(
        index=file["index"],
        provider_path=file["repository_path"],
        provider_uri=file["uri"],
        locator_binding_sha256=run.binding_sha,
        source_manifest_sha256=run.manifest.sha256,
        archived_candidate_marker_sha256=file["historical_marker_sha256"],
        **transfer,
    )
    check_file_report(run, file, proof)
    payload = upload_content(temp, prefix, "locators.parquet", MAX_OUTPUT_BYTES)
    proof.update(matches=payload["path"], matches_sha256=payload["sha256"], matches_size=payload["size"])
    publish_marker(marker, proof)
    temp.unlink()
    print(stable_json({"file": file["index"], "marker": marker, **transfer}).decode(), flush=True)


def download_uuid(run, path):
    payload = run.uuid["index"]
    download(payload["path"], path, payload["size"], payload["sha256"], MAX_INDEX_BYTES)
    require(
        summarize_provider_uuid_index(str(path), run.uuid["binding_sha256"]) == run.uuid["summary"],
        "UUID index bytes differ from the audited receipt",
    )


def scan(run, assignments, work, deadline):
    index_path = work / "uuid.sqlite"
    download_uuid(run, index_path)
    for batch in assignments:
        require(monotonic() < deadline, "Provider scan reached its assignment wall-clock limit")
        verify_provider_pins(run.inventory, batch)
        for index in batch:
            require(monotonic() < deadline, "Provider scan reached its file-start wall-clock limit")
            scan_file(run, run.inventory["files"][index], index_path, work)


def read_and_verify_payload(run, file, proof):
    raw = read_bytes(proof["matches"], MAX_OUTPUT_BYTES)
    require(
        len(raw) == proof["matches_size"] and sha256(raw) == proof["matches_sha256"],
        f"Locator Parquet content changed: {file['index']}",
    )
    parquet = pq.ParquetFile(pa.BufferReader(raw))
    require(
        parquet.schema_arrow.equals(NATIVE_UUID_LOCATOR_SCHEMA)
        and parquet.metadata.num_rows == proof["matching_provider_rows"],
        "Invalid locator Parquet schema or count",
    )
    rows = parquet.read().to_pylist()
    offsets = [row["file_row_offset"] for row in rows]
    require(
        offsets == sorted(set(offsets))
        and (not offsets or 0 <= offsets[0] <= offsets[-1] < proof["provider_rows"])
        and native_uuid_selected_id_set_digest({row["id"] for row in rows}) == proof["selected_id_set_sha256"]
        and sum(row["is_selected_main"] for row in rows) == proof["selected_main_provider_rows"],
        f"Locator coordinates or canonical coverage differ from receipt for {file['index']}",
    )
    return rows


def verify_main_coverage(run, coverage, work):
    marker = pinned_json(
        run.inventory["historical_selected_index_marker"], run.inventory["historical_selected_index_marker_sha256"]
    )
    expected_rows = run.inventory["selected_occurrences"]
    require(
        marker["binding"] == {"source_sha256": run.inventory["source_sha256"]}
        and marker["index_sha256"] == run.inventory["historical_selected_index_sha256"]
        and marker["selected_occurrences"] == expected_rows
        and marker["distinct_ids"] == run.uuid["historical_distinct_ids"],
        "Historical selected reference differs from frozen inventory",
    )
    index_path = work / "historical.sqlite"
    fs, key = filesystem_for(marker["index_path"])
    download(marker["index_path"], index_path, fs.size(key), marker["index_sha256"], MAX_INDEX_BYTES)
    coverage.execute("ATTACH DATABASE ? AS historical", (index_path.resolve().as_uri() + "?mode=ro",))
    require(
        coverage.execute("SELECT COUNT(*), SUM(occurrences) FROM historical.selected").fetchone()
        == (marker["distinct_ids"], expected_rows),
        "Historical selected index counts differ from its receipt",
    )
    require(
        not coverage.execute(
            "SELECT provider_uuid FROM native.records WHERE is_main=1 EXCEPT SELECT provider_uuid FROM seen_main"
        ).fetchone(),
        "At least one immutable selected main UUID lacks a physical witness",
    )
    require(
        not coverage.execute("SELECT id FROM historical.selected EXCEPT SELECT id FROM seen_main").fetchone()
        and not coverage.execute("SELECT id FROM seen_main EXCEPT SELECT id FROM historical.selected").fetchone(),
        "Exact selected canonical-ID coverage differs from the historical index",
    )
    return coverage.execute("SELECT COUNT(*) FROM seen_main").fetchone()[0]


def write_source_marker(uri, payload):
    raw = stable_json(payload)
    require(len(raw) <= MAX_SOURCE_MARKER_BYTES, "Source seal exceeds budget")
    fs, key = filesystem_for(uri)
    if fs.exists(key):
        require(read_bytes(uri, MAX_SOURCE_MARKER_BYTES) == raw, "Source seal already exists with different evidence")
    else:
        with fs.open(key, "wb") as stream:
            stream.write(raw)
    require(read_bytes(uri, MAX_SOURCE_MARKER_BYTES) == raw, "Source seal failed readback")
    return sha256(raw)


def reduce(run, work, deadline):
    uuid_path = work / "uuid.sqlite"
    download_uuid(run, uuid_path)
    locator_path = work / "locators.sqlite"
    initialize_native_source_locator_index(str(locator_path), run.manifest, run.uuid["binding_sha256"])
    files = []
    with closing(sqlite3.connect((work / "coverage.sqlite").resolve().as_uri(), uri=True)) as coverage, coverage:
        coverage.execute("ATTACH DATABASE ? AS native", (uuid_path.resolve().as_uri() + "?mode=ro",))
        coverage.execute("CREATE TABLE seen_main (provider_uuid BLOB PRIMARY KEY, id BLOB NOT NULL) WITHOUT ROWID")
        coverage.execute("CREATE INDEX seen_main_ids ON seen_main(id)")
        for file in run.inventory["files"]:
            require(monotonic() < deadline, "Source reduce wall-clock limit reached")
            marker, marker_sha, proof = read_file_report(run, file)
            rows = read_and_verify_payload(run, file, proof)
            coverage.execute("CREATE TEMP TABLE observed(provider_uuid BLOB,id BLOB,is_main INTEGER)")
            coverage.executemany(
                "INSERT INTO observed VALUES (?,?,?)",
                ((row["provider_uuid"], row["id"], row["is_selected_main"]) for row in rows),
            )
            require(
                not coverage.execute(
                    "SELECT 1 FROM observed o LEFT JOIN native.records r USING(provider_uuid)"
                    " WHERE r.id IS NULL OR o.id!=r.id OR o.is_main!=r.is_main LIMIT 1"
                ).fetchone(),
                f"Unbound native UUID, canonical ID or selected-main flag in file {file['index']}",
            )
            coverage.execute("INSERT OR IGNORE INTO seen_main SELECT provider_uuid,id FROM observed WHERE is_main=1")
            coverage.execute("DROP TABLE observed")
            append_native_source_locator_file(
                str(locator_path),
                run.manifest,
                proof,
                max_file_bytes=MAX_OUTPUT_BYTES,
                transaction_rows=50000,
            )
            files.append(
                {
                    "index": file["index"],
                    "provider_rows": proof["provider_rows"],
                    "marker": marker,
                    "marker_sha256": marker_sha,
                    "distinct_selected_ids": proof["distinct_selected_ids"],
                    "physical_witnesses": proof["matching_provider_rows"],
                    "selected_main_provider_rows": proof["selected_main_provider_rows"],
                    "selected_id_set_sha256": proof["selected_id_set_sha256"],
                    "output": {
                        "path": proof["matches"],
                        "size": proof["matches_size"],
                        "sha256": proof["matches_sha256"],
                    },
                }
            )
            if len(files) % 256 == 0:
                coverage.commit()
                print(stable_json({"reconciled_provider_files": len(files)}).decode(), flush=True)
        main_uuids = verify_main_coverage(run, coverage, work)

    physical = sum(row["physical_witnesses"] for row in files)
    selected_main_rows = sum(row["selected_main_provider_rows"] for row in files)
    distinct = run.uuid["historical_distinct_ids"]
    require(
        physical == run.inventory["historical_physical_matching_rows"]
        and main_uuids == run.uuid["summary"]["main_provider_uuids"],
        "Physical coverage or main UUID coverage differs from frozen expectations",
    )
    with closing(sqlite3.connect(locator_path)) as locator:
        require(
            locator.execute("SELECT COUNT(*),SUM(match_count),SUM(is_main) FROM documents").fetchone()
            == (distinct, physical, distinct)
            and locator.execute("SELECT COUNT(*) FROM alternatives").fetchone() == (physical - distinct,)
            and locator.execute("SELECT COUNT(*) FROM chunks").fetchone() == (len(files),)
            and locator.execute("SELECT COUNT(*) FROM native_progress").fetchone() == (0,)
            and locator.execute("PRAGMA quick_check").fetchone() == ("ok",),
            "Compact source locator index differs from all ordered audited physical witnesses",
        )
        require(
            locator.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()[0] == 0,
            "Source locator WAL checkpoint blocked",
        )
    manifest_path = work / "manifest.json"
    manifest_path.write_bytes(stable_json(asdict(run.manifest)).rstrip(b"\n"))
    require(sha256(manifest_path.read_bytes()) == run.manifest.sha256, "Source manifest digest differs")
    report = {
        **run.binding,
        "locator_binding_sha256": run.binding_sha,
        "complete_source_locators": True,
        "selected_occurrences": run.inventory["selected_occurrences"],
        "historical_selected_distinct_ids": distinct,
        "physical_witnesses": physical,
        "selected_main_provider_rows": selected_main_rows,
        "selected_main_distinct_uuids": main_uuids,
        "distinct_selected_ids": distinct,
        "alternate_physical_witnesses": physical - distinct,
        "provider_files": len(files),
        "provider_rows": sum(row["provider_rows"] for row in files),
        "provider_revision": run.inventory["provider_revision"],
        "provider_uuid_field": run.inventory["provider_uuid_field"],
        "source_manifest": upload_content(manifest_path, run.output, "manifest.json", MAX_OUTPUT_BYTES),
        "locator_index": upload_content(locator_path, run.output, "locators.sqlite", MAX_INDEX_BYTES),
        "historical_selected_multiset_verified": True,
        "every_provider_file_verified": True,
        "exact_selected_main_uuid_coverage": True,
        "files": files,
        "text_read": False,
        "vector_payload_bytes_read": 0,
    }
    require(report["provider_rows"] == run.inventory["provider_rows"], "Original provider row count differs")
    marker = run.output + "/_complete.json"
    digest = write_source_marker(marker, report)
    print(stable_json({"marker": marker, "marker_sha256": digest, "physical_witnesses": physical}).decode(), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["plan", "describe", "scan", "reduce", "footer"])
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--source", required=True)
    parser.add_argument("--uuid-marker")
    parser.add_argument("--uuid-marker-sha256")
    parser.add_argument("--uuid-audit-sha256")
    parser.add_argument("--probe-file", type=int)
    parser.add_argument("--replicas", type=int, default=1)
    parser.add_argument("--work-seconds", type=int, default=5400)
    args = parser.parse_args()
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    if args.mode in {"plan", "footer"}:
        source, inventory, manifest, partitions, _ = load_inventory(args.plan, args.plan_sha256, args.source)
        if args.mode == "footer":
            require(
                args.probe_file is not None and 0 <= args.probe_file < len(manifest.files), "Provide valid file index"
            )
            file = inventory["files"][args.probe_file]
            verify_provider_pins(inventory, [args.probe_file])
            with bound_provider_ranges(inventory, file) as transfer:
                fs, key = filesystem_for(file["uri"])
                with fs.open(key, "rb", block_size=65536) as reader:
                    require(
                        pq.ParquetFile(reader).metadata.num_rows == file["expected_provider_rows"],
                        "Footer count differs",
                    )
            print(json.dumps({"file": args.probe_file, **transfer}))
        else:
            print(
                json.dumps(
                    {
                        "source": source["source"],
                        "partitions": len(partitions),
                        "files": len(manifest.files),
                        "provider_rows": inventory["provider_rows"],
                        "selected_occurrences": source["selected_occurrences"],
                        "physical_witnesses": inventory["historical_physical_matching_rows"],
                        "manifest_sha256": manifest.sha256,
                    }
                )
            )
        return
    require(
        args.uuid_marker and args.uuid_marker_sha256 and args.uuid_audit_sha256,
        "Exact UUID completion URI, seal digest, and independent audit digest required",
    )
    run = load_run(
        args.plan, args.plan_sha256, args.source, args.uuid_marker, args.uuid_marker_sha256, args.uuid_audit_sha256
    )
    if args.mode == "describe":
        print(
            json.dumps(
                {
                    **run.binding,
                    "locator_binding_sha256": run.binding_sha,
                    "output": run.output,
                    "marker": run.output + "/_complete.json",
                }
            )
        )
        return
    require(0 < args.work_seconds <= 10800, "Invalid work limit")
    deadline = monotonic() + args.work_seconds
    with TemporaryDirectory(prefix="hero-native-provider-") as temporary:
        work = Path(temporary)
        if args.mode == "reduce":
            reduce(run, work, deadline)
            return
        if args.probe_file is not None:
            require(
                args.replicas == 1 and 0 <= args.probe_file < len(run.manifest.files), "Probe file or replicas invalid"
            )
            assignments = [[args.probe_file]]
        else:
            rank = int(os.environ["IRIS_TASK_ID"].rsplit("/", 1)[1].split(":", 1)[0])
            require(int(os.environ["IRIS_NUM_TASKS"]) == args.replicas, "Iris task count differs from launch plan")
            require(0 <= rank < args.replicas <= 16, "Invalid provider scan replica assignment")
            assignments = [batch["items"] for batch in run.partitions[rank :: args.replicas]]
        scan(run, assignments, work, deadline)


if __name__ == "__main__":
    main()
