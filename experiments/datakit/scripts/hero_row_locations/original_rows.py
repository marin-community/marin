# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Locate frozen occurrences in pinned original provider files.

Native UUID projection reads only the identity column. Canonical content
replay retains every original match for transforms with at most one document
per input record. The same partitioned join and audit serve both routes.
"""

import argparse
import gzip
import hashlib
import json
import logging
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, nullcontext
from io import TextIOWrapper
from pathlib import Path
from tempfile import TemporaryDirectory

import dupekit
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import zstandard
from iris.cluster.client.job_info import get_job_info
from rigging.filesystem import cluster_config
from rigging.filesystem.buckets import filesystem_for
from s3fs import S3File

from experiments.datakit.scripts.hero_row_locations.nemotron_code.identity import marker_for, parse_ids, partition_table
from experiments.datakit.scripts.hero_row_locations.nemotron_code.join_partition import (
    BINDING_FIELDS,
    PARTITIONS,
    PROVIDER_FIELDS,
    audit_partition,
    join_partition,
)
from experiments.datakit.scripts.hero_row_locations.nemotron_code.project import (
    FOOTER_CAP,
    BoundedRemoteFile,
    parquet_footer,
    provider_snapshot,
)
from experiments.datakit.scripts.hero_row_locations.nemotron_v21.provider_locators import (
    SIGNED_CDN_RANGE_INTERVAL,
    SIGNED_CDN_TRANSPORT,
    bound_provider_ranges,
    verified_cdn_location,
    verify_provider_pins,
)
from experiments.datakit.scripts.hero_row_locations.nemotron_v21.uuid_index import (
    GIB,
    MIB,
    download,
    pinned_json,
    publish_marker,
    read_bytes,
    require,
    selected_ledger,
    sha256,
    stable_json,
    upload_content,
)
from experiments.datakit.scripts.metadata_cluster_reconstruction import _recipe
from experiments.datakit.store.normalized_provider_uuids import (
    _column_bytes,
    provider_identity_key,
    read_normalized_provider_uuids,
)
from experiments.datakit.store.provider_reconstruction import provider_normalizer
from experiments.datakit.store.reconstruct_selected_source import PROVIDER_COLUMNS

LOG = logging.getLogger(__name__)
PLAN_SCHEMA = "hero-original-row-location-plan-v1"
SOURCE_SCHEMA = "hero-original-row-locations-v1"
MAX_PLAN = 8 * MIB
MAX_PART = 512 * MIB
MAX_TASK_BINDINGS = 64 * MIB
MAX_FILE_WITNESSES = 32 * MIB
MAX_PROVIDER_BYTES = GIB
MAX_VERIFIED_PARQUET_BYTES = 4 * GIB
COMPRESSED_CONDITIONAL_READAHEAD_BYTES = 8 * MIB
MAX_NORMALIZED_SHARD = 128 * MIB
BLOOM_FALSE_POSITIVE_RATE = 0.01
# At a 1% false-positive rate this cardinality fits the existing 512 MiB cap.
MAX_BLOOM_BINDINGS = 400_000_000
PRIVATE = "s3://marin-us-east-02a/marin/user/"
SOURCE_PREFIXES = ("s3://marin-na/", "s3://marin-us-east-02a/")
BINDING_SCHEMA = pa.schema(BINDING_FIELDS.items())
PROVIDER_SCHEMA = pa.schema(PROVIDER_FIELDS.items())
KEY_SCHEMA = pa.schema([("provider_uuid", pa.binary(16))])


def load_plan(path: str, digest: str, route: Path) -> dict:
    """Verify the explicit source, original inventory, and frozen run scope."""
    plan = pinned_json(path, digest, MAX_PLAN)
    files = plan["provider_files"]
    hub = plan.get("hub_provider")
    require(
        plan["schema"] == PLAN_SCHEMA
        and plan["worker_sha256"] == sha256(Path(__file__).read_bytes())
        and plan["kind"] in {"native-uuid", "canonical-content"}
        and (hub is None or hub.get("transport") in {None, SIGNED_CDN_TRANSPORT})
        and (
            "native_uuid_filter" not in plan or (plan["native_uuid_filter"] == "bloom" and plan["kind"] == "native-uuid")
        )
        and plan["output_root"].startswith(PRIVATE)
        and len(plan["ledgers"]) == len(set(plan["ledgers"])) >= plan["key_tasks"] > 0
        and 0 < plan["scan_tasks"] <= len(files)
        and sum(plan["quality_counts"].values()) == plan["selected_occurrences"] > 0
        and [file["index"] for file in files] == list(range(len(files)))
        and len({file["uri"] for file in files}) == len(files)
        and all(
            (
                file["uri"].startswith(SOURCE_PREFIXES)
                if hub is None
                else (
                    plan["kind"] == "native-uuid"
                    and file["uri"]
                    == f"hf://datasets/{hub['dataset']}@{hub['provider_revision']}/{file['repository_path']}"
                    and file["provider_size"] == file["pin"]["size"]
                    and file["provider_sha256"] == file["original_pin"]["sha256"]
                    and file["provisioned_uuid_column_bytes"] == file["max_bytes"]
                )
            )
            and (
                file["uri"].endswith(".parquet")
                or (
                    plan["kind"] == "canonical-content" and file["uri"].endswith((".json.gz", ".jsonl.gz", ".jsonl.zst"))
                )
            )
            and (
                (file.get("read_mode") is None and 0 < file["max_bytes"] <= MAX_PROVIDER_BYTES)
                or (
                    file.get("read_mode") == "verified-local-parquet"
                    and plan["kind"] == "canonical-content"
                    and hub is None
                    and file["uri"].endswith(".parquet")
                    and 0 < file["pin"]["size"] <= MAX_VERIFIED_PARQUET_BYTES
                    and len(file["original_pin"]["sha256"]) == 64
                    and 0 < file["max_bytes"] <= file["pin"]["size"] + MIB
                )
            )
            and (
                (file["rows"] is not None and file["rows"] > 0)
                or (
                    plan["kind"] == "canonical-content"
                    and not file["uri"].endswith(".parquet")
                    and len(file["original_pin"]["sha256"]) == 64
                    and plan["expected_provider_rows"] > 0
                )
            )
            and file["pin"]["size"] == file["original_pin"]["size"] > 0
            for file in files
        ),
        "Invalid frozen original-row plan",
    )
    require(sha256(route.read_bytes()) == plan["legacy_config_sha256"], "Historical bucket route differs")
    route_dir = str(route.parent.resolve())
    if route_dir not in cluster_config.MARIN_CLUSTER_CONFIG_DIRS:
        cluster_config.MARIN_CLUSTER_CONFIG_DIRS = (*cluster_config.MARIN_CLUSTER_CONFIG_DIRS, route_dir)
        cluster_config.reset_data_config_cache()
    buckets = cluster_config.data_buckets()
    require(
        buckets["marin-na"].store == cluster_config.StoreType.R2
        and buckets["marin-us-east-02a"].store == cluster_config.StoreType.COREWEAVE,
        "Original and result buckets do not match the pinned backends",
    )
    return plan


def source_root(plan: dict, digest: str) -> str:
    return f"{plan['output_root']}/plan={digest}"


def normalized_scope(plan: dict) -> dict:
    return {
        key: plan[key]
        for key in ("source", "target_cluster", "normalized_main_output_dir", "normalized_duplicate_output_dir")
    }


def ledger_bindings(plan: dict, rank: int) -> tuple[pa.Table, dict]:
    """Bind one ledger's ordered occurrence coordinates to its original lookup key."""
    uri = plan["ledgers"][rank]
    marker = marker_for(uri)
    proof = json.loads(read_bytes(marker, MIB))
    scope = normalized_scope(plan)
    ledger = {
        "selection_marker": marker,
        "selection_ledger": uri,
        "cluster_path": proof["manifest"]["cluster"],
        "ordered_occurrences_sha256": proof["ordered_occurrences_sha256"],
        "quality_counts": proof["quality_counts"],
        "selected_occurrences": proof["selected_occurrences"],
    }
    selected, main, duplicates, marker_sha, ledger_sha = selected_ledger(scope, ledger)
    occurrences = pa.table(
        {
            "id": pa.array(parse_ids(selected["id"].to_pylist()), type=pa.binary(16)),
            "ledger_index": pa.array([rank] * len(selected), type=pa.int32()),
            "normalized_row": selected["normalized_row"].cast(pa.int64()),
            "quality_bucket": selected["quality_bucket"].cast(pa.int32()),
        }
    )
    if plan["kind"] == "native-uuid":
        identities, _ = read_normalized_provider_uuids(
            selected,
            main,
            duplicates,
            plan["normalized_field"],
            expected_order_sha256=ledger["ordered_occurrences_sha256"],
            max_read_bytes=MAX_NORMALIZED_SHARD,
        )
        # Duplicate rows are evidence for the selected content ID. Restore the
        # selected occurrence coordinates before joining original UUIDs.
        keys = identities.select(["id", "provider_uuid"]).append_column(
            "is_main", pc.equal(identities["normalized_branch"], "main")
        )
        keys = (
            keys.group_by(["id", "provider_uuid"])
            .aggregate([("is_main", "any")])
            .rename_columns(["id", "provider_uuid", "is_main"])
        )
        bindings = occurrences.join(keys, keys="id", join_type="left outer").select(BINDING_SCHEMA.names)
    else:
        observed = sha256(
            b"".join(
                json.dumps([row["id"], row["normalized_row"]], separators=(",", ":")).encode() + b"\n"
                for row in selected.select(["id", "normalized_row"]).to_pylist()
            )
        )
        require(observed == ledger["ordered_occurrences_sha256"], "Selected content occurrence digest differs")
        bindings = (
            occurrences.append_column("provider_uuid", occurrences["id"])
            .append_column("is_main", pa.array([True] * len(occurrences), type=pa.bool_()))
            .select(BINDING_SCHEMA.names)
        )
    mains = bindings.filter(bindings["is_main"])
    require(
        len(mains) == len(selected)
        and len(mains.group_by(["normalized_row"]).aggregate([])) == len(selected)
        and all(bindings[field].null_count == 0 for field in BINDING_SCHEMA.names),
        "Selected occurrences do not have exactly one lookup identity",
    )
    return bindings.cast(BINDING_SCHEMA), {
        "ledger": rank,
        "ledger_sha256": ledger_sha,
        "marker_sha256": marker_sha,
        "selected_occurrences": len(selected),
        "binding_rows": len(bindings),
        "quality_counts": proof["quality_counts"],
    }


def write_table(table: pa.Table, work: Path, name: str, root: str, cap: int) -> dict:
    local = work / name
    pq.write_table(table, local, compression="zstd")
    return {**upload_content(local, root, name, cap), "rows": len(table)}


def read_table(ref: dict, schema: pa.Schema, cap: int) -> pa.Table:
    raw = read_bytes(ref["path"], cap)
    require(len(raw) == ref["size"] and sha256(raw) == ref["sha256"], "Parquet object digest differs")
    table = pq.read_table(pa.BufferReader(raw), use_threads=False)
    require(table.schema.equals(schema) and len(table) == ref["rows"], "Parquet shape differs from its receipt")
    return table


def control(root: str, digest: str, cap: int = MIB) -> dict:
    marker = json.loads(read_bytes(root + "/_complete.json", cap))
    require(marker["plan_sha256"] == digest, f"Receipt belongs to another plan: {root}")
    return marker


def selection_keys(plan: dict, digest: str, root: str, rank: int, work: Path) -> dict:
    tasks = plan["key_tasks"]
    indices = range(rank, len(plan["ledgers"]), tasks)
    tables, reports = [], []
    for index in indices:
        table, report = ledger_bindings(plan, index)
        tables.append(table)
        reports.append(report)
    path = f"{root}/keys/task={rank:05d}"
    binding_table = pa.concat_tables(tables)
    receipt = {
        "plan_sha256": digest,
        "task": rank,
        "ledgers": reports,
        "bindings": write_table(binding_table, work, "bindings.parquet", path, MAX_TASK_BINDINGS),
    }
    publish_marker(path + "/_complete.json", receipt)
    return receipt


def prepare_keys(plan: dict, digest: str, root: str, work: Path) -> dict:
    seal_ref = plan["selection_seal"]
    seal = pinned_json(seal_ref["uri"], seal_ref["sha256"])
    summary_ref = plan["selection_summary"]
    require(
        seal["complete_frozen_selection"]
        and seal["cluster_id"] == plan["target_cluster"]
        and all(seal["objects"]["selection-summary.json"][key] == summary_ref[key] for key in ("uri", "sha256")),
        "Selection summary does not belong to the frozen cluster",
    )
    summary = pinned_json(summary_ref["uri"], summary_ref["sha256"], 32 * MIB)
    require(
        summary["sources"][plan["source"]]
        == {key: plan[key] for key in ("ledgers", "quality_counts", "selected_occurrences")},
        "Plan omits or changes frozen source ledgers",
    )
    tables, quality, ledger_rows = [], Counter(), 0
    prefixes = [f"{root}/keys/task={rank:05d}" for rank in range(plan["key_tasks"])]
    with ThreadPoolExecutor(max_workers=12) as pool:
        reports = list(pool.map(lambda prefix: control(prefix, digest), prefixes))
        tables = list(pool.map(lambda item: read_table(item["bindings"], BINDING_SCHEMA, MAX_TASK_BINDINGS), reports))
    for rank, report in enumerate(reports):
        entries = report["ledgers"]
        require(
            report["task"] == rank
            and [item["ledger"] for item in entries] == list(range(rank, len(plan["ledgers"]), plan["key_tasks"]))
            and sum(item["binding_rows"] for item in entries) == len(tables[rank]),
            "Key task receipt differs from its pinned shard assignment",
        )
        for item in entries:
            quality.update(item["quality_counts"])
            ledger_rows += item["selected_occurrences"]
    combined = pa.concat_tables(tables)
    require(
        ledger_rows == len(combined.filter(combined["is_main"])) == plan["selected_occurrences"]
        and quality == plan["quality_counts"],
        "Frozen binding quality buckets or occurrence counts changed",
    )
    path = root + "/partitioned-keys"
    parts = {
        str(index): write_table(table, work, f"part-{index:02d}.parquet", path, MAX_PART)
        for index, table in partition_table(combined)
    }
    filter_ref = None
    if plan["kind"] == "native-uuid":
        if plan.get("native_uuid_filter") == "bloom":
            filter_ref = write_uuid_bloom(combined["provider_uuid"], work, path)
        else:
            keys = pa.Table.from_arrays([pc.unique(combined["provider_uuid"])], schema=KEY_SCHEMA)
            filter_ref = write_table(keys, work, "selected-uuids.parquet", path, MAX_PART)
    receipt = {"plan_sha256": digest, "parts": parts, "quality_counts": dict(quality), "filter": filter_ref}
    publish_marker(path + "/_complete.json", receipt)
    return receipt


def write_uuid_bloom(uuids: pa.ChunkedArray, work: Path, root: str) -> dict:
    """Store a bounded candidate filter over every main and alternate UUID.

    The partition join still compares full UUIDs for every candidate witness.
    """
    require(0 < len(uuids) <= MAX_BLOOM_BINDINGS, "Native UUID bloom exceeds the planned capacity")
    bloom = dupekit.Bloom(len(uuids), BLOOM_FALSE_POSITIVE_RATE)
    for chunk in uuids.chunks:
        bloom.update(int.from_bytes(value, "big", signed=True) for value in chunk.to_pylist())
    path = work / "selected-uuids.bloom"
    bloom.save(path)
    return {**upload_content(path, root, path.name, MAX_PART), "algorithm": "dupekit-bloom-v1"}


def native_candidate_offsets(plan: dict, keys: dict, work: Path) -> Callable[[pa.ChunkedArray], pa.Array]:
    ref = keys["filter"]
    if plan.get("native_uuid_filter") == "bloom":
        require(ref["algorithm"] == "dupekit-bloom-v1", "Unexpected native UUID filter format")
        path = work / "selected-uuids.bloom"
        download(ref["path"], path, ref["size"], ref["sha256"], MAX_PART)
        bloom = dupekit.Bloom.load(path)

        def bloom_offsets(values: pa.ChunkedArray) -> pa.Array:
            return pa.array(
                [
                    index
                    for index, value in enumerate(values.to_pylist())
                    if int.from_bytes(value, "big", signed=True) in bloom
                ],
                type=pa.int64(),
            )

        return bloom_offsets

    selected_uuids = read_table(ref, KEY_SCHEMA, MAX_PART)["provider_uuid"]

    def exact_offsets(values: pa.ChunkedArray) -> pa.Array:
        return pc.indices_nonzero(pc.is_in(values, value_set=selected_uuids)).cast(pa.int64())

    return exact_offsets


class DigestingProviderFile(BoundedRemoteFile):
    """Verify bytes from a sequential original record stream."""

    def __init__(self, stream, size: int, limit: int):
        super().__init__(stream, size, limit)
        self.digest = hashlib.sha256()

    def read(self, size: int = -1) -> bytes:
        require(self.tell() == self.bytes_read, "Provider read left the original byte order")
        data = super().read(size)
        self.digest.update(data)
        return data


def json_record_matches(spec: dict, replay, columns: list[str]) -> tuple[pa.Table, int, int]:
    """Read a pinned JSONL stream in physical record order."""
    fs, key = filesystem_for(spec["uri"])
    matches = []
    raw_rows = 0
    readahead = spec.get("range_readahead_bytes")
    plain_jsonl = spec.get("read_mode") == "verified-jsonl"
    if readahead is not None:
        require(
            readahead == COMPRESSED_CONDITIONAL_READAHEAD_BYTES
            and (spec["rows"] is None or plain_jsonl)
            and isinstance(spec["pin"].get("ETag"), str),
            "Conditional readahead requires a pinned original ETag and digest",
        )
    with fs.open(
        key, "rb", block_size=readahead or 64 * 1024, cache_type="readahead" if readahead else "none"
    ) as stream:
        if readahead:
            require(
                isinstance(stream, S3File) and stream.req_kw.get("IfMatch") == spec["pin"]["ETag"],
                "Compressed original GETs are not conditional on the pinned ETag",
            )
        with DigestingProviderFile(stream, spec["pin"]["size"], spec["max_bytes"]) as reader:
            decoded = reader
            if not plain_jsonl:
                decoded = (
                    gzip.GzipFile(fileobj=reader)
                    if spec["uri"].endswith(".gz")
                    else zstandard.ZstdDecompressor().stream_reader(reader)
                )
            with TextIOWrapper(decoded, encoding="utf-8") as records:
                rows = (json.loads(line) for line in records if line.strip())
                for row_offset, row in enumerate(rows):
                    raw_rows += 1
                    documents = list(replay([{field: row[field] for field in columns if field in row}]))
                    require(len(documents) <= 1, "Canonical replay requires single-document input records")
                    if documents:
                        matches.append((bytes.fromhex(documents[0]["id"]), spec["index"], row_offset))
            bytes_read = reader.bytes_read
            require(bytes_read == spec["pin"]["size"], "Original record stream was not fully consumed")
            if spec["rows"] is None or plain_jsonl:
                require(reader.digest.hexdigest() == spec["original_pin"]["sha256"], "Original bytes differ")
        if readahead:
            assert isinstance(stream, S3File)
            require(stream.cache.total_requested_bytes == bytes_read, "Conditional reads repeated original bytes")
    require(
        (spec["rows"] is None or raw_rows == spec["rows"]) and provider_snapshot(fs, key) == spec["pin"],
        "Original provider changed during read",
    )
    table = (
        pa.Table.from_arrays(list(zip(*matches, strict=True)), schema=PROVIDER_SCHEMA)
        if matches
        else pa.Table.from_batches([], schema=PROVIDER_SCHEMA)
    )
    return table, bytes_read, raw_rows


def provider_matches(
    plan: dict, spec: dict, candidate_offsets: Callable[[pa.ChunkedArray], pa.Array] | None
) -> tuple[pa.Table, int, int]:
    """Read every required source row in order, storing only hashed coordinates."""
    fs, key = filesystem_for(spec["uri"])
    hub = plan.get("hub_provider")
    materialized = spec.get("read_mode") == "verified-local-parquet"
    # Exact Hub downloads have an immutable revision and a full byte digest, but no S3 ETag.
    snapshot_required = hub is None and not (materialized and spec["uri"].startswith("hf://"))
    if snapshot_required:
        require(provider_snapshot(fs, key) == spec["pin"], "Original object pin changed before reading")
    raw_rows = 0
    parts = []
    native = plan["kind"] == "native-uuid"
    if native:
        columns = [plan["provider_field"]]
    else:
        recipe = _recipe(plan["recipe"])
        replay = provider_normalizer(recipe)
        columns = PROVIDER_COLUMNS.get(recipe.transform, [recipe.text_field])
        if not spec["uri"].endswith(".parquet"):
            return json_record_matches(spec, replay, columns)
    ranges = nullcontext(None)
    if hub is not None:
        signed = hub.get("transport") == SIGNED_CDN_TRANSPORT
        ranges = bound_provider_ranges(
            hub,
            spec,
            signed_location=verified_cdn_location(hub, spec) if signed else None,
            request_interval=SIGNED_CDN_RANGE_INTERVAL if signed else 0.0,
        )
    with ranges as transport, ExitStack() as stack:
        if materialized:
            directory = Path(stack.enter_context(TemporaryDirectory(prefix="hero-original-parquet-")))
            local = directory / "original.parquet"
            download(spec["uri"], local, spec["pin"]["size"], spec["original_pin"]["sha256"], MAX_VERIFIED_PARQUET_BYTES)
            stream = stack.enter_context(local.open("rb"))
        else:
            stream = stack.enter_context(fs.open(key, "rb", block_size=64 * 1024, cache_type="none"))
        with BoundedRemoteFile(stream, spec["pin"]["size"], FOOTER_CAP) as reader:
            footer = parquet_footer(reader)
            require(footer.num_rows == spec["rows"], "Original provider footer row count changed")
            with pq.ParquetFile(reader, metadata=footer, pre_buffer=False) as parquet:
                require(set(columns) <= set(parquet.schema_arrow.names), "Original projection schema differs")
                # Nested content projections use the whole-object allowance.
                if native:
                    require(_column_bytes(parquet, set(columns)) <= spec["max_bytes"], "UUID column exceeds budget")
                reader.limit = spec["max_bytes"]
                for batch in parquet.iter_batches(columns=columns, batch_size=8192 if native else 32, use_threads=False):
                    if native:
                        array = pa.array(
                            [provider_identity_key(value) for value in batch.column(0).to_pylist()], type=pa.binary(16)
                        )
                        parts.append(array)
                    else:
                        matches = []
                        for offset, row in enumerate(batch.to_pylist(), start=raw_rows):
                            documents = list(replay([row]))
                            require(len(documents) <= 1, "Canonical replay requires single-document input records")
                            if documents:
                                matches.append((bytes.fromhex(documents[0]["id"]), spec["index"], offset))
                        if matches:
                            parts.append(pa.Table.from_arrays(list(zip(*matches, strict=True)), schema=PROVIDER_SCHEMA))
                    raw_rows += batch.num_rows
                bytes_read = reader.bytes_read
    require(
        raw_rows == spec["rows"] and (not snapshot_required or provider_snapshot(fs, key) == spec["pin"]),
        "Original provider changed during read",
    )
    if native:
        assert candidate_offsets is not None
        values = pa.chunked_array(parts, type=pa.binary(16))
        offsets = candidate_offsets(values)
        matched = pa.Table.from_arrays(
            [pc.take(values, offsets), pa.array([spec["index"]] * len(offsets), type=pa.int32()), offsets],
            schema=PROVIDER_SCHEMA,
        )
    else:
        matched = pa.concat_tables(parts) if parts else pa.Table.from_batches([], schema=PROVIDER_SCHEMA)
    if materialized:
        bytes_read = spec["pin"]["size"]
    elif transport is not None:
        bytes_read = transport["provider_range_response_body_bytes"]
    return matched, bytes_read, raw_rows


def scan_provider(plan: dict, digest: str, root: str, rank: int, work: Path) -> list[dict]:
    candidate_offsets = None
    if plan["kind"] == "native-uuid":
        candidate_offsets = native_candidate_offsets(plan, control(root + "/partitioned-keys", digest), work)
    indices = range(rank, len(plan["provider_files"]), plan["scan_tasks"])
    if "hub_provider" in plan:
        # Hub storage can change its transport hash while retaining the same bytes.
        verify_provider_pins({**plan["hub_provider"], "files": plan["provider_files"]}, list(indices), verify_xet=False)
    reports = []
    for i in indices:
        path = f"{root}/provider-file={i:06d}"
        fs, key = filesystem_for(path + "/_complete.json")
        spec = plan["provider_files"][i]
        receipt: dict
        if fs.exists(key):
            receipt = control(path, digest)
            require(receipt["file"] == spec, "Existing projection refers to another original file")
            read_table(receipt["rows"], PROVIDER_SCHEMA, MAX_FILE_WITNESSES)
        else:
            table, read_size, raw_rows = provider_matches(plan, spec, candidate_offsets)
            receipt = {
                "plan_sha256": digest,
                "file": spec,
                "read_bytes": read_size,
                "raw_rows": raw_rows,
                "rows": write_table(table, work, "matches.parquet", path, MAX_FILE_WITNESSES),
            }
            publish_marker(path + "/_complete.json", receipt)
        reports.append(receipt)
        LOG.info("Scanned original file %d: %d witnesses", i, receipt["rows"]["rows"])
    return reports


def partition_provider(plan: dict, digest: str, root: str, work: Path) -> dict:
    files = plan["provider_files"]
    prefixes = [f"{root}/provider-file={i:06d}" for i in range(len(files))]
    with ThreadPoolExecutor(max_workers=16) as pool:
        reports = list(pool.map(lambda prefix: control(prefix, digest), prefixes))
        require(
            all(report["file"] == spec for report, spec in zip(reports, files, strict=True)),
            "Provider receipt inventory does not match the original files",
        )
        tables = list(pool.map(lambda item: read_table(item["rows"], PROVIDER_SCHEMA, MAX_FILE_WITNESSES), reports))
    path = root + "/partitioned-provider"
    file_rows = [report["raw_rows"] for report in reports]
    total_rows = sum(file_rows)
    if "expected_provider_rows" in plan:
        require(total_rows == plan["expected_provider_rows"], "Original file row counts differ from the frozen source")
    parts = {
        str(index): write_table(table, work, f"part-{index:02d}.parquet", path, MAX_PART)
        for index, table in partition_table(pa.concat_tables(tables))
    }
    receipt = {
        "plan_sha256": digest,
        "parts": parts,
        "files": len(files),
        "file_rows": file_rows,
        "rows": total_rows,
        "provider_receipts_sha256": sha256(stable_json(reports)),
        "candidate_provider_rows": sum(item["rows"]["rows"] for item in reports),
        "provider_read_bytes": sum(item["read_bytes"] for item in reports),
    }
    publish_marker(path + "/_complete.json", receipt)
    return receipt


def partition_table_from_receipt(marker: dict, rank: int, schema: pa.Schema) -> pa.Table:
    info = marker["parts"].get(str(rank))
    return read_table(info, schema, MAX_PART) if info else pa.Table.from_batches([], schema=schema)


def join_locations(plan: dict, digest: str, root: str, rank: int, work: Path, verify: bool) -> dict:
    key_state = control(root + "/partitioned-keys", digest)
    provider_state = control(root + "/partitioned-provider", digest)
    keys = partition_table_from_receipt(key_state, rank, BINDING_SCHEMA)
    originals = partition_table_from_receipt(provider_state, rank, PROVIDER_SCHEMA)
    path = f"{root}/part={rank:02d}"
    if verify:
        joined = control(path, digest)
        joined_schema = pa.schema((*BINDING_FIELDS.items(), ("file_index", pa.int32()), ("file_row", pa.int64())))
        table = read_table(joined["locators"], joined_schema, MAX_PART)
        audit = audit_partition(table, keys, originals, rank)
        require(audit == joined["counts"], "Independent location audit differs from original join")
        receipt = {"plan_sha256": digest, "rank": rank, "audited": True, "join": joined}
        publish_marker(path + "/audit.json", receipt)
    else:
        table, counts = join_partition(keys, originals, rank, provider_state["file_rows"])
        receipt = {
            "plan_sha256": digest,
            "rank": rank,
            "counts": counts,
            "locators": write_table(table, work, "row-locations.parquet", path, MAX_PART),
        }
        publish_marker(path + "/_complete.json", receipt)
    return receipt


def seal_source(plan: dict, digest: str, root: str) -> dict:
    """Require audited coverage and exact frozen quality totals before sealing."""
    receipts = []
    counts, quality = Counter(), Counter()
    for rank in range(PARTITIONS):
        path = f"{root}/part={rank:02d}"
        joined = control(path, digest)
        raw = read_bytes(path + "/audit.json", MIB)
        audit = json.loads(raw)
        require(
            audit == {"plan_sha256": digest, "rank": rank, "audited": True, "join": joined} and joined["rank"] == rank,
            "Audit receipt differs from its checked locator partition",
        )
        receipts.append({"join": joined["locators"], "audit": path + "/audit.json", "sha256": sha256(raw)})
        quality.update(joined["counts"]["quality_counts"])
        counts.update(
            {key: value for key, value in joined["counts"].items() if key not in ("quality_counts", "partition")}
        )
    require(
        counts["selected_main_occurrences"] == plan["selected_occurrences"] and quality == plan["quality_counts"],
        "Audits do not cover exact frozen source occurrences and quality buckets",
    )
    provider = control(root + "/partitioned-provider", digest)
    receipt = {
        "schema": SOURCE_SCHEMA,
        "source": plan["source"],
        "cluster": plan["target_cluster"],
        "selected_occurrences": counts["selected_main_occurrences"],
        "quality_counts": dict(quality),
        "plan_sha256": digest,
        "selection_seal": plan["selection_seal"],
        "provider_files": provider["files"],
        "provider_rows": provider["rows"],
        "provider_receipts_sha256": provider["provider_receipts_sha256"],
        "counts": dict(counts),
        "complete_source_locators": True,
        "complete_cluster": False,
        "identity_proof": plan["kind"],
        "partitions": receipts,
        "coordinate_namespace": "zero-based original file and record ordinals",
        "provider_uuid_column_semantics": (
            "canonical content ID; all matching coordinates retained"
            if plan["kind"] == "canonical-content"
            else "original provider UUID"
        ),
    }
    uri = root + "/_complete.json"
    publish_marker(uri, receipt)
    print(json.dumps({"marker": uri, "sha256": sha256(stable_json(receipt)), "report": receipt}))
    return receipt


def main() -> None:
    """Run one planned, independently checkable stage."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("keys", "prepare-keys", "scan", "prepare-provider", "join", "audit", "seal"))
    parser.add_argument("--plan", required=True)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--legacy-config", type=Path, required=True)
    parser.add_argument("--rank", type=int)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    pa.set_cpu_count(2)
    pa.set_io_thread_count(2)
    digest = args.plan_sha256
    plan = load_plan(args.plan, digest, args.legacy_config)
    root = source_root(plan, digest)
    task_counts = {"keys": plan["key_tasks"], "scan": plan["scan_tasks"], "join": PARTITIONS, "audit": PARTITIONS}
    rank = args.rank
    if args.stage in task_counts:
        tasks = task_counts[args.stage]
        if rank is None:
            job = get_job_info()
            require(job is not None and job.num_tasks == tasks, "Iris rank does not match pinned stage")
            rank = job.task_index
        require(0 <= rank < tasks, "Stage rank outside frozen assignment")
    with TemporaryDirectory(prefix="hero-original-rows-") as directory:
        work = Path(directory)
        if args.stage == "keys":
            selection_keys(plan, digest, root, rank, work)
        elif args.stage == "prepare-keys":
            prepare_keys(plan, digest, root, work)
        elif args.stage == "scan":
            scan_provider(plan, digest, root, rank, work)
        elif args.stage == "prepare-provider":
            partition_provider(plan, digest, root, work)
        elif args.stage == "seal":
            seal_source(plan, digest, root)
        else:
            join_locations(plan, digest, root, rank, work, args.stage == "audit")


if __name__ == "__main__":
    main()
