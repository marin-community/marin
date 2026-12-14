# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Project FineTranslations canonical IDs and physical offsets from pinned originals."""

import argparse
import io
import json
import logging
import re
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import pyarrow as pa
import pyarrow.parquet as pq
from iris.cluster.client.job_info import get_job_info
from marin.datakit.download.finetranslations import COLUMNS, FINETRANSLATIONS_HF_ID
from rigging.filesystem.buckets import filesystem_for

from experiments.datakit.scripts.hero_row_locations import (
    original_rows,
    partitioned_projection,
    source_provider_projection,
)
from experiments.datakit.scripts.hero_row_locations.nemotron_code import project as parquet_projection
from experiments.datakit.scripts.hero_row_locations.nemotron_code.project import (
    FOOTER_CAP,
    BoundedRemoteFile,
    parquet_footer,
)
from experiments.datakit.scripts.hero_row_locations.nemotron_v21 import provider_locators
from experiments.datakit.scripts.hero_row_locations.nemotron_v21.provider_locators import (
    RANGE_OVERHEAD_BYTES,
    bound_provider_ranges,
    verified_cdn_location,
    verify_provider_pins,
)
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
from experiments.datakit.scripts.metadata_cluster_reconstruction import _recipe
from experiments.datakit.store.provider_reconstruction import ProviderTransform, provider_normalizer

INVENTORY_SCHEMA = "hero-finetranslations-hf-original-inventory-v1"
FOOTER_SCHEMA = "hero-finetranslations-original-footer-v1"
FOOTER_TASK_SCHEMA = "hero-finetranslations-original-footer-task-v1"
FILE_SCHEMA = "hero-finetranslations-canonical-projection-file-v1"
FOOTER_PLAN_SCHEMA = "hero-finetranslations-original-footer-plan-v1"
COMPACT_CARRIER_SCHEMA = "hero-compact-original-provider-carrier-v1"
WAVE_PLAN_SCHEMA = "hero-finetranslations-payload-wave-v1"
WAVE_RECEIPT_SCHEMA = "hero-finetranslations-payload-wave-receipt-v1"
MAX_PLAN = 32 * MIB
MAX_FILE_PROJECTION = 192 * MIB
MAX_FOOTER_BYTES = 32 * MIB
FOOTER_BUDGET_BYTES_PER_FILE = FOOTER_CAP + RANGE_OVERHEAD_BYTES
SCAN_REQUEST_INTERVAL = 0.25
LOG = logging.getLogger(__name__)


def load_inventory(path: str, digest: str) -> dict:
    """Read the pin-verified original inventory and validate its projection scope."""
    inventory = pinned_json(path, digest, MAX_PLAN)
    files = inventory["provider_files"]
    dataset, revision = inventory["dataset"], inventory["provider_revision"]
    recipe = _recipe(inventory["frozen_recipe"])
    require(
        inventory["schema"] == INVENTORY_SCHEMA
        and inventory["source"] == "finetranslations"
        and dataset == FINETRANSLATIONS_HF_ID
        and re.fullmatch(r"[0-9a-f]{40}", revision) is not None
        and recipe.transform is ProviderTransform.FINETRANSLATIONS
        and files
        and len({file["repository_path"] for file in files}) == len(files)
        and [file["index"] for file in files] == list(range(len(files)))
        and sum(file["original_pin"]["size"] for file in files) == inventory["original_total_bytes"],
        "Invalid frozen FineTranslations original inventory",
    )
    for file in files:
        path, pin = file["repository_path"], file["original_pin"]
        require(
            path.startswith("data/")
            and path.endswith(".parquet")
            and file["uri"] == f"hf://datasets/{dataset}@{revision}/{path}"
            and re.fullmatch(r"[0-9a-f]{40}", pin["blob_id"]) is not None
            and re.fullmatch(r"[0-9a-f]{64}", pin["lfs_sha256"]) is not None
            and type(pin["size"]) is int
            and pin["size"] > 0,
            f"Missing pinned FineTranslations original identity: {path}",
        )
    return inventory


def provider_scope(inventory: dict) -> dict:
    """Adapt frozen Git/LFS pins to the shared strict range reader."""
    return {
        "dataset": inventory["dataset"],
        "provider_revision": inventory["provider_revision"],
        "files": [
            {
                "index": file["index"],
                "uri": file["uri"],
                "repository_path": file["repository_path"],
                "provider_size": file["original_pin"]["size"],
                "provider_git_blob": file["original_pin"]["blob_id"],
                "provider_sha256": file["original_pin"]["lfs_sha256"],
            }
            for file in inventory["provider_files"]
        ],
    }


@contextmanager
def open_original(
    scope: dict,
    file: dict,
    *,
    read_cap: int,
    signed_location: str | None = None,
    retry_body_bytes: int = RANGE_OVERHEAD_BYTES,
    cache_block_size: int | None = None,
):
    """Open one immutable original with the shared retry and transfer-budget checks."""
    fs, key = filesystem_for(file["uri"])
    size = file["provider_size"]
    with bound_provider_ranges(
        scope,
        {**file, "provisioned_uuid_column_bytes": read_cap},
        signed_location=signed_location,
        request_interval=SCAN_REQUEST_INTERVAL if signed_location is not None else 0.0,
        retry_body_bytes=retry_body_bytes,
    ) as transport:
        with fs.open(key, "rb", block_size=64 * 1024, cache_type="none") as stream:
            with BoundedRemoteFile(stream, size, read_cap, cache_block_size=cache_block_size) as reader:
                yield reader, transport


def footer_proof(reader) -> tuple[pq.FileMetaData, dict]:
    """Determine exact original row counts and projected compressed column bytes."""
    footer = parquet_footer(reader, footer_cap=MAX_FOOTER_BYTES)
    schema = footer.schema.to_arrow_schema()
    require(
        all(
            pa.types.is_string(schema.field(name).type) or pa.types.is_large_string(schema.field(name).type)
            for name in COLUMNS
        ),
        "Original FineTranslations text or native ID type changed",
    )
    groups = []
    for index in range(footer.num_row_groups):
        group = footer.row_group(index)
        columns = {}
        for position in range(group.num_columns):
            column = group.column(position)
            if column.path_in_schema in COLUMNS:
                start = column.data_page_offset
                if column.dictionary_page_offset is not None:
                    start = min(start, column.dictionary_page_offset)
                size = column.total_compressed_size
                require(0 < start < start + size <= reader.size, "Original column range is outside its file")
                columns[column.path_in_schema] = (start, size)
        require(set(columns) == set(COLUMNS), "FineTranslations row group is missing a projected column")
        groups.append({"rows": group.num_rows, "columns": columns})
    require(sum(group["rows"] for group in groups) == footer.num_rows, "Original footer row groups are incomplete")
    return footer, {
        "raw_rows": footer.num_rows,
        "row_groups": footer.num_row_groups,
        "layout_sha256": sha256(stable_json(groups)),
        "projected_bytes": sum(size for group in groups for _, size in group["columns"].values()),
        "footer_bytes": reader.bytes_read,
    }


class AdjacentColumns(io.RawIOBase):
    """Fetch byte-adjacent ID and translation chunks together without reading the gaps."""

    def __init__(self, reader, footer: pq.FileMetaData):
        self.reader = reader
        self.windows: dict[tuple[int, int], tuple[int, int]] = {}
        self.cached_start = 0
        self.cached = b""
        for index in range(footer.num_row_groups):
            group = footer.row_group(index)
            spans = {}
            for position in range(group.num_columns):
                col = group.column(position)
                if col.path_in_schema in {"id", "translated_text"}:
                    start = min(col.data_page_offset, col.dictionary_page_offset or col.data_page_offset)
                    spans[col.path_in_schema] = (start, col.total_compressed_size)
            first, second = sorted(spans.values())
            if first[0] + first[1] == second[0]:
                window = first[0], first[1] + second[1]
                self.windows[first] = window
                self.windows[second] = window

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def seek(self, offset, whence=io.SEEK_SET):
        return self.reader.seek(offset, whence)

    def tell(self):
        return self.reader.tell()

    def read(self, size=-1):
        start = self.tell()
        window = self.windows.get((start, size))
        if window is None:
            return self.reader.read(size)
        first, span = window
        if self.cached_start != first or len(self.cached) != span:
            self.reader.seek(first)
            self.cached = self.reader.read(span)
            self.cached_start = first
        relative = start - first
        self.reader.seek(start + size)
        return self.cached[relative : relative + size]


def project_rows(
    reader, footer: pq.FileMetaData, replay, index: int, anchor_offsets: tuple[int, ...] = ()
) -> tuple[pa.Table, dict[int, dict]]:
    """Hash frozen folded text and retain physical ordinals across empty and duplicate rows."""
    ids: list[bytes] = []
    offsets: list[int] = []
    anchors = {}
    raw_rows = 0
    requested = set(anchor_offsets)
    with pq.ParquetFile(AdjacentColumns(reader, footer), metadata=footer, pre_buffer=False) as parquet:
        for batch in parquet.iter_batches(columns=COLUMNS, batch_size=32, use_threads=False):
            for offset, row in enumerate(batch.to_pylist(), start=raw_rows):
                documents = iter(replay([row]))
                document = next(documents, None)
                if document is None:
                    continue
                require(next(documents, None) is None, "FineTranslations fold produced multiple documents per row")
                ids.append(bytes.fromhex(document["id"]))
                offsets.append(offset)
                if offset in requested:
                    anchors[offset] = {
                        "id": document["id"],
                        "file_row_offset": offset,
                        "document_ordinal": 0,
                        "text_sha256": sha256(document["text"].encode()),
                    }
            raw_rows += batch.num_rows
    require(raw_rows == footer.num_rows, "FineTranslations projection did not consume every original physical row")
    schema = original_rows.PROVIDER_SCHEMA
    return pa.Table.from_arrays([ids, [index] * len(ids), offsets], schema=schema), anchors


def project_file(
    scope: dict, file: dict, expected_footer: dict, replay, anchor_offsets: tuple[int, ...] = ()
) -> tuple[pa.Table, dict]:
    """Replay one file within the exact pinned projected-byte budget."""
    started = monotonic()
    read_cap = expected_footer["projected_bytes"] + expected_footer["footer_bytes"]
    location = verified_cdn_location(scope, file)
    with open_original(scope, file, read_cap=read_cap, signed_location=location) as (reader, transport):
        footer, layout = footer_proof(reader)
        require(layout == expected_footer, "Original FineTranslations footer differs from the preflight")
        table, anchors = project_rows(reader, footer, replay, file["index"], anchor_offsets)
        require(reader.bytes_read == read_cap, "Original FineTranslations column projection bytes differ from footer")
    return table, {
        **layout,
        "projected_rows": len(table),
        "read_bytes": transport["provider_range_response_body_bytes"],
        "range_requests": transport["provider_range_requests"],
        "range_throttles": transport["provider_range_throttles"],
        "range_transient_errors": transport["provider_range_transient_errors"],
        "anchors": anchors,
        "seconds": monotonic() - started,
    }


def check_footer(file: dict, footer: dict) -> None:
    """Keep plan budgets within the physical file and bound footer retries."""
    require(
        0 <= footer["row_groups"] <= footer["raw_rows"]
        and 0 < footer["footer_bytes"] <= MAX_FOOTER_BYTES
        and 0 <= footer["projected_bytes"] <= file["provider_size"] - footer["footer_bytes"]
        and len(footer["layout_sha256"]) == 64,
        "Invalid original FineTranslations footer receipt",
    )


def footer_task(inventory: dict, digest: str, root: str, rank: int, tasks: int, reserve_bytes: int) -> None:
    """Read only original footers, checkpointed separately for every physical file."""
    scope = provider_scope(inventory)
    indices = list(range(rank, len(scope["files"]), tasks))
    verify_provider_pins(scope, indices, verify_xet=False)
    proofs, pending = {}, []
    remaining = len(indices) * FOOTER_BUDGET_BYTES_PER_FILE - reserve_bytes
    require(remaining > 0, "Initial unsealed-read reserve exceeds the footer task byte budget")
    for index in indices:
        file = scope["files"][index]
        path = f"{root}/file={index:06d}.json"
        fs, key = filesystem_for(path)
        if fs.exists(key):
            _, proofs[str(index)], read = read_footer(file, digest, path)
            remaining -= read
        else:
            pending.append((file, path))
    LOG.info("Footer rank %d retained %d verified file markers; %d byte allowance left", rank, len(proofs), remaining)
    for file, path in pending:
        require(remaining > 12, f"Footer rank {rank} has exhausted its byte allowance")
        location = verified_cdn_location(scope, file)
        with open_original(
            scope, file, read_cap=min(MAX_FOOTER_BYTES, remaining), signed_location=location, retry_body_bytes=0
        ) as (reader, transport):
            _, layout = footer_proof(reader)
        check_footer(file, layout)
        remaining -= transport["provider_range_response_body_bytes"]
        index = file["index"]
        receipt = {"schema": FOOTER_SCHEMA, "inventory_sha256": digest, "file": file, "footer": layout, **transport}
        publish_marker(path, receipt)
        proofs[str(index)] = sha256(stable_json(receipt))
        LOG.info(
            "Footer file %d, %d physical rows, %d projected bytes", index, layout["raw_rows"], layout["projected_bytes"]
        )
    verify_provider_pins(scope, indices, verify_xet=False)
    publish_marker(
        f"{root}/tasks={tasks:05d}/rank={rank:05d}.json",
        {
            "schema": FOOTER_TASK_SCHEMA,
            "inventory_sha256": digest,
            "rank": rank,
            "tasks": tasks,
            "footers": proofs,
        },
    )


def read_footer(file: dict, digest: str, path: str) -> tuple[dict, str, int]:
    """Validate a checkpoint against the full original file and actual traffic."""
    raw = read_bytes(path, MIB)
    receipt = json.loads(raw)
    require(
        stable_json(receipt) == raw
        and receipt["schema"] == FOOTER_SCHEMA
        and receipt["inventory_sha256"] == digest
        and receipt["file"] == file
        and receipt["footer"]["footer_bytes"] <= receipt["provider_range_response_body_bytes"] <= MAX_FOOTER_BYTES
        and receipt["provider_range_requests"] >= 3,
        "FineTranslations footer checkpoint does not bind the original file",
    )
    check_footer(file, receipt["footer"])
    return receipt["footer"], sha256(raw), receipt["provider_range_response_body_bytes"]


def seal_footers(inventory: dict, digest: str, root: str, tasks: int) -> dict:
    """Record the full provider row count and maximum scan bytes before opening text."""
    files = provider_scope(inventory)["files"]
    proofs = {}
    for rank in range(tasks):
        path = f"{root}/tasks={tasks:05d}/rank={rank:05d}.json"
        receipt = json.loads(read_bytes(path, MIB))
        require(
            receipt["schema"] == FOOTER_TASK_SCHEMA
            and receipt["inventory_sha256"] == digest
            and receipt["rank"] == rank
            and receipt["tasks"] == tasks
            and set(receipt["footers"]) == {str(index) for index in range(rank, len(files), tasks)},
            "FineTranslations footer task does not cover its exact assignment",
        )
        proofs.update(receipt["footers"])

    def load(file):
        footer, observed, read = read_footer(file, digest, f"{root}/file={file['index']:06d}.json")
        require(observed == proofs[str(file["index"])], "Task footer receipt digest differs")
        return footer, read

    with ThreadPoolExecutor(max_workers=12) as pool:
        evidence = list(pool.map(load, files))
    footers, read_bytes_by_file = zip(*evidence, strict=True)
    report = {
        "schema": FOOTER_PLAN_SCHEMA,
        "inventory_sha256": digest,
        "files": footers,
        "raw_rows": sum(footer["raw_rows"] for footer in footers),
        "projected_bytes": sum(footer["projected_bytes"] for footer in footers),
        "maximum_transport_bytes": sum(
            footer["projected_bytes"] + footer["footer_bytes"] + RANGE_OVERHEAD_BYTES for footer in footers
        ),
        "row_groups": sum(footer["row_groups"] for footer in footers),
        "observed_preflight_provider_body_bytes": sum(read_bytes_by_file),
    }
    publish_marker(root + "/_complete.json", report)
    return report


def compact_carrier(inventory: dict, digest: str, footer_plan: dict) -> dict:
    """Expose the pinned original layout and canonical replay rules to the compact join."""
    scope = provider_scope(inventory)
    files = scope.pop("files")
    require(
        footer_plan["schema"] == FOOTER_PLAN_SCHEMA
        and footer_plan["inventory_sha256"] == digest
        and len(footer_plan["files"]) == len(files),
        "FineTranslations scan needs the complete pinned footer plan",
    )
    planned = []
    for file, footer in zip(files, footer_plan["files"], strict=True):
        check_footer(file, footer)
        planned.append(
            {
                **file,
                "rows": footer["raw_rows"],
                "max_bytes": footer["projected_bytes"] + footer["footer_bytes"],
            }
        )
    require(
        sum(file["rows"] for file in planned) == footer_plan["raw_rows"]
        and sum(file["max_bytes"] + RANGE_OVERHEAD_BYTES for file in planned) == footer_plan["maximum_transport_bytes"],
        "FineTranslations aggregate footer counts or read budget changed",
    )
    return {
        "schema": COMPACT_CARRIER_SCHEMA,
        "source": inventory["source"],
        "kind": "canonical-content",
        "provider_files": planned,
        "hub_provider": scope,
        "recipe": inventory["frozen_recipe"],
        "normalized_main_output_dir": inventory["frozen_normalized_artifact"].rstrip("/") + "/outputs/main",
        "expected_provider_rows": footer_plan["raw_rows"],
    }


def load_compact_carrier(inventory_path: str, inventory_digest: str, footer_path: str, footer_digest: str) -> dict:
    """Load the two sealed inputs to the FineTranslations compact original-provider join."""
    inventory = load_inventory(inventory_path, inventory_digest)
    footer_plan = pinned_json(footer_path, footer_digest, MAX_PLAN)
    return compact_carrier(inventory, inventory_digest, footer_plan)


def publish_compact_carrier(inventory: dict, digest: str, footer_plan: dict, root: str) -> dict:
    """Publish the complete compact carrier as a bounded, digest-addressed artifact."""
    carrier = compact_carrier(inventory, digest, footer_plan)
    with TemporaryDirectory(prefix="hero-finetranslations-carrier-") as temp:
        path = Path(temp) / "carrier.json"
        path.write_bytes(stable_json(carrier))
        return upload_content(path, root + "/compact-carrier", path.name, MAX_PLAN)


def projection_binding(inventory: dict, digest: str, footer_plan: dict, footer_digest: str, scan_tasks: int) -> dict:
    """Bind the recipe, original files, footer budgets, and assignment to task receipts."""
    carrier = compact_carrier(inventory, digest, footer_plan)
    require(0 < scan_tasks <= len(carrier["provider_files"]), "Invalid FineTranslations scan task count")
    return {
        "source": inventory["source"],
        "kind": "canonical-content",
        "scan_tasks": scan_tasks,
        "partitions": source_provider_projection.PARTITIONS,
        "provider_inventory_sha256": source_provider_projection.provider_identity(carrier),
        "original_inventory_sha256": digest,
        "footer_plan_sha256": footer_digest,
        "worker_sha256": sha256(Path(__file__).read_bytes()),
        "partition_writer_sha256": sha256(Path(partitioned_projection.__file__).read_bytes()),
        "provider_transport_sha256": sha256(Path(provider_locators.__file__).read_bytes()),
        "parquet_footer_reader_sha256": sha256(Path(parquet_projection.__file__).read_bytes()),
        "minimum_seconds_between_cdn_ranges_per_task": SCAN_REQUEST_INTERVAL,
    }


def projection_report(
    index: int, root: str, binding: dict, file: dict, footer: dict, *, work: Path, replay
) -> tuple[pa.Table, dict]:
    """Project an original once, or validate and reuse its sealed coordinate payload."""
    prefix = f"{root}/file={index:06d}"
    marker = prefix + "/_complete.json"
    fs, key = filesystem_for(marker)
    receipt: dict
    if fs.exists(key):
        raw = read_bytes(marker, MIB)
        receipt = json.loads(raw)
        require(stable_json(receipt) == raw, "Noncanonical original projection receipt")
        payload = receipt["payload"]
        require(
            payload["path"] == f"{prefix}/sha256={payload['sha256']}/rows.parquet",
            "FineTranslations projection checkpoint refers to another payload",
        )
        table = original_rows.read_table(payload, original_rows.PROVIDER_SCHEMA, MAX_FILE_PROJECTION)
    else:
        table, observed = replay(file, footer)
        receipt = {
            "schema": FILE_SCHEMA,
            "binding_sha256": sha256(stable_json(binding)),
            "file": file,
            "footer": footer,
            "read_bytes": observed["read_bytes"],
            "range_requests": observed["range_requests"],
            "range_throttles": observed["range_throttles"],
            "range_transient_errors": observed["range_transient_errors"],
            "payload": original_rows.write_table(table, work, "rows.parquet", prefix, MAX_FILE_PROJECTION),
        }
    offsets = table["file_row"].combine_chunks().to_numpy()
    require(
        receipt["schema"] == FILE_SCHEMA
        and receipt["binding_sha256"] == sha256(stable_json(binding))
        and receipt["file"] == file
        and receipt["footer"] == footer
        and receipt["payload"]["rows"] == len(table) <= footer["raw_rows"]
        and all(not table[name].null_count for name in original_rows.PROVIDER_SCHEMA.names)
        and (table["file_index"].combine_chunks().to_numpy() == index).all()
        and (
            len(offsets) == 0
            or (0 <= offsets[0] <= offsets[-1] < footer["raw_rows"] and (offsets[1:] > offsets[:-1]).all())
        )
        and footer["projected_bytes"] + footer["footer_bytes"]
        <= receipt["read_bytes"]
        <= footer["projected_bytes"] + footer["footer_bytes"] + RANGE_OVERHEAD_BYTES,
        "FineTranslations checkpoint is missing original coordinate or byte evidence",
    )
    publish_marker(marker, receipt)
    return table, {
        "index": index,
        "raw_rows": footer["raw_rows"],
        "projected_rows": len(table),
        "read_bytes": receipt["read_bytes"],
        "range_requests": receipt["range_requests"],
        "range_throttles": receipt["range_throttles"],
        "range_transient_errors": receipt["range_transient_errors"],
        "marker_sha256": sha256(stable_json(receipt)),
    }


def verify_task(binding: dict, root: str, rank: int, files: list[dict], footers: list[dict]) -> tuple[dict, dict]:
    """Validate every digest-pinned task, physical file report, and partition identity."""
    prefix = f"{root}/task={rank:05d}"
    marker = prefix + "/_complete.json"
    raw = read_bytes(marker, 2 * MIB)
    receipt = json.loads(raw)
    indices = range(rank, len(files), binding["scan_tasks"])
    parts = receipt["parts"]
    require(
        stable_json(receipt) == raw
        and receipt["schema"] == source_provider_projection.TASK_SCHEMA
        and receipt["binding"] == binding
        and receipt["rank"] == rank
        and [item["index"] for item in receipt["files"]] == list(indices)
        and sum(part["rows"] for part in parts.values()) == sum(item["projected_rows"] for item in receipt["files"]),
        "FineTranslations task receipt does not cover its pinned assignment",
    )
    binding_digest = sha256(stable_json(binding))
    for observed in receipt["files"]:
        index = observed["index"]
        footer = footers[index]
        file_prefix = f"{root}/file={index:06d}"
        file = pinned_json(file_prefix + "/_complete.json", observed["marker_sha256"], MIB)
        payload = file["payload"]
        require(
            file["schema"] == FILE_SCHEMA
            and file["binding_sha256"] == binding_digest
            and file["file"] == files[index]
            and file["footer"] == footer
            and payload["path"] == f"{file_prefix}/sha256={payload['sha256']}/rows.parquet"
            and 0 < payload["size"] <= MAX_FILE_PROJECTION
            and payload["rows"] == observed["projected_rows"] <= footer["raw_rows"] == observed["raw_rows"]
            and footer["projected_bytes"] + footer["footer_bytes"]
            <= file["read_bytes"]
            == observed["read_bytes"]
            <= footer["projected_bytes"] + footer["footer_bytes"] + RANGE_OVERHEAD_BYTES,
            "FineTranslations task file proof changed or does not bind its original",
        )
    for key, part in parts.items():
        index = int(key)
        require(
            str(index) == key
            and 0 <= index < binding["partitions"]
            and part["path"] == f"{prefix}/partition={index:03d}/sha256={part['sha256']}/part-{index:03d}.parquet"
            and 0 < part["size"] <= source_provider_projection.MAX_PART_BYTES
            and part["rows"] > 0,
            "FineTranslations task partition identity changed",
        )
    return receipt, {"path": marker, "sha256": sha256(raw), "size": len(raw)}


def scan_task(inventory: dict, footer_plan: dict, binding: dict, root: str, rank: int, work: Path) -> None:
    """Read each assigned original once and upload complete coordinate partitions."""
    scope = provider_scope(inventory)
    files = scope["files"]
    footers = footer_plan["files"]
    prefix = f"{root}/task={rank:05d}"
    marker = prefix + "/_complete.json"
    fs, key = filesystem_for(marker)
    if fs.exists(key):
        receipt, _ = verify_task(binding, root, rank, files, footers)
        for part in receipt["parts"].values():
            original_rows.read_table(part, original_rows.PROVIDER_SCHEMA, source_provider_projection.MAX_PART_BYTES)
        return

    indices = list(range(rank, len(files), binding["scan_tasks"]))
    verify_provider_pins(scope, indices, verify_xet=False)
    replay = provider_normalizer(_recipe(inventory["frozen_recipe"]))
    reports = []

    def project(file, footer):
        return project_file(scope, file, footer, replay)

    def projections():
        for index in indices:
            table, report = projection_report(
                index, root, binding, files[index], footers[index], work=work, replay=project
            )
            reports.append(report)
            LOG.info("Projected file %d: %d/%d canonical rows", index, len(table), report["raw_rows"])
            yield table

    parts = partitioned_projection.write_partitioned_tables(
        projections(),
        work,
        prefix,
        schema=original_rows.PROVIDER_SCHEMA,
        key_column="provider_uuid",
        partitions=binding["partitions"],
        max_part_bytes=source_provider_projection.MAX_PART_BYTES,
    )
    verify_provider_pins(scope, indices, verify_xet=False)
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


def seal_projection(inventory: dict, footer_plan: dict, binding: dict, root: str) -> dict:
    """Seal only after every original file and partition has a verified task receipt."""
    files = provider_scope(inventory)["files"]
    footers = footer_plan["files"]

    def verify(rank):
        return verify_task(binding, root, rank, files, footers)

    with ThreadPoolExecutor(max_workers=12) as pool:
        tasks = list(pool.map(verify, range(binding["scan_tasks"])))
    observed = [item for receipt, _ in tasks for item in receipt["files"]]
    projected = sum(item["projected_rows"] for item in observed)
    require(
        len(observed) == len(files)
        and sum(item["raw_rows"] for item in observed) == footer_plan["raw_rows"]
        and projected >= inventory["frozen_preselection_occurrences"],
        "FineTranslations projection omitted original files or fell below the frozen normalized population",
    )
    receipt = {
        "schema": source_provider_projection.SEAL_SCHEMA,
        "binding": binding,
        "files": len(files),
        "provider_rows": footer_plan["raw_rows"],
        "projected_rows": projected,
        "provider_bytes_read": sum(item["read_bytes"] for item in observed),
        "file_rows": [footer["raw_rows"] for footer in footers],
        "partitions": binding["partitions"],
        "tasks": [pin for _, pin in tasks],
    }
    publish_marker(root + "/_complete.json", receipt)
    return receipt


def load_wave(path: str, digest: str, binding: dict, footer_plan: dict, limit: int) -> dict:
    """Bind a small exact original-file assignment to the shared production checkpoint root."""
    wave = pinned_json(path, digest, MIB)
    ranks = wave["ranks"]
    require(
        wave["schema"] == WAVE_PLAN_SCHEMA
        and wave["original_inventory_sha256"] == binding["original_inventory_sha256"]
        and wave["footer_plan_sha256"] == binding["footer_plan_sha256"]
        and wave["scan_tasks"] == binding["scan_tasks"]
        and ranks
        and len({item["rank"] for item in ranks}) == len(ranks),
        "Bounded wave does not bind the full original projection plan",
    )
    footers = footer_plan["files"]
    total = 0
    for assignment in ranks:
        rank, indices = assignment["rank"], assignment["file_indices"]
        require(
            0 <= rank < binding["scan_tasks"]
            and indices
            and indices == sorted(set(indices))
            and all(0 <= index < len(footers) and index % binding["scan_tasks"] == rank for index in indices),
            "Bounded wave original file differs from its production rank assignment",
        )
        total += sum(footers[i]["projected_bytes"] + footers[i]["footer_bytes"] + RANGE_OVERHEAD_BYTES for i in indices)
    require(0 < total == wave["maximum_provider_body_bytes"] <= limit, "Wave exceeds its authorized total body budget")
    return wave


def project_wave_task(
    inventory: dict, footer_plan: dict, binding: dict, root: str, wave: dict, digest: str, task: int, work: Path
) -> None:
    """Project only the selected wave files into their final production file checkpoints."""
    assignment = wave["ranks"][task]
    rank, indices = assignment["rank"], assignment["file_indices"]
    path = f"{root}/wave={digest}/rank={rank:05d}.json"
    fs, key = filesystem_for(path)
    require(not fs.exists(key), "Bounded wave rank already has a durable receipt")
    scope = provider_scope(inventory)
    files = scope["files"]
    replay = provider_normalizer(_recipe(inventory["frozen_recipe"]))
    reports = []
    verify_provider_pins(scope, indices, verify_xet=False)
    started = monotonic()

    def project(file, footer):
        return project_file(scope, file, footer, replay)

    for i in indices:
        marker_fs, marker_key = filesystem_for(f"{root}/file={i:06d}/_complete.json")
        reused = marker_fs.exists(marker_key)
        file_started = monotonic()
        table, evidence = projection_report(
            i, root, binding, files[i], footer_plan["files"][i], work=work, replay=project
        )
        report = {**evidence, "reused": reused, "seconds": monotonic() - file_started}
        reports.append(report)
        LOG.info(
            "Wave file %d: %d rows, %d bytes, %d ranges, %d throttles, %.2fs",
            i,
            len(table),
            report["read_bytes"],
            report["range_requests"],
            report["range_throttles"],
            report["seconds"],
        )
    seconds = monotonic() - started
    verify_provider_pins(scope, indices, verify_xet=False)
    publish_marker(
        path,
        {
            "schema": WAVE_RECEIPT_SCHEMA,
            "wave_plan_sha256": digest,
            "binding": binding,
            "production_rank": rank,
            "seconds": seconds,
            "files": reports,
        },
    )


def seal_wave(inventory: dict, footer_plan: dict, binding: dict, root: str, wave: dict, digest: str, work: Path) -> dict:
    """Read back exact wave checkpoints and physical coordinate payloads before scaling."""
    scope = provider_scope(inventory)
    wave_root = f"{root}/wave={digest}"
    refs, files, elapsed = [], [], []

    def missing(file, _footer):
        raise ValueError(f"Missing bounded wave original projection marker for file {file['index']}")

    for assignment in wave["ranks"]:
        rank, indices = assignment["rank"], assignment["file_indices"]
        path = f"{wave_root}/rank={rank:05d}.json"
        raw = read_bytes(path, MIB)
        receipt = json.loads(raw)
        require(
            raw == stable_json(receipt)
            and receipt["schema"] == WAVE_RECEIPT_SCHEMA
            and receipt["wave_plan_sha256"] == digest
            and receipt["binding"] == binding
            and receipt["production_rank"] == rank
            and [item["index"] for item in receipt["files"]] == indices
            and receipt["seconds"] >= 0,
            "Bounded wave receipt changed or omitted original file assignments",
        )
        for report in receipt["files"]:
            index = report["index"]
            _, evidence = projection_report(
                index, root, binding, scope["files"][index], footer_plan["files"][index], work=work, replay=missing
            )
            require(
                all(report[key] == value for key, value in evidence.items()), "Bounded wave physical row proof changed"
            )
            files.append(report)
        refs.append({"path": path, "sha256": sha256(raw), "size": len(raw)})
        elapsed.append(receipt["seconds"])
    active_files = [item for item in files if not item["reused"]]
    report = {
        "schema": WAVE_RECEIPT_SCHEMA,
        "wave_plan_sha256": digest,
        "production_projection_root": root,
        "binding": binding,
        "independent_file_payload_readback": True,
        "files": len(files),
        "physical_rows": sum(item["raw_rows"] for item in files),
        "projected_rows": sum(item["projected_rows"] for item in files),
        "verified_original_body_bytes": sum(item["read_bytes"] for item in files),
        "provider_body_bytes_during_wave": sum(item["read_bytes"] for item in active_files),
        "provider_range_requests": sum(item["range_requests"] for item in active_files),
        "provider_range_throttles": sum(item["range_throttles"] for item in active_files),
        "provider_range_transient_errors": sum(item["range_transient_errors"] for item in active_files),
        "longest_task_seconds": max(elapsed),
        "task_receipts": refs,
    }
    publish_marker(wave_root + "/_complete.json", report)
    return report


def rank_for_job(rank: int | None, tasks: int) -> int:
    """Resolve a local task or verify the exact Iris assignment."""
    if rank is None:
        job = get_job_info()
        require(job is not None and job.num_tasks == tasks, "Iris task count differs from FineTranslations assignment")
        assert job is not None
        rank = job.task_index
    require(0 <= rank < tasks, "FineTranslations task rank is outside its assignment")
    return rank


def main() -> None:
    """Preflight or scan originals under a private, checkpointed run root."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("footer", "seal-footers", "seal-carrier", "wave", "seal-wave", "scan", "seal"))
    parser.add_argument("--inventory", required=True)
    parser.add_argument("--inventory-sha256", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--tasks", type=int)
    parser.add_argument("--rank", type=int)
    parser.add_argument("--footer-plan", help="URI of the sealed original-footer plan")
    parser.add_argument("--footer-plan-sha256")
    parser.add_argument("--wave-plan")
    parser.add_argument("--wave-plan-sha256")
    parser.add_argument("--reserve-initial-body-bytes-per-task", type=int, default=0)
    parser.add_argument(
        "--maximum-provider-body-bytes", type=int, help="Authorized ceiling for the complete payload scan"
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    inventory = load_inventory(args.inventory, args.inventory_sha256)
    require(args.output_root.startswith(original_rows.PRIVATE), "FineTranslations output must be private and regional")
    root = args.output_root.rstrip("/")
    if args.stage == "seal-carrier":
        require(args.footer_plan and args.footer_plan_sha256, "Compact carrier needs the sealed original footer plan")
        footer_plan = pinned_json(args.footer_plan, args.footer_plan_sha256, MAX_PLAN)
        root += f"/footers/inventory={args.inventory_sha256}"
        carrier = publish_compact_carrier(inventory, args.inventory_sha256, footer_plan, root)
        print(json.dumps({"carrier": carrier}, sort_keys=True))
        return
    if args.stage in {"footer", "seal-footers"}:
        root += f"/footers/inventory={args.inventory_sha256}"
        require(
            args.tasks is not None and 0 < args.tasks <= len(inventory["provider_files"]), "Invalid footer task count"
        )
        if args.stage == "footer":
            require(args.reserve_initial_body_bytes_per_task >= 0, "Invalid initial unsealed-read reserve")
            footer_task(
                inventory,
                args.inventory_sha256,
                root,
                rank_for_job(args.rank, args.tasks),
                args.tasks,
                args.reserve_initial_body_bytes_per_task,
            )
            return
        receipt = seal_footers(inventory, args.inventory_sha256, root, args.tasks)
        print(
            json.dumps(
                {"carrier": publish_compact_carrier(inventory, args.inventory_sha256, receipt, root)}, sort_keys=True
            )
        )
    else:
        require(
            args.footer_plan and args.footer_plan_sha256 and args.tasks is not None,
            "Projection needs pinned footers and a task count",
        )
        footer_plan = pinned_json(args.footer_plan, args.footer_plan_sha256, MAX_PLAN)
        binding = projection_binding(inventory, args.inventory_sha256, footer_plan, args.footer_plan_sha256, args.tasks)
        root += f"/projection/binding={sha256(stable_json(binding))}"
        if args.stage in {"wave", "seal-wave"}:
            require(
                args.wave_plan and args.wave_plan_sha256 and args.maximum_provider_body_bytes is not None,
                "Bounded wave needs its exact file plan and authorized total byte cap",
            )
            wave = load_wave(
                args.wave_plan, args.wave_plan_sha256, binding, footer_plan, args.maximum_provider_body_bytes
            )
            with TemporaryDirectory(prefix="hero-finetranslations-wave-") as temp:
                if args.stage == "wave":
                    project_wave_task(
                        inventory,
                        footer_plan,
                        binding,
                        root,
                        wave,
                        args.wave_plan_sha256,
                        rank_for_job(args.rank, len(wave["ranks"])),
                        Path(temp),
                    )
                    return
                receipt = seal_wave(inventory, footer_plan, binding, root, wave, args.wave_plan_sha256, Path(temp))
            root += f"/wave={args.wave_plan_sha256}"
            print(json.dumps({"path": root + "/_complete.json", "sha256": sha256(stable_json(receipt))}, sort_keys=True))
            return
        if args.stage == "scan":
            require(
                args.maximum_provider_body_bytes is not None
                and footer_plan["maximum_transport_bytes"] <= args.maximum_provider_body_bytes,
                "Original projection exceeds the authorized total provider read ceiling",
            )
            with TemporaryDirectory(prefix="hero-finetranslations-") as temp:
                scan_task(inventory, footer_plan, binding, root, rank_for_job(args.rank, args.tasks), Path(temp))
            return
        receipt = seal_projection(inventory, footer_plan, binding, root)
    print(json.dumps({"path": root + "/_complete.json", "sha256": sha256(stable_json(receipt))}, sort_keys=True))


if __name__ == "__main__":
    main()
