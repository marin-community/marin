# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Project physical UUID row locations from pinned Nemotron provider files."""

import argparse
import hashlib
import io
import json
import logging
import re
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import UUID

import pyarrow as pa
import pyarrow.parquet as pq
from fsspec.caching import BlockCache
from iris.cluster.client.job_info import get_job_info
from rigging.filesystem import cluster_config
from rigging.filesystem.buckets import filesystem_for

from experiments.datakit.scripts.hero_row_locations.nemotron_v21.uuid_index import (
    MIB,
    pinned_json,
    read_bytes,
    require,
    sha256,
    stable_json,
    transfer,
    upload_content,
)

LOG = logging.getLogger(__name__)
SOURCE_PREFIX = "nemotron_code_v2/"
QA_SOURCE = SOURCE_PREFIX + "synthetic_question_answering"
ORIGINAL_ROOT = "s3://marin-na/marin/raw/nemotron_pretraining_code_v2-d15a24/Synthetic-Code"
SYNTHETIC_SPLITS = frozenset(
    {
        "synthetic_code_review",
        "synthetic_question_answering",
        "synthetic_rewriting",
        "synthetic_student_teacher",
        "synthetic_transpilation",
    }
)
PROVIDER_FIELD = "nemotron_pretraining_id"
EXPECTED_FILES = 64
PARTITIONS = 64
QA_MARKER_SCHEMA = "hero-cluster13-qa-physical-uuid-projection-v1"
MARKER_SCHEMA = "hero-nemotron-code-physical-uuid-projection-v1"
UUID_SCHEMA = pa.schema(
    [
        pa.field("provider_uuid", pa.binary(16), nullable=False),
        pa.field("file_index", pa.int32(), nullable=False),
        pa.field("file_row", pa.int64(), nullable=False),
    ]
)
BATCH_ROWS = 65_536
PART_ROW_GROUP_ROWS = 16_384
FOOTER_CAP = 4 * MIB
PROJECTED_UUID_CAP = 320 * MIB
PROVIDER_READ_CAP = 384 * MIB
OUTPUT_CAP = 384 * MIB
MARKER_CAP = MIB
PARQUET_MAGIC = b"PAR1"
PARQUET_TRAILER_BYTES = 8


@dataclass(frozen=True)
class ProviderLayout:
    root: str
    files: int
    filename_digits: int
    uuid_field: str

    def path(self, index: int) -> str:
        return f"{self.root}/part_{index:0{self.filename_digits}d}.parquet"


PROVIDER_LAYOUTS = {
    **{
        SOURCE_PREFIX
        + split: ProviderLayout(f"{ORIGINAL_ROOT}/{split.replace('_', '-')}", EXPECTED_FILES, 5, PROVIDER_FIELD)
        for split in SYNTHETIC_SPLITS
    },
    "nemotron_sft/sft_code": ProviderLayout(
        "s3://marin-na/marin/raw/nemotron_pretraining_sft_v1-10f77e/Nemotron-SFT-Code", 78, 6, "id"
    ),
    "nemotron_sft/sft_general": ProviderLayout(
        "s3://marin-na/marin/raw/nemotron_pretraining_sft_v1-10f77e/Nemotron-SFT-General", 68, 6, "id"
    ),
    "nemotron_specialized/infinibyte_reasoning": ProviderLayout(
        "s3://marin-na/marin/raw/nemotron_pretraining_specialized_v1-a31fae/Nemotron-Pretraining-InfiniByte-Reasoning",
        30,
        6,
        "uuid",
    ),
    "nemotron_specialized_v1_1/code_concepts": ProviderLayout(
        "s3://marin-na/marin/raw/nemotron_pretraining_specialized_v1_1-b12f71/Nemotron-Pretraining-Code-Concepts",
        61,
        6,
        "uuid",
    ),
    "nemotron_cc_code_v1/all": ProviderLayout("s3://marin-na/marin/raw/nemotron_cc_code_v1-c55cd9/data", 167, 6, "uuid"),
}


def provider_inventory_identity(inventory: dict) -> str:
    """Hash original file order and byte pins without cluster-specific evidence."""
    source = inventory["source"]
    field = inventory.get("provider_uuid_field") or PROVIDER_LAYOUTS[source].uuid_field
    files = [
        {
            "file_index": item["file_index"],
            "path": item["path"],
            "raw_rows": item["raw_rows"],
            "provider_snapshot": {key: item["provider_snapshot"][key] for key in ("ETag", "size")},
        }
        for item in inventory["files"]
    ]
    return sha256(stable_json({"source": source, "provider_uuid_field": field, "files": files}))


class BoundedRemoteFile(io.RawIOBase):
    """Count consumed range-response bytes and reject oversized requests."""

    def __init__(self, stream, size, limit, *, cache_block_size: int | None = None):
        self.stream = stream
        self.size = size
        self.limit = limit
        self.bytes_read = 0
        self._block_cache = None
        if cache_block_size is not None:
            require(cache_block_size > 0, "Original reader cache blocks must be positive")
            block_count = (size + cache_block_size - 1) // cache_block_size
            self._block_cache = BlockCache(cache_block_size, self._read_range, size, maxblocks=block_count + 1)

    def close(self):
        if self._block_cache is not None:
            # The bound cache methods form reference cycles. Release file bytes before opening the next file.
            self._block_cache._fetch_block_cached.cache_clear()
            self._block_cache = None
        super().close()

    def readable(self):
        return True

    def seekable(self):
        return True

    def seek(self, offset, whence=io.SEEK_SET):
        return self.stream.seek(offset, whence)

    def tell(self):
        return self.stream.tell()

    def _read_range(self, start, end):
        end = min(end, self.size)
        if start >= end:
            return b""
        self.stream.seek(start)
        return self.stream.read(end - start)

    def read(self, size=-1):
        require(size >= 0, "Unbounded provider read is forbidden")
        planned = min(size, max(0, self.size - self.tell()))
        require(self.bytes_read + planned <= self.limit, "Actual provider projection exceeded its byte cap")
        if self._block_cache is None:
            result = self.stream.read(planned)
        else:
            start = self.tell()
            result = self._block_cache._fetch(start, start + planned)
            self.stream.seek(start + planned)
        self.bytes_read += len(result)
        require(len(result) == planned, "Truncated provider byte range")
        return result


def provider_snapshot(fs, key):
    fs.invalidate_cache(key)
    metadata = fs.info(key)
    return {"ETag": metadata["ETag"], "size": int(metadata["size"])}


def parquet_footer(reader, *, footer_cap: int = FOOTER_CAP):
    """Read only the Parquet header and exact footer range."""
    header = reader.read(len(PARQUET_MAGIC))
    reader.seek(-PARQUET_TRAILER_BYTES, io.SEEK_END)
    trailer = reader.read(PARQUET_TRAILER_BYTES)
    require(
        header == trailer[4:] == PARQUET_MAGIC,
        "Original provider object lacks plain Parquet magic",
    )
    footer_size = int.from_bytes(trailer[:4], "little")
    framing_size = len(header) + len(trailer)
    require(
        0 < footer_size <= min(footer_cap, reader.size, reader.limit) - framing_size,
        "Invalid original provider footer size",
    )
    reader.seek(-PARQUET_TRAILER_BYTES - footer_size, io.SEEK_END)
    return pq.read_metadata(io.BytesIO(header + reader.read(footer_size) + trailer))


def projected_uuid_bytes(parquet, expected_rows, uuid_field):
    """Validate the provider footer and determine the sole column's projected bytes."""
    require(parquet.metadata.num_rows == expected_rows, "Provider footer row count differs from historical pin")
    arrow_field = parquet.schema_arrow.field(uuid_field)
    require(
        pa.types.is_string(arrow_field.type) or pa.types.is_large_string(arrow_field.type),
        f"Original provider UUID field changed type: {arrow_field.type}",
    )
    rows = projected = 0
    for group_index in range(parquet.num_row_groups):
        group = parquet.metadata.row_group(group_index)
        columns = (group.column(i) for i in range(group.num_columns))
        (selected,) = (item for item in columns if item.path_in_schema == uuid_field)
        require(
            group.num_rows > 0 and selected.total_compressed_size > 0 and not selected.file_path,
            "Invalid original provider row group",
        )
        rows += group.num_rows
        projected += selected.total_compressed_size
    require(
        rows == expected_rows and 0 < projected <= PROJECTED_UUID_CAP, "Provider footer exceeds UUID projection bound"
    )
    return projected


def partition_uuid_rows(parquet, file_index, path, uuid_field):
    """Write each UUID and its physical row to the partition selected by its first byte."""
    locations = [[] for _ in range(PARTITIONS)]
    uuids = [[] for _ in range(PARTITIONS)]
    counts = [0] * PARTITIONS
    writers = {}
    file_row = 0
    with ExitStack() as stack:

        def flush(partition):
            if not locations[partition]:
                return
            if partition not in writers:
                writers[partition] = stack.enter_context(
                    pq.ParquetWriter(
                        path / f"part-{partition:02d}.parquet",
                        UUID_SCHEMA,
                        compression="zstd",
                        use_dictionary=["file_index"],
                        write_statistics=["file_index", "file_row"],
                    )
                )
            rows = locations[partition]
            table = pa.Table.from_arrays(
                [uuids[partition], [file_index] * len(rows), rows],
                schema=UUID_SCHEMA,
            )
            writers[partition].write_table(table)
            counts[partition] += len(rows)
            rows.clear()
            uuids[partition].clear()

        for group_index in range(parquet.num_row_groups):
            first_row = file_row
            for batch in parquet.iter_batches(
                columns=[uuid_field],
                row_groups=[group_index],
                batch_size=BATCH_ROWS,
                use_threads=False,
            ):
                for item in batch.column(0).to_pylist():
                    require(isinstance(item, str) and item, f"Missing original provider UUID at row {file_row}")
                    binary = UUID(item).bytes
                    partition = binary[0] % PARTITIONS
                    uuids[partition].append(binary)
                    locations[partition].append(file_row)
                    file_row += 1
                    if len(locations[partition]) == PART_ROW_GROUP_ROWS:
                        flush(partition)
            require(
                file_row - first_row == parquet.metadata.row_group(group_index).num_rows,
                "Incomplete provider UUID row group",
            )
        for partition in range(PARTITIONS):
            flush(partition)
    require(file_row == sum(counts) == parquet.metadata.num_rows, "Incomplete provider UUID projection")
    return counts


def marker_binding(item, inventory_sha256, route_sha256):
    return {
        "schema": QA_MARKER_SCHEMA if item["source"] == QA_SOURCE and item["target_cluster"] == 13 else MARKER_SCHEMA,
        "complete_provider_file": True,
        "complete_source": False,
        "cluster": item["target_cluster"],
        "source": item["source"],
        "inventory_sha256": inventory_sha256,
        "legacy_route_sha256": route_sha256,
        "historical_marker_sha256": item["historical_marker_sha256"],
        "file_index": item["file_index"],
        "provider_uri": item["path"],
        "provider_snapshot": item["provider_snapshot"],
        "provider_uuid_field": item["provider_uuid_field"],
        "provider_rows": item["raw_rows"],
        "partitions": PARTITIONS,
        "text_read": False,
    }


def validate_marker(marker, binding, prefix, *, verify_parts):
    require(all(marker.get(key) == value for key, value in binding.items()), "Provider checkpoint binding differs")
    require(
        0 < marker["provider_projected_uuid_bytes"] <= PROJECTED_UUID_CAP
        and 0 < marker["provider_range_read_bytes"] <= PROVIDER_READ_CAP,
        "Provider checkpoint exceeds its read envelope",
    )
    rows = size = 0
    previous = -1
    for part in marker["parts"]:
        if set(part) != {"partition", "uri", "sha256", "size", "rows"}:
            raise ValueError("Invalid provider checkpoint part schema")
        partition = part["partition"]
        digest = part["sha256"]
        require(
            type(partition) is int
            and previous < partition < PARTITIONS
            and re.fullmatch("[0-9a-f]{64}", digest)
            and part["uri"] == f"{prefix}/partition={partition:02d}/sha256={digest}/rows.parquet"
            and type(part["rows"]) is int
            and part["rows"] > 0
            and type(part["size"]) is int
            and 0 < part["size"] <= OUTPUT_CAP,
            "Invalid provider checkpoint part",
        )
        previous = partition
        rows += part["rows"]
        size += part["size"]
        require(size <= OUTPUT_CAP, "Provider checkpoint parts exceed the output cap")
        if verify_parts:
            fs, key = filesystem_for(part["uri"])
            require(fs.size(key) == part["size"], "Provider checkpoint part size changed")
            with fs.open(key, "rb") as stream:
                require(
                    transfer(stream, None, part["size"]) == (part["size"], digest), "Provider checkpoint part changed"
                )
    require(rows == marker["provider_rows"] and size == marker["output_bytes"], "Incomplete provider checkpoint")


def project_one_file(item, inventory_sha256, route, route_sha256, output_prefix, scratch_directory):
    """Read a single bound provider UUID column and publish its verified parts."""
    index = item["file_index"]
    prefix = f"{output_prefix.rstrip('/')}/providers/file={index:06d}"
    marker_uri = f"{prefix}/_complete.json"
    marker_fs, marker_key = filesystem_for(marker_uri)
    binding = marker_binding(item, inventory_sha256, route_sha256)
    if marker_fs.exists(marker_key):
        raw = read_bytes(marker_uri, MARKER_CAP)
        validate_marker(json.loads(raw), binding, prefix, verify_parts=True)
        LOG.info("Reused verified provider projection for file %06d", index)
        return

    with TemporaryDirectory(prefix=f"provider-uuid-{index:06d}-", dir=scratch_directory) as directory:
        work = Path(directory)
        with cluster_config.use_data_config(route):
            fs, key = filesystem_for(item["path"])
            snapshot = provider_snapshot(fs, key)
            require(snapshot == item["provider_snapshot"], f"Original R2 file {index} differs from its historical pin")
            with fs.open(key, "rb", block_size=64 * 1024, cache_type="none") as stream:
                with BoundedRemoteFile(stream, snapshot["size"], FOOTER_CAP) as reader:
                    metadata = parquet_footer(reader)
                    with pq.ParquetFile(reader, metadata=metadata, pre_buffer=False) as parquet:
                        projected = projected_uuid_bytes(parquet, item["raw_rows"], item["provider_uuid_field"])
                        reader.limit = PROVIDER_READ_CAP
                        counts = partition_uuid_rows(parquet, index, work, item["provider_uuid_field"])
                        actual = reader.bytes_read
            require(provider_snapshot(fs, key) == snapshot, f"Original R2 file {index} changed during projection")

        parts = []
        paths = sorted(work.glob("part-*.parquet"))
        size = sum(path.stat().st_size for path in paths)
        require(0 < size <= OUTPUT_CAP, "Provider projection output exceeds its byte cap")
        for path in paths:
            partition = int(path.stem.rsplit("-", 1)[1])
            uploaded = upload_content(path, f"{prefix}/partition={partition:02d}", "rows.parquet", OUTPUT_CAP)
            parts.append(
                {
                    "partition": partition,
                    "uri": uploaded["path"],
                    "sha256": uploaded["sha256"],
                    "size": uploaded["size"],
                    "rows": counts[partition],
                }
            )
        marker = binding | {
            "provider_projected_uuid_bytes": projected,
            "provider_range_read_bytes": actual,
            "output_bytes": size,
            "parts": parts,
        }
        validate_marker(marker, binding, prefix, verify_parts=False)
        raw = stable_json(marker)
        require(len(raw) <= MARKER_CAP, "Provider checkpoint marker exceeds its byte cap")
        marker_fs.pipe_file(marker_key, raw, mode="create")
        require(read_bytes(marker_uri, MARKER_CAP) == raw, "Provider marker failed readback")
        LOG.info("Completed provider projection for file %06d: %d rows, %d range bytes", index, item["raw_rows"], actual)


def load_inputs(inventory_uri, inventory_sha256, legacy_config, legacy_config_sha256):
    """Load the complete historical split inventory and its pinned storage route."""
    inventory = pinned_json(inventory_uri, inventory_sha256, MARKER_CAP)
    files = inventory["files"]
    source, target_cluster = inventory["source"], inventory["target_cluster"]
    layout = PROVIDER_LAYOUTS.get(source)
    require(
        layout is not None
        and type(target_cluster) is int
        and target_cluster >= 0
        and inventory["status"] == "historical_pins_verified"
        and len(files) == layout.files
        and inventory.get("provider_uuid_field", layout.uuid_field) == layout.uuid_field
        and sum(item["raw_rows"] for item in files) == inventory["provider_total_rows"]
        and sum(item["provider_snapshot"]["size"] for item in files) == inventory["provider_total_object_bytes"],
        "Inventory does not bind a complete historical Nemotron split",
    )
    for index, item in enumerate(files):
        pin = item["provider_snapshot"]
        require(
            item["file_index"] == index
            and item["path"] == layout.path(index)
            and re.fullmatch("[0-9a-f]{64}", item["historical_marker_sha256"])
            and re.fullmatch(r'"[0-9a-f]{32}(?:-[0-9]+)?"', pin["ETag"])
            and type(pin["size"]) is int
            and pin["size"] > 0
            and type(item["raw_rows"]) is int
            and item["raw_rows"] > 0,
            f"Invalid {source} provider pin for file {index}",
        )
    require(
        hashlib.sha256(legacy_config.read_bytes()).hexdigest() == legacy_config_sha256,
        "Legacy R2 routing configuration changed",
    )
    route = cluster_config.load_cluster_config_from_dirs(legacy_config.stem, [legacy_config.parent.resolve()])
    require(
        route.region_buckets["na"].name == "marin-na"
        and route.region_buckets["na"].store == cluster_config.StoreType.R2,
        "Original provider route does not identify the historical R2 bucket",
    )
    # Bucket routing consults the configured directory registry across clusters.
    legacy_dir = str(legacy_config.parent.resolve())
    if legacy_dir not in cluster_config.MARIN_CLUSTER_CONFIG_DIRS:
        cluster_config.MARIN_CLUSTER_CONFIG_DIRS = (*cluster_config.MARIN_CLUSTER_CONFIG_DIRS, legacy_dir)
        cluster_config.reset_data_config_cache()
    buckets = cluster_config.data_buckets()
    require(
        buckets["marin-na"].store == cluster_config.StoreType.R2
        and buckets["marin-us-east-02a"].store == cluster_config.StoreType.COREWEAVE,
        "Provider and output buckets do not route to their pinned backends",
    )
    return [
        item | {"source": source, "target_cluster": target_cluster, "provider_uuid_field": layout.uuid_field}
        for item in files
    ], route


def add_input_arguments(parser: argparse.ArgumentParser) -> None:
    """Add the inventory and storage route pins shared by preflight and projection."""
    parser.add_argument("--inventory", required=True)
    parser.add_argument("--inventory-sha256", required=True)
    parser.add_argument("--legacy-config", type=Path, required=True)
    parser.add_argument("--legacy-config-sha256", required=True)


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__)
    add_input_arguments(parser)
    parser.add_argument("--output-prefix", required=True)
    parser.add_argument("--file-index", action="append", type=int, default=[])
    parser.add_argument("--scratch-directory")
    args = parser.parse_args()

    files, route = load_inputs(args.inventory, args.inventory_sha256, args.legacy_config, args.legacy_config_sha256)
    require(
        re.fullmatch(r"s3://marin-us-east-02a/marin/user/[^/]+/.+", args.output_prefix),
        "Output must be a private CoreWeave East user prefix",
    )
    assignments = args.file_index
    if not assignments:
        job = get_job_info()
        require(job is not None and 0 <= job.task_index < job.num_tasks <= len(files), "Invalid Iris file partition")
        assignments = range(job.task_index, len(files), job.num_tasks)
    require(
        len(set(assignments)) == len(assignments) and all(0 <= index < len(files) for index in assignments),
        "Invalid or repeated provider file index",
    )
    for index in assignments:
        project_one_file(
            files[index],
            args.inventory_sha256,
            route,
            args.legacy_config_sha256,
            args.output_prefix,
            args.scratch_directory,
        )


if __name__ == "__main__":
    main()
