# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Verify original HPLT row coordinates against the exact archived ingress order."""

import hashlib
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from rigging.filesystem.buckets import S3UploadPolicy, _s3_filesystem
from rigging.filesystem.cluster_config import BucketSpec, StoreType

from experiments.datakit.scripts.hero_row_locations.nemotron_v21.uuid_index import MIB, require, sha256
from experiments.datakit.store.normalized_provider_uuids import provider_identity_key

ROOT = "s3://marin-na/marin/raw/hplt_v3_2a08d6f3"
EMPTY_SIZE = 176
EMPTY_SHA256 = "05af67f5a94e6cfcbb0e4349621f2452d1d65011de151856823d117392cfbc6f"
EMPTY_MD5 = "c19ef1c83885e49f1bb9aba8eecebfeb"
FOOTER_FRAMING = 8
MAX_ARCHIVED_FOOTER = 32 * MIB
PARQUET_MAGIC = b"PAR1"


def filesystem():
    """Use the existing R2 connection settings for the legacy frozen archive bucket."""
    archive = _s3_filesystem(BucketSpec("marin-na", StoreType.R2), S3UploadPolicy.STANDARD)
    archive.retries = 1
    return archive


def archived_file(index: int) -> str:
    """Resolve the historical Zephyr output slot for this exact original provider file."""
    return f"{ROOT}/data-{index:05d}-of-01294.parquet"


def archived_id_body_budget(archive: dict) -> int:
    """Count the disjoint footer, header, and UUID column reads for one frozen shard."""
    return archive["footer_body_bytes"] - len(PARQUET_MAGIC) + archive["archived_id_column_compressed_bytes"]


def validate_archived_inventory(original: dict, empty: list[dict], contributing: list[dict]) -> None:
    """Require every historical input slot and exactly the frozen eligible population."""
    files = original["provider_files"]
    require(
        len(files) == 1294
        and sorted(item["index"] for item in empty + contributing) == list(range(len(files)))
        and all(item["uri"] == archived_file(item["index"]) for item in empty + contributing)
        and all(
            item["eligible_rows"] == 0
            and item["size"] == EMPTY_SIZE
            and item["sha256"] == EMPTY_SHA256
            and item["etag"].strip('"') == EMPTY_MD5
            for item in empty
        )
        and sum(item["eligible_rows"] for item in contributing) == original["provider_eligibility"]["projected_rows"],
        "Frozen HPLT archive population differs from its original mapping or eligibility",
    )
    for item in contributing:
        groups = item["id_projection_ranges"]
        require(
            0 < item["eligible_rows"] <= files[item["index"]]["rows"]
            and 0 < item["footer_body_bytes"] - 16 < MAX_ARCHIVED_FOOTER
            and [group["row_group"] for group in groups] == list(range(len(groups)))
            and sum(group["rows"] for group in groups) == item["eligible_rows"]
            and sum(group["range_size"] for group in groups) == item["archived_id_column_compressed_bytes"]
            and all(
                group["rows"] > 0
                and 4
                <= group["range_start"]
                < group["range_start"] + group["range_size"]
                <= item["bytes"] - item["footer_body_bytes"] + FOOTER_FRAMING
                for group in groups
            ),
            "Invalid frozen HPLT archive UUID column layout",
        )


def archived_uuid_order(fs, archive: dict, local: Path) -> tuple[bytes, int]:
    """Read only the pinned historical UUID column and complete Parquet footer."""
    key = archive["uri"].removeprefix("s3://")
    size = archive["bytes"]
    footer_start = size - archive["footer_body_bytes"] + FOOTER_FRAMING
    budget = archived_id_body_budget(archive)
    read = 0

    def check_pin():
        fs.invalidate_cache(key)
        metadata = fs.info(key)
        require(
            metadata["size"] == size and metadata["ETag"] == archive["etag"],
            "Frozen historical HPLT archive object changed",
        )

    def get(start, end):
        nonlocal read
        require(0 <= start < end <= size and read + end - start <= budget, "HPLT historical UUID read exceeded its cap")
        raw = fs.cat_file(key, start=start, end=end)
        require(len(raw) == end - start, "Truncated HPLT historical UUID range")
        read += len(raw)
        return raw

    check_pin()
    header = get(0, len(PARQUET_MAGIC))
    footer = get(footer_start, size)
    require(
        header == footer[-4:] == PARQUET_MAGIC
        and len(footer) == int.from_bytes(footer[-8:-4], "little") + FOOTER_FRAMING
        and sha256(footer) == archive["footer_sha256"],
        "Frozen archived HPLT Parquet footer changed",
    )
    # A sparse temporary file lets Arrow decode the exact UUID ranges without reading text columns.
    with local.open("wb") as stream:
        stream.write(header)
        for group in archive["id_projection_ranges"]:
            start = group["range_start"]
            stream.seek(start)
            stream.write(get(start, start + group["range_size"]))
        stream.seek(footer_start)
        stream.write(footer)
    with pq.ParquetFile(local, pre_buffer=False) as parquet:
        require(
            parquet.metadata.num_rows == archive["eligible_rows"]
            and parquet.metadata.num_row_groups == len(archive["id_projection_ranges"]),
            "Frozen HPLT archive row geometry changed",
        )
        ids = parquet.read(columns=["id"], use_threads=False)["id"]
    check_pin()
    require(len(ids) == archive["eligible_rows"] and not ids.null_count and read == budget, "Incomplete historical IDs")
    return b"".join(provider_identity_key(value) for value in ids.to_pylist()), read


def verify_original_order(projected: pa.Table, archived_ids: bytes, archive: dict) -> str:
    """Require identical eligible native UUID byte order and multiplicity."""
    ids = projected["provider_uuid"].combine_chunks()
    require(
        len(ids) == archive["eligible_rows"] and not ids.null_count and ids.type == pa.binary(16),
        "Original HPLT eligible row total differs from the historical ingress",
    )
    start = 16 * ids.offset
    actual = memoryview(ids.buffers()[1]).cast("B")[start : start + 16 * len(ids)]
    require(actual == archived_ids, "Original eligible UUIDs diverge from the frozen HPLT ingress order")
    return hashlib.sha256(actual).hexdigest()
