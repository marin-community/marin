# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""In-region survey of the LCE build inputs: component layouts, doc boundaries, manifests.

Reads narrow prefixes and a handful of files. Nothing is copied and no bulk listing is
issued from outside the region. Prints one JSON document with everything it found.
"""

from __future__ import annotations

import json

import pyarrow.parquet as pq
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath, prefix_join

CROSSREPO_ROOT = "s3://marin-us-east-02a/marin/experiments/crossrepo-longctx"
SYNTH_ROOT = "s3://marin-us-east-02a/marin/experiments/lcsynth/component-c-2026.12.22"
LONGMINO_ROOT = "s3://marin-us-east-02a/marin/dolma3_longmino_marin"
HERO_TOKENIZE_ROOT = "s3://marin-us-east-02a/marin/datakit/tokenize"


def _listing(path: str, limit: int = 40) -> list[str]:
    if not StoragePath(path).exists():
        return []
    entries = sorted(str(entry).rstrip("/") for entry in StoragePath(path).ls())
    return [entry.split("/")[-1] for entry in entries[:limit]]


def _schema(path: str) -> dict:
    with StoragePath(path).open("rb") as handle:
        parquet = pq.ParquetFile(handle)
        return {
            "columns": [field.name for field in parquet.schema_arrow],
            "rows": parquet.metadata.num_rows,
            "row_groups": parquet.metadata.num_row_groups,
        }


def _first_parquet(path: str) -> str | None:
    if not StoragePath(path).exists():
        return None
    for pattern in ("*.parquet", "*/*.parquet", "*/*/*.parquet"):
        matches = sorted(str(entry) for entry in StoragePath(prefix_join(path, pattern)).glob())
        if matches:
            return matches[0]
    return None


def _document_grouping(shard: str, limit: int = 4096) -> dict:
    """Whether consecutive rows of one document stay inside one shard."""
    seen: list[str] = []
    repeats = 0
    chunk_indexes: list[int] = []
    with StoragePath(shard).open("rb") as handle:
        parquet = pq.ParquetFile(handle)
        for batch in parquet.iter_batches(batch_size=1024, columns=["id", "chunk_index"]):
            ids = batch.column("id").to_pylist()
            chunks = batch.column("chunk_index").to_pylist()
            for document_id, chunk_index in zip(ids, chunks, strict=True):
                chunk_indexes.append(int(chunk_index))
                if seen and seen[-1] == document_id:
                    repeats += 1
                seen.append(document_id)
            if len(seen) >= limit:
                break
    return {
        "rows_read": len(seen),
        "unique_ids": len(set(seen)),
        "adjacent_same_id_rows": repeats,
        "first_chunk_indexes": chunk_indexes[:8],
        "chunk_indexes_are_nonzero": any(index > 0 for index in chunk_indexes),
    }


def main() -> None:
    configure_coreweave_s3()
    report: dict = {}

    report["crossrepo"] = {
        "root": _listing(CROSSREPO_ROOT),
        "prod_v1": _listing(prefix_join(CROSSREPO_ROOT, "prod_v1")),
        "topup": _listing(prefix_join(CROSSREPO_ROOT, "topup")),
    }
    for name in ("prod_v1", "topup"):
        sample = _first_parquet(prefix_join(CROSSREPO_ROOT, name))
        report["crossrepo"][f"{name}_schema"] = {"path": sample, **_schema(sample)} if sample else None

    report["synth"] = {"root": _listing(SYNTH_ROOT), "data": _listing(prefix_join(SYNTH_ROOT, "data"))}
    sample = _first_parquet(prefix_join(SYNTH_ROOT, "data"))
    report["synth"]["schema"] = {"path": sample, **_schema(sample)} if sample else None

    report["longmino"] = {
        bucket: {
            "root": _listing(prefix_join(LONGMINO_ROOT, bucket)),
            "files": _listing(prefix_join(LONGMINO_ROOT, bucket, "2026.12.19")),
            "train": _listing(prefix_join(LONGMINO_ROOT, bucket, "2026.12.19", "train"), limit=12),
        }
        for bucket in ("64k-128k", "128k-256k", "256k-512k", "512k-1M", "1M+")
    }

    sample_source = prefix_join(HERO_TOKENIZE_ROOT, "institutional_books_3c51f229")
    report["hero_source"] = {
        "root": _listing(sample_source),
        "train": _listing(prefix_join(sample_source, "train"), limit=12),
    }
    shard = _first_parquet(prefix_join(sample_source, "train"))
    if shard:
        report["hero_source"]["schema"] = {"path": shard, **_schema(shard)}
        report["hero_source"]["grouping"] = _document_grouping(shard)

    print(json.dumps(report, indent=2, default=str))


if __name__ == "__main__":
    main()
