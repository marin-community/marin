# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""In-region survey of the LCE build inputs: component layouts, doc boundaries, manifests.

Reads narrow prefixes and a handful of files. Nothing is copied and no bulk listing is
issued from outside the region. Prints one JSON document with everything it found; a section
that fails records its error instead of failing the whole survey.
"""

from __future__ import annotations

import json
import traceback
from collections.abc import Callable

import pyarrow.parquet as pq
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath, prefix_join

CROSSREPO_ROOT = "s3://marin-us-east-02a/marin/experiments/crossrepo-longctx"
SYNTH_ROOT = "s3://marin-us-east-02a/marin/experiments/lcsynth/component-c-2026.12.22"
LONGMINO_ROOT = "s3://marin-us-east-02a/marin/dolma3_longmino_marin"
HERO_TOKENIZE_ROOT = "s3://marin-us-east-02a/marin/datakit/tokenize"
LONGMINO_BUCKETS = ("64k-128k", "128k-256k", "256k-512k", "512k-1M", "1M+")


def _join(*parts: str) -> str:
    path = parts[0]
    for part in parts[1:]:
        path = prefix_join(path, part)
    return path


def _listing(path: str, limit: int = 40) -> list[str]:
    if not StoragePath(path).exists():
        return []
    entries = sorted(str(entry).rstrip("/") for entry in StoragePath(path).ls())
    return [entry.split("/")[-1] for entry in entries[:limit]]


def _count(pattern: str) -> int:
    return sum(1 for _ in StoragePath(pattern).glob())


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


def _document_grouping(shard: str, limit: int = 4096, columns: tuple[str, ...] = ("id", "chunk_index")) -> dict:
    """Whether one document's chunk rows stay adjacent inside a shard."""
    seen: list[str] = []
    repeats = 0
    chunk_indexes: list[int] = []
    with StoragePath(shard).open("rb") as handle:
        parquet = pq.ParquetFile(handle)
        available = {field.name for field in parquet.schema_arrow}
        selected = [column for column in columns if column in available]
        for batch in parquet.iter_batches(batch_size=1024, columns=selected):
            ids = batch.column("id").to_pylist()
            chunks = batch.column("chunk_index").to_pylist() if "chunk_index" in selected else [0] * len(ids)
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


def _safe(report: dict, name: str, build: Callable[[], object]) -> None:
    try:
        report[name] = build()
    except Exception:  # noqa: BLE001 - the survey reports every failure instead of stopping
        report[name] = {"error": traceback.format_exc(limit=3)}


def main() -> None:
    configure_coreweave_s3()
    report: dict = {}

    def crossrepo() -> dict:
        result = {
            "root": _listing(CROSSREPO_ROOT),
            "prod_v1": _listing(_join(CROSSREPO_ROOT, "prod_v1")),
            "topup": _listing(_join(CROSSREPO_ROOT, "topup")),
        }
        for name in ("prod_v1", "topup"):
            sample = _first_parquet(_join(CROSSREPO_ROOT, name))
            result[f"{name}_sample"] = {"path": sample, **_schema(sample)} if sample else None
        return result

    def synth() -> dict:
        result = {"root": _listing(SYNTH_ROOT), "data": _listing(_join(SYNTH_ROOT, "data"))}
        sample = _first_parquet(_join(SYNTH_ROOT, "data"))
        result["sample"] = {"path": sample, **_schema(sample)} if sample else None
        return result

    def longmino() -> dict:
        return {
            bucket: {
                "root": _listing(_join(LONGMINO_ROOT, bucket)),
                "files": _listing(_join(LONGMINO_ROOT, bucket, "2026.12.19")),
                "train": _listing(_join(LONGMINO_ROOT, bucket, "2026.12.19", "train"), limit=12),
                "has_stats": StoragePath(
                    _join(LONGMINO_ROOT, bucket, "2026.12.19", "length_stats.json")
                ).exists(),
            }
            for bucket in LONGMINO_BUCKETS
        }

    def hero_source() -> dict:
        source = _join(HERO_TOKENIZE_ROOT, "institutional_books_3c51f229")
        result = {"root": _listing(source), "train": _listing(_join(source, "train"), limit=12)}
        result["train_shards"] = _count(_join(source, "train", "*.parquet"))
        shard = _first_parquet(_join(source, "train"))
        if shard:
            result["schema"] = {"path": shard, **_schema(shard)}
            result["grouping"] = _document_grouping(shard)
        return result

    def hero_shards() -> dict:
        """Shard counts for the mix's selected sources, so the build cost is visible."""
        sources = (
            "institutional_books_3c51f229",
            "dolma4pdfs_f2131a7f",
            "sec-edgar_afe878fe",
            "swe-rebench-contree_11e63564",
        )
        return {
            name: {"exists": StoragePath(_join(HERO_TOKENIZE_ROOT, name)).exists(), "shards": _count(
                _join(HERO_TOKENIZE_ROOT, name, "train", "*.parquet")
            )}
            for name in sources
        }

    _safe(report, "crossrepo", crossrepo)
    _safe(report, "synth", synth)
    _safe(report, "longmino", longmino)
    _safe(report, "hero_source", hero_source)
    _safe(report, "hero_shards", hero_shards)

    print(json.dumps(report, indent=2, default=str))


if __name__ == "__main__":
    main()
