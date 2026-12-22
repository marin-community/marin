# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Measure long-document token supply in the pretraining store and per source.

Subcommands:

- ``probe``: read the Harrier store's ``artifact.json`` and every cell ledger, then
  report cell count, document count, token count, and whether published length
  statistics already exist.
- ``cells``: exact per-cell token totals above each threshold, reading document
  offsets only. Reuses a published ``length_stats.json`` for thresholds it covers.
- ``sources``: per-source document-length distribution from a bounded sample of
  each source's datakit tokenized shards, scaled to the source's shard count.

Every mode writes JSON plus a markdown summary under ``--output-prefix``. Nothing
is read or written outside the job's region.
"""

from __future__ import annotations

import argparse
import asyncio
import json
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
import pyarrow.parquet as pq
from levanter.data.text.length_bucket import (
    DOCUMENT_CHUNK_ROWS,
    BucketLengthStats,
    DocumentLengthStats,
    document_length_stats,
)
from levanter.store.cache import TreeCache
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath, prefix_join

DEFAULT_STORE = "s3://marin-us-east-02a/marin/datakit/store/harrier-all-sources-k40-q5-fuzzy-dedup-exempt16/2026.08.18"
HARRIER_STATS_NAMES = (
    "grug/moe-hero/harrier-length-stats/2026.11.05",
    "grug/moe-hero/harrier-length-stats",
)
LENGTH_THRESHOLDS = (32_768, 65_536, 131_072, 262_144)
# Above this many cells, per-cell work runs on this many threads; each cell is I/O bound on offsets.
DEFAULT_THREADS = 24


RECORD_FILENAME = ".artifact.json"


def _resolve_store_path(prefix: str, path: str) -> str:
    """Store payloads record paths relative to ``MARIN_PREFIX`` unless they are absolute."""
    if "://" in path:
        return path
    return prefix_join(prefix, path)


def load_store_artifact(store: str) -> dict:
    """Read the store's record payload without materializing any cache."""
    target = prefix_join(store, RECORD_FILENAME)
    if not StoragePath(target).exists():
        listing = sorted(str(entry) for entry in StoragePath(store).ls()) if StoragePath(store).exists() else []
        raise FileNotFoundError(f"no {RECORD_FILENAME} at {store}; store root holds {listing[:40]}")
    document = json.loads(StoragePath(target).read_text())
    payload = document.get("result")
    if isinstance(payload, dict) and "buckets" in payload:
        return payload
    if "buckets" in document:
        return document
    raise ValueError(f"unexpected store record shape at {target}: {sorted(document)[:20]}")


def cell_list(artifact: dict, prefix: str) -> list[tuple[int, int, str, int]]:
    """Return ``(cluster, quality, path, total_tokens)`` for every populated cell."""
    cells = [
        (
            int(bucket["cluster_id"]),
            int(bucket["quality_bucket"]),
            _resolve_store_path(prefix, str(bucket["path"])),
            int(bucket["total_tokens"]),
        )
        for bucket in artifact["buckets"]
    ]
    return sorted(cells)


def find_published_stats(prefix: str) -> str | None:
    """Return the first published ``length_stats.json`` directory under ``prefix``."""
    for name in HARRIER_STATS_NAMES:
        candidate = prefix_join(prefix, name)
        target = prefix_join(candidate, "length_stats.json")
        if StoragePath(target).exists():
            return candidate
    return None


def probe(store: str, prefix: str) -> dict:
    configure_coreweave_s3()
    artifact = load_store_artifact(store)
    cells = cell_list(artifact, prefix)
    published = find_published_stats(prefix)

    def describe(cell: tuple[int, int, str, int]) -> dict:
        cluster, quality, path, total_tokens = cell
        cache = TreeCache.load(path, {"input_ids": np.empty(0, dtype=np.int32)})
        return {
            "cluster": cluster,
            "quality": quality,
            "total_tokens": total_tokens,
            "documents": cache.flat_field_num_rows("input_ids"),
            "cache_tokens": cache.flat_field_length("input_ids"),
        }

    with ThreadPoolExecutor(max_workers=DEFAULT_THREADS) as pool:
        described = list(pool.map(describe, cells))

    return {
        "store": store,
        "version": artifact.get("version"),
        "tokenizer": artifact.get("tokenizer"),
        "cluster_view": artifact.get("cluster_view"),
        "bucket_edges": artifact.get("bucket_edges"),
        "source_count": len(artifact.get("source_names") or []),
        "source_names": artifact.get("source_names"),
        "cell_count": len(cells),
        "total_tokens": sum(row["total_tokens"] for row in described),
        "total_documents": sum(row["documents"] for row in described),
        "published_length_stats_dir": published,
        "cells": described,
    }


def cell_length_stats(store: str, cells: Sequence[tuple[int, int, str, int]], thresholds: Sequence[int]) -> dict:
    """Exact per-cell length totals, scanning document offsets cell by cell."""

    def measure(cell: tuple[int, int, str, int]) -> tuple[str, DocumentLengthStats]:
        cluster, quality, path, _ = cell
        cache = TreeCache.load(path, {"input_ids": np.empty(0, dtype=np.int32)})
        stats = asyncio.run(document_length_stats(cache, thresholds=thresholds, chunk_rows=DOCUMENT_CHUNK_ROWS))
        return f"c{cluster:02d}q{quality}", stats

    with ThreadPoolExecutor(max_workers=DEFAULT_THREADS) as pool:
        measured = dict(pool.map(measure, cells))
    return {name: stats.model_dump() for name, stats in measured.items()}


def _resolve_cache_path(prefix: str, path: str) -> str:
    """Resolve a tokenized cache directory, tolerating a fingerprint suffix and the split subdir."""
    resolved = path if "://" in path else prefix_join(prefix, path)
    if not StoragePath(resolved).exists():
        parent, _, version = resolved.rstrip("/").rpartition("/")
        if parent:
            candidates = sorted(
                str(entry).rstrip("/")
                for entry in StoragePath(parent).ls()
                if str(entry).split("/")[-1].startswith(f"{version}_")
            )
            if len(candidates) == 1:
                resolved = candidates[0]
    train = prefix_join(resolved, "train")
    if StoragePath(train).exists():
        return train
    return resolved


def named_cache_length_stats(caches: Sequence[tuple[str, str]], thresholds: Sequence[int]) -> dict[str, dict]:
    """Exact length totals for named tokenized caches, reading document offsets only."""

    def measure(item: tuple[str, str]) -> tuple[str, dict]:
        name, path = item
        cache = TreeCache.load(path, {"input_ids": np.empty(0, dtype=np.int32)})
        stats = asyncio.run(document_length_stats(cache, thresholds=thresholds, chunk_rows=DOCUMENT_CHUNK_ROWS))
        return name, stats.model_dump()

    with ThreadPoolExecutor(max_workers=min(DEFAULT_THREADS, max(1, len(caches)))) as pool:
        return dict(pool.map(measure, caches))


def reuse_published_stats(published_dir: str, thresholds: Sequence[int]) -> dict | None:
    """Load published per-cell stats when they cover every requested threshold."""
    raw = BucketLengthStats.model_validate_json(StoragePath(prefix_join(published_dir, "length_stats.json")).read_text())
    covered = {int(threshold) for row in raw.buckets.values() for threshold in row.tokens_above}
    if not set(thresholds).issubset(covered):
        return None
    return {
        "chunk_rows": raw.chunk_rows,
        "buckets": {name: row.model_dump() for name, row in raw.buckets.items()},
    }


def _shard_paths(directory: str) -> list[str]:
    """Tokenized attribute shards for one source, under its split subdirectory."""
    for pattern in ("train/*.parquet", "*/*.parquet", "*.parquet"):
        shards = sorted(str(m) for m in StoragePath(prefix_join(directory, pattern)).glob())
        if shards:
            return shards
    return []


@dataclass(frozen=True)
class SourceSample:
    """One sampled tokenized shard and the document lengths it contributes."""

    source: str
    shard: str
    documents: int
    tokens: int
    tokens_above: dict[int, int]


def _shard_token_lengths(path: str, max_documents: int) -> tuple[int, int, list[int]]:
    """Read up to ``max_documents`` documents of one tokenized shard.

    The tokenized attribute shards hold ``id``, ``chunk_index`` and ``input_ids``,
    with one row per chunk of a long document. Documents arrive in ``id`` order,
    so the sampled ids form a contiguous prefix of the shard.
    """
    lengths: list[int] = []
    current_id: str | None = None
    current_tokens = 0
    documents = 0
    tokens = 0
    with StoragePath(path).open("rb") as handle:
        parquet = pq.ParquetFile(handle)
        for batch in parquet.iter_batches(batch_size=1024, columns=["id", "input_ids"]):
            ids = batch.column("id").to_pylist()
            token_lists = batch.column("input_ids").to_pylist()
            for document_id, token_ids in zip(ids, token_lists, strict=True):
                if document_id != current_id:
                    if current_id is not None:
                        lengths.append(current_tokens)
                        tokens += current_tokens
                        documents += 1
                        if documents >= max_documents:
                            return documents, tokens, lengths
                    current_id = document_id
                    current_tokens = 0
                current_tokens += len(token_ids)
            if documents >= max_documents:
                break
    if current_id is not None:
        lengths.append(current_tokens)
        tokens += current_tokens
        documents += 1
    return documents, tokens, lengths


def source_stats(
    sources: dict[str, str],
    *,
    thresholds: Sequence[int],
    shards_per_source: int,
    max_documents_per_shard: int,
) -> dict:
    """Sampled per-source length distribution, scaled by the source's shard count."""

    def measure(item: tuple[str, str]) -> list[SourceSample]:
        source, directory = item
        shard_paths = _shard_paths(directory)
        if not shard_paths:
            return []
        picked = shard_paths[:shards_per_source]
        samples: list[SourceSample] = []
        for shard in picked:
            documents, tokens, lengths = _shard_token_lengths(shard, max_documents_per_shard)
            if documents == 0:
                continue
            array = np.asarray(lengths, dtype=np.int64)
            samples.append(
                SourceSample(
                    source=source,
                    shard=shard,
                    documents=documents,
                    tokens=tokens,
                    tokens_above={threshold: int(array[array > threshold].sum()) for threshold in thresholds},
                )
            )
        if len(samples) < len(picked):
            # Keep the shard count visible even when a shard was unreadable.
            samples.append(
                SourceSample(
                    source=source, shard="<unread>", documents=0, tokens=0, tokens_above={t: 0 for t in thresholds}
                )
            )
        return samples

    with ThreadPoolExecutor(max_workers=DEFAULT_THREADS) as pool:
        measured = list(pool.map(measure, sorted(sources.items())))

    per_source: dict[str, dict] = {}
    for samples in measured:
        if not samples:
            continue
        source = samples[0].source
        shard_paths = [s for s in samples if s.shard != "<unread>"]
        unread = len([s for s in samples if s.shard == "<unread>"])
        sampled_documents = sum(s.documents for s in shard_paths)
        sampled_tokens = sum(s.tokens for s in shard_paths)
        if sampled_documents == 0:
            per_source[source] = {"status": "no_documents_sampled", "unread_shards": unread}
            continue
        directory = sources[source]
        total_shards = len(_shard_paths(directory))
        scale = total_shards / max(1, len(shard_paths))
        share = {
            threshold: sum(s.tokens_above[threshold] for s in shard_paths) / sampled_tokens for threshold in thresholds
        }
        per_source[source] = {
            "status": "sampled",
            "search_dir": directory,
            "total_shards": total_shards,
            "sampled_shards": len(shard_paths),
            "shard_scale": scale,
            "sampled_documents": sampled_documents,
            "sampled_tokens": sampled_tokens,
            "mean_document_tokens": sampled_tokens / sampled_documents,
            "tokens_above_sample": {
                threshold: sum(s.tokens_above[threshold] for s in shard_paths) for threshold in thresholds
            },
            "long_token_share": share,
            "estimated_total_tokens": sampled_tokens * scale,
            "estimated_tokens_above": {threshold: share[threshold] * sampled_tokens * scale for threshold in thresholds},
        }
    return per_source


def _markdown_table_cells(cells: dict, thresholds: Sequence[int]) -> str:
    lines = [
        "| cell | docs | total tokens | " + " | ".join(f">{t // 1024}k" for t in thresholds) + " |",
        "| --- | --- | --- | " + " | ".join("---" for _ in thresholds) + " |",
    ]
    for name in sorted(cells):
        row = cells[name]
        above_counts = {int(threshold): count for threshold, count in row["tokens_above"].items()}
        above = " | ".join(
            f"{above_counts[t] / 1e9:.1f}B ({above_counts[t] / row['total_tokens']:.2%})" for t in thresholds
        )
        lines.append(f"| {name} | {row['num_documents']:,} | {row['total_tokens'] / 1e9:.1f}B | {above} |")
    return "\n".join(lines)


def _markdown_table_sources(per_source: dict, thresholds: Sequence[int], category_of) -> str:
    rows = []
    for source, row in per_source.items():
        if row.get("status") != "sampled":
            continue
        above = sum(row["estimated_tokens_above"].values())
        if above <= 0:
            continue
        rows.append((row["estimated_tokens_above"], source, row))
    lines = [
        "| source | category | est. total (B) | "
        + " | ".join(f"est. >{t // 1024}k" for t in thresholds)
        + " | sampled docs |",
        "| --- | --- | --- | " + " | ".join("---" for _ in thresholds) + " | --- |",
    ]
    for estimated, source, row in sorted(rows, key=lambda item: -item[0][max(thresholds)]):
        cells = " | ".join(f"{estimated[t] / 1e9:.3f}B" for t in thresholds)
        sampled_documents = row["sampled_documents"]
        total = row["estimated_total_tokens"] / 1e9
        lines.append(f"| {source} | {category_of(source)} | {total:.1f} | {cells} | {sampled_documents:,} |")
    return "\n".join(lines)


CATEGORY_RULES = (
    ("book", ("gutenberg", "books", "doab", "pressbooks", "pmc_books", "oercommons", "libretexts", "wikiteam")),
    (
        "paper",
        ("arxiv", "pubmed", "pes2o", "biorxiv", "medrxiv", "openalex", "paper", "abstract", "peer", "patent", "uspto"),
    ),
    (
        "legal",
        ("caselaw", "regulations", "usgpo", "eurlex", "legislation", "hansard", "library_of_congress", "sec_edgar"),
    ),
    ("code", ("github", "stack", "code", "coderforge", "sta", "swe", "dolma_code", "repos")),
    ("web", ("common_crawl", "cc", "fineweb", "dclm", "web", "news", "nemotron_cc", "climblab")),
)


def category_of(source: str) -> str:
    lowered = source.lower()
    for category, needles in CATEGORY_RULES:
        if any(needle in lowered for needle in needles):
            return category
    return "other"


def write_outputs(output_prefix: str, name: str, payload: dict, summary: str) -> None:
    directory = prefix_join(output_prefix, name)
    StoragePath(directory).mkdirs()
    StoragePath(prefix_join(directory, f"{name}.json")).write_text(json.dumps(payload, indent=2, default=str))
    StoragePath(prefix_join(directory, "SUMMARY.md")).write_text(summary)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("probe", "cells", "caches", "sources"))
    parser.add_argument("--store", default=DEFAULT_STORE)
    parser.add_argument("--prefix", default="s3://marin-us-east-02a/marin")
    parser.add_argument("--output-prefix", default="s3://marin-us-east-02a/marin/lcemix/inventory/2026.12.19")
    parser.add_argument("--thresholds", default=",".join(str(t) for t in LENGTH_THRESHOLDS))
    parser.add_argument("--cases", default="experiments/datakit/hero_data_paths.json")
    parser.add_argument("--shards-per-source", type=int, default=4)
    parser.add_argument("--documents-per-shard", type=int, default=4_096)
    parser.add_argument("--sources", default="")
    args = parser.parse_args()
    thresholds = tuple(int(value) for value in args.thresholds.split(",") if value)
    configure_coreweave_s3()

    if args.mode in ("probe", "cells"):
        artifact = load_store_artifact(args.store)
        cells = cell_list(artifact, args.prefix)

    if args.mode == "probe":
        payload = probe(args.store, args.prefix)
        summary = "\n".join(
            [
                "# Harrier store probe",
                "",
                f"- store: `{args.store}`",
                f"- cells: {payload['cell_count']}",
                f"- documents: {payload['total_documents']:,}",
                f"- tokens: {payload['total_tokens'] / 1e12:.2f}T",
                f"- sources in store: {payload['source_count']}",
                f"- published length stats: `{payload['published_length_stats_dir']}`",
            ]
        )
        write_outputs(args.output_prefix, "probe", payload, summary)
        print(summary)
        return

    if args.mode == "cells":
        published = find_published_stats(args.prefix)
        reused = reuse_published_stats(published, thresholds) if published else None
        if reused is not None:
            payload = {"source": published, "reused": True, **reused}
        else:
            payload = {
                "source": args.store,
                "reused": False,
                "chunk_rows": DOCUMENT_CHUNK_ROWS,
                "buckets": cell_length_stats(args.store, cells, thresholds),
            }
        summary = "\n".join(
            [
                "# Per-cell long-token supply (Harrier store)",
                "",
                f"source: `{payload['source']}`, reused published statistics: {payload['reused']}",
                "",
                _markdown_table_cells(payload["buckets"], thresholds),
            ]
        )
        write_outputs(args.output_prefix, "cells", payload, summary)
        print(summary)
        return

    if args.mode == "caches":
        cases = json.loads(StoragePath(args.cases).read_text())
        caches = [(name, _resolve_cache_path(args.prefix, path)) for name, path in cases.items()]
        buckets = named_cache_length_stats(caches, thresholds)
        payload = {
            "chunk_rows": DOCUMENT_CHUNK_ROWS,
            "buckets": buckets,
            "cases": args.cases,
            "resolved_paths": dict(caches),
        }
        summary = "\n".join(
            [
                "# Long-token supply of named tokenized caches",
                "",
                f"cases: `{args.cases}`",
                "",
                _markdown_table_cells(buckets, thresholds),
            ]
        )
        write_outputs(args.output_prefix, "caches", payload, summary)
        print(summary)
        return

    paths = json.loads(StoragePath(args.cases).read_text())
    sources = {
        key.split("/", 1)[1]: prefix_join(args.prefix, value)
        for key, value in paths.items()
        if key.startswith("tokenize.marin/")
    }
    if args.sources:
        wanted = {name.strip() for name in args.sources.split(",") if name.strip()}
        sources = {name: path for name, path in sources.items() if name in wanted}
    payload = source_stats(
        sources,
        thresholds=thresholds,
        shards_per_source=args.shards_per_source,
        max_documents_per_shard=args.documents_per_shard,
    )
    ranked = sorted(
        (
            (row["estimated_tokens_above"][max(thresholds)], name)
            for name, row in payload.items()
            if row.get("status") == "sampled"
        ),
        reverse=True,
    )
    summary = "\n".join(
        [
            "# Per-source long-token supply (sampled)",
            "",
            f"sampled {args.shards_per_source} shards x up to {args.documents_per_shard} documents per source; "
            "totals scale each source's sampled distribution by its shard count.",
            "",
            _markdown_table_sources(payload, thresholds, category_of),
            "",
            f"sources measured: {len(payload)}; "
            f"sources with over-{max(thresholds) // 1024}k supply: {len([r for r in ranked if r[0] > 0])}",
        ]
    )
    write_outputs(args.output_prefix, "sources", payload, summary)
    print(summary)


if __name__ == "__main__":
    main()
