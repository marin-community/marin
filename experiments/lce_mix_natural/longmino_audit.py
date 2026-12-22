# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Count documents and tokens directly in raw Longmino shards and compare with the tokenized caches.

The caches under ``dolma3_longmino_marin`` hold fewer documents and tokens than the dataset card
advertises for the same length buckets. This script establishes which side is wrong: it streams a
sample of raw ``.jsonl.zst`` shards per bucket, counts documents, empty texts, token counts with the
same tokenizer the build used, and the rows the tokenize stage would emit, then scales the sample by
the bucket's shard count. The scaled totals are printed beside the measured cache totals.
"""

from __future__ import annotations

import argparse
import json
import zstandard
from dataclasses import dataclass, field

import numpy as np
from levanter.tokenizers import TokenizerBackend, load_tokenizer
from marin.processing.tokenize._core import CHUNK_INDEX_FIELD, MAX_TOKENS_PER_RECORD
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath, prefix_join

BUCKETS = ("64k-128k", "128k-256k", "256k-512k", "512k-1M", "1M+")
BUCKET_SUFFIX = {"64k-128k": "2e16", "128k-256k": "2e17", "256k-512k": "2e18", "512k-1M": "2e19", "1M+": "2e20"}
# Dataset-card totals for the same five buckets (allenai/dolma3_longmino_pool README, 639B pool).
CARD_TOKENS = {"64k-128k": 96.0e9, "128k-256k": 60.8e9, "256k-512k": 35.1e9, "512k-1M": 21.5e9, "1M+": 26.9e9}
CARD_DOCS = {"64k-128k": 1_050_000, "128k-256k": 342_000, "256k-512k": 97_100, "512k-1M": 30_200, "1M+": 12_200}
TOKENIZER = "marin-community/marin-tokenizer"
RAW_ROOT = "s3://marin-us-east-02a/marin/dolma3_longmino_pool/data"


@dataclass
class FileAudit:
    path: str
    documents: int = 0
    blank_lines: int = 0
    parse_errors: int = 0
    empty_text: int = 0
    unique_ids: int = 0
    tokens: int = 0
    rows: int = 0
    max_document_tokens: int = 0
    text_chars: int = 0
    keys: list[str] = field(default_factory=list)


def _sample(paths: list[str], count: int) -> list[str]:
    if len(paths) <= count:
        return paths
    if count == 1:
        return [paths[0]]
    step = (len(paths) - 1) / (count - 1)
    return [paths[round(index * step)] for index in range(count)]


def _iter_lines(path: str, chunk_bytes: int = 1 << 23):
    """Yield decoded lines from a possibly multi-frame zstd file, reading in large chunks."""
    pending = b""
    with StoragePath(path).open("rb") as raw:
        reader = zstandard.ZstdDecompressor().stream_reader(raw, read_across_frames=True)
        while True:
            block = reader.read(chunk_bytes)
            if not block:
                break
            pending += block
            lines = pending.split(b"\n")
            pending = lines.pop()
            for line in lines:
                yield line
    if pending:
        yield pending


def audit_file(path: str, tokenizer) -> FileAudit:
    """Stream one raw shard, counting documents, text, tokens, and tokenize-stage rows."""
    audit = FileAudit(path=path)
    seen_ids: set[str] = set()
    for raw_line in _iter_lines(path):
        line = raw_line.strip()
        if not line:
            audit.blank_lines += 1
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            audit.parse_errors += 1
            continue
        if not audit.keys:
            audit.keys = sorted(record)[:12]
        text = record.get("text") or ""
        audit.documents += 1
        identifier = str(record.get("id", audit.documents))
        seen_ids.add(identifier)
        if not text.strip():
            audit.empty_text += 1
            continue
        tokens = len(tokenizer.encode(text))
        audit.tokens += tokens
        audit.text_chars += len(text)
        audit.max_document_tokens = max(audit.max_document_tokens, tokens)
        audit.rows += max(1, -(-tokens // MAX_TOKENS_PER_RECORD))
    audit.unique_ids = len(seen_ids)
    return audit


def audit_bucket(bucket: str, files: int, tokenizer) -> dict:
    directory = f"{RAW_ROOT}/*-{BUCKET_SUFFIX[bucket]}"
    paths = sorted(str(path) for path in StoragePath(f"{directory}/*.jsonl.zst").glob())
    picked = _sample(paths, files)
    audits = [audit_file(path, tokenizer) for path in picked]
    totals = {
        "shards": len(paths),
        "sampled_shards": len(audits),
        "documents": sum(a.documents for a in audits),
        "unique_ids": sum(a.unique_ids for a in audits),
        "empty_text": sum(a.empty_text for a in audits),
        "parse_errors": sum(a.parse_errors for a in audits),
        "blank_lines": sum(a.blank_lines for a in audits),
        "tokens": sum(a.tokens for a in audits),
        "rows": sum(a.rows for a in audits),
        "text_chars": sum(a.text_chars for a in audits),
        "max_document_tokens": max((a.max_document_tokens for a in audits), default=0),
        "keys": audits[0].keys if audits else [],
    }
    scale = totals["shards"] / max(1, totals["sampled_shards"])
    totals["scale"] = scale
    totals["est_documents"] = totals["documents"] * scale
    totals["est_tokens"] = totals["tokens"] * scale
    totals["est_empty_text"] = totals["empty_text"] * scale
    totals["est_parse_errors"] = totals["parse_errors"] * scale
    totals["per_file_documents"] = audits
    return totals


def count_bucket_exact(bucket: str) -> dict:
    """Count every document in a bucket's raw shards, no sampling and no tokenization."""
    paths = sorted(str(path) for path in StoragePath(f"{RAW_ROOT}/*-{BUCKET_SUFFIX[bucket]}/*.jsonl.zst").glob())
    documents = 0
    blank = 0
    parse_errors = 0
    empty_text = 0
    for path in paths:
        for raw_line in _iter_lines(path):
            line = raw_line.strip()
            if not line:
                blank += 1
                continue
            documents += 1
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                parse_errors += 1
                continue
            if not (record.get("text") or "").strip():
                empty_text += 1
    return {
        "shards": len(paths),
        "documents": documents,
        "blank_lines": blank,
        "parse_errors": parse_errors,
        "empty_text": empty_text,
        "card_documents": CARD_DOCS[bucket],
        "raw_to_card_documents": documents / CARD_DOCS[bucket],
    }


def _run_exact(args) -> None:
    """Exact document counts for whole buckets, compared with the complete cache counts."""
    caches = {}
    if StoragePath(args.cache_stats).exists():
        payload = json.loads(StoragePath(args.cache_stats).read_text())
        caches = {
            name: {"documents": row["num_documents"], "tokens": row["total_tokens"]}
            for name, row in payload.get("buckets", {}).items()
        }
    buckets = args.bucket or ["512k-1M", "1M+"]
    report = {"mode": "exact", "buckets": {}}
    lines = [
        "# Exact raw document count",
        "",
        "| bucket | shards | raw documents | cache documents | cache/raw | card documents | raw/card | empty text | parse errors |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for bucket in buckets:
        result = count_bucket_exact(bucket)
        cache_docs = caches.get(bucket, {}).get("documents", 0)
        result["cache_documents"] = cache_docs
        result["cache_to_raw"] = (cache_docs / result["documents"]) if result["documents"] else float("nan")
        report["buckets"][bucket] = result
        lines.append(
            f"| {bucket} | {result['shards']} | {result['documents']:,} | {cache_docs:,} | "
            f"{result['cache_to_raw']:.4f} | {result['card_documents']:,} | "
            f"{result['raw_to_card_documents']:.3f} | {result['empty_text']:,} | {result['parse_errors']:,} |"
        )
    summary = "\n".join(lines)
    StoragePath(args.output_prefix).mkdirs()
    StoragePath(prefix_join(args.output_prefix, "exact_counts.json")).write_text(
        json.dumps(report, indent=2, default=str)
    )
    StoragePath(prefix_join(args.output_prefix, "EXACT.md")).write_text(summary)
    print(summary)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bucket", action="append", default=None, help="repeatable; defaults to all five")
    parser.add_argument("--files", type=int, default=3)
    parser.add_argument("--exact", action="store_true", help="count every document in the named buckets")
    parser.add_argument("--output-prefix", default="s3://marin-us-east-02a/marin/lcemix/inventory/2026.12.19/raw_audit")
    parser.add_argument("--cache-stats", default="s3://marin-us-east-02a/marin/lcemix/inventory/2026.12.19/caches/caches.json")
    args = parser.parse_args()
    configure_coreweave_s3()

    if args.exact:
        _run_exact(args)
        return

    tokenizer = load_tokenizer(TOKENIZER, backend=TokenizerBackend.HF)

    caches = {}
    if StoragePath(args.cache_stats).exists():
        payload = json.loads(StoragePath(args.cache_stats).read_text())
        caches = {
            name: {"documents": row["num_documents"], "tokens": row["total_tokens"]}
            for name, row in payload.get("buckets", {}).items()
        }

    buckets = args.bucket or list(BUCKETS)
    report = {"tokenizer": TOKENIZER, "max_tokens_per_record": MAX_TOKENS_PER_RECORD, "buckets": {}}
    lines = [
        "# Raw Longmino shard audit",
        "",
        "| bucket | shards | sampled | raw docs/file | est. docs | cache docs | cache/raw | card docs | raw/card |"
        " est. tokens | cache tokens | cache/raw | card tokens | raw/card | empty | parse errors |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for bucket in buckets:
        result = audit_bucket(bucket, args.files, tokenizer)
        cache = caches.get(bucket, {})
        doc_ratio = (cache.get("documents", 0) / result["est_documents"]) if result["est_documents"] else float("nan")
        token_ratio = (cache.get("tokens", 0) / result["est_tokens"]) if result["est_tokens"] else float("nan")
        card_docs = CARD_DOCS[bucket]
        card_tokens = CARD_TOKENS[bucket]
        result["cache"] = cache
        result["cache_to_raw_documents"] = doc_ratio
        result["cache_to_raw_tokens"] = token_ratio
        result["card_documents"] = card_docs
        result["card_tokens"] = card_tokens
        result["raw_to_card_documents"] = result["est_documents"] / card_docs
        result["raw_to_card_tokens"] = result["est_tokens"] / card_tokens
        report["buckets"][bucket] = result
        lines.append(
            f"| {bucket} | {result['shards']} | {result['sampled_shards']} | "
            f"{result['documents'] / max(1, result['sampled_shards']):.1f} | {result['est_documents']:,.0f} | "
            f"{cache.get('documents', 0):,} | {doc_ratio:.3f} | {card_docs:,} | "
            f"{result['raw_to_card_documents']:.3f} | {result['est_tokens']:,.0f} | "
            f"{cache.get('tokens', 0):,} | {token_ratio:.3f} | {card_tokens:,.0f} | "
            f"{result['raw_to_card_tokens']:.3f} | {result['empty_text']:,} | {result['parse_errors']:,} |"
        )
    summary = "\n".join(lines)
    StoragePath(args.output_prefix).mkdirs()
    StoragePath(prefix_join(args.output_prefix, "raw_audit.json")).write_text(json.dumps(report, indent=2, default=str))
    StoragePath(prefix_join(args.output_prefix, "SUMMARY.md")).write_text(summary)
    print(summary)


if __name__ == "__main__":
    main()
