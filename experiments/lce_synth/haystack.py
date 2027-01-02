# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Natural-document haystacks read from our own tokenized caches, in region.

The pool is built once by the CLI from a bounded prefix of a few shards and shared
with every worker, so a 1M-token sample copies text instead of re-reading
storage. Documents are decoded and re-split at paragraph boundaries; a paragraph
larger than an excerpt is broken at line, sentence, then character bounds, so no
excerpt grows without limit. Each excerpt keeps its document id for provenance.

Only two narrow things touch object storage here: listing one directory and
reading a bounded number of shards. All of it must run inside the job's region.
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

import numpy as np
import pyarrow.parquet as pq
from levanter.store.tree_store import TreeStore
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath, prefix_join

from experiments.lce_synth.decon import DeconIndex
from experiments.lce_synth.families.base import NaturalExcerpt, NaturalPool
from experiments.lce_synth.plan import GENERATED_HAYSTACK, NATURAL_PROVIDER
from experiments.lce_synth.text import HFTokenCounter, excerpt_chunks

HERO_DATA_PATHS = "experiments/datakit/hero_data_paths.json"
DEFAULT_MARIN_PREFIX = "s3://marin-us-east-02a/marin"
# Ranked by measured long-token supply (logbooks/162-lce-mix-natural).
DEFAULT_HAYSTACK_SOURCES = ("institutional_books", "sec-edgar", "ghalogs/public", "dolma4pdfs")
# The 256k band draws its haystack from Longmino's long buckets (the LCE mix
# proposal's addendum): at that length a sample should be built from documents
# that are themselves long, not from a book re-split at paragraph boundaries.
LONGMINO_MARIN_VERSION = "2026.12.19"
LONGMINO_LONG_BUCKETS = ("256k-512k", "512k-1M")
LONGMINO_MIN_TARGET_TOKENS = 262_144
EXCERPT_TARGET_TOKENS = 2_000
MIN_USABLE_EXCERPT_TOKENS = 200
DEFAULT_POOL_TOKENS = 3_000_000
# A production doc_qa cell needs billions of natural tokens; the pool is the
# reusable supply, so it is sized to keep excerpt reuse in the tens, not hundreds.
PRODUCTION_POOL_TOKENS = 40_000_000
MAX_SHARDS_PER_SOURCE = 2
MAX_DOCUMENTS_PER_SHARD = 64
# The fields read from a Levanter cache shard; the exemplar fixes the record dtype.
DOCUMENT_EXEMPLAR = {"input_ids": np.zeros((0,), dtype=np.int32)}


def sources_for(target_tokens: int) -> tuple[str, ...]:
    """The haystack sources to read for a length band."""
    if target_tokens >= LONGMINO_MIN_TARGET_TOKENS:
        return tuple(f"dolma3_longmino_marin/{bucket}" for bucket in LONGMINO_LONG_BUCKETS)
    return DEFAULT_HAYSTACK_SOURCES


@dataclass(frozen=True)
class PoolReport:
    """What the pool builder found; ``generate`` logs it and records the chosen source."""

    provider: str
    source: str
    documents: int
    excerpts: int
    tokens: int
    dropped_contaminated: int = 0
    note: str = ""


def tokenized_source_dir(source: str, prefix: str) -> str | None:
    """Resolve a Datakit source name, or a Longmino bucket, to its shard directory."""
    if source.startswith("dolma3_longmino_marin/"):
        return prefix_join(prefix, f"{source}/{LONGMINO_MARIN_VERSION}")
    with open(HERO_DATA_PATHS) as handle:
        paths = json.load(handle)
    relative = paths.get(f"tokenize.marin/{source}")
    if relative is None:
        return None
    return prefix_join(prefix, relative)


def iter_documents(shard: str, *, max_documents: int) -> Iterator[tuple[str, np.ndarray]]:
    """Yield whole documents from one tokenized shard, in order.

    Datakit sources are single parquet files with ``id``/``input_ids`` columns;
    Longmino is a Marin tokenizer cache whose shards are Levanter tree stores. One
    document is held at a time: Longmino documents run to hundreds of thousands of
    tokens, so accumulating a shard's documents would cost GBs.
    """
    if shard.endswith(".parquet"):
        yield from _iter_parquet_documents(shard, max_documents=max_documents)
    else:
        yield from _iter_cache_documents(shard, max_documents=max_documents)


def _iter_parquet_documents(shard: str, *, max_documents: int) -> Iterator[tuple[str, np.ndarray]]:
    """Rows are chunks of a document keyed by ``id``; consecutive rows share an id."""
    current_id: str | None = None
    parts: list[np.ndarray] = []
    emitted = 0
    with StoragePath(shard).open("rb") as handle:
        parquet = pq.ParquetFile(handle)
        for batch in parquet.iter_batches(batch_size=256, columns=["id", "input_ids"]):
            ids = batch.column("id").to_pylist()
            token_lists = batch.column("input_ids").to_pylist()
            for document_id, token_ids in zip(ids, token_lists, strict=True):
                if document_id != current_id:
                    if current_id is not None and parts:
                        yield current_id, np.concatenate(parts)
                        emitted += 1
                        if emitted >= max_documents:
                            return
                    current_id = document_id
                    parts = []
                if token_ids:
                    parts.append(np.asarray(token_ids, dtype=np.int32))
    if current_id is not None and parts:
        yield current_id, np.concatenate(parts)


def _iter_cache_documents(shard: str, *, max_documents: int) -> Iterator[tuple[str, np.ndarray]]:
    """One Levanter tree-store shard; each record is a whole document."""
    store = TreeStore.open(dict(DOCUMENT_EXEMPLAR), shard, mode="r")
    name = StoragePath(shard).name
    for index in range(min(max_documents, len(store))):
        ids = np.asarray(store[index]["input_ids"], dtype=np.int32)
        if ids.size:
            yield f"{name}:{index}", ids


@dataclass(frozen=True)
class SourceShards:
    """The tokenized shard files chosen for one haystack source."""

    name: str
    shards: list[str]


def _source_shards(source: str, prefix: str, *, max_shards: int) -> tuple[SourceShards | None, str]:
    """The shards to read for ``source``, or a note saying why there are none."""
    directory = tokenized_source_dir(source, prefix)
    if directory is None:
        return None, f"{source}: not in hero_data_paths"
    if not StoragePath(directory).exists():
        return None, f"{source}: missing {directory}"
    for pattern in ("train/*.parquet", "train/part-*", "*/*.parquet", "*.parquet"):
        shards = sorted(str(path) for path in StoragePath(prefix_join(directory, pattern)).glob())
        if shards:
            return SourceShards(name=source, shards=shards[:max_shards]), ""
    return None, f"{source}: no shards under {directory}"


def _excerpts_from_shards(
    selected: SourceShards,
    *,
    counter: HFTokenCounter,
    checker: DeconIndex | None,
    budget_tokens: int,
    max_documents_per_shard: int,
) -> tuple[list[NaturalExcerpt], PoolReport]:
    """Decode, chunk and decon-filter whole documents until the token budget is met."""
    excerpts: list[NaturalExcerpt] = []
    tokens = 0
    documents = 0
    dropped = 0
    for shard in selected.shards:
        for document_id, token_ids in iter_documents(shard, max_documents=max_documents_per_shard):
            documents += 1
            if len(token_ids) < MIN_USABLE_EXCERPT_TOKENS:
                continue
            text = counter.decode(token_ids)  # type: ignore[attr-defined]
            for chunk in excerpt_chunks(text, target_tokens=EXCERPT_TARGET_TOKENS, counter=counter):
                excerpt_tokens = counter.count(chunk)
                if excerpt_tokens < MIN_USABLE_EXCERPT_TOKENS:
                    continue
                if checker is not None and any(checker.check_ids(np.asarray(counter.encode(chunk))).values()):
                    dropped += 1
                    continue
                excerpts.append(
                    NaturalExcerpt(doc_id=f"{selected.name}:{document_id}", text=chunk, tokens=excerpt_tokens)
                )
                tokens += excerpt_tokens
                if tokens >= budget_tokens:
                    break
            if tokens >= budget_tokens:
                break
        if tokens >= budget_tokens:
            break
    return excerpts, PoolReport(
        provider=NATURAL_PROVIDER,
        source=selected.name,
        documents=documents,
        excerpts=len(excerpts),
        tokens=tokens,
        dropped_contaminated=dropped,
    )


def load_natural_pool(
    counter: HFTokenCounter,
    *,
    prefix: str = DEFAULT_MARIN_PREFIX,
    sources: Sequence[str] = DEFAULT_HAYSTACK_SOURCES,
    budget_tokens: int = DEFAULT_POOL_TOKENS,
    checker: DeconIndex | None = None,
    max_shards_per_source: int = MAX_SHARDS_PER_SOURCE,
    max_documents_per_shard: int = MAX_DOCUMENTS_PER_SHARD,
) -> tuple[NaturalPool | None, PoolReport]:
    """Build a natural-excerpt pool from the first source that yields text.

    With a ``checker``, an excerpt that matches an eval shingle is dropped here
    rather than failing the build later: natural text is never a label, so the
    right response to overlap is to exclude that excerpt, not the sample.
    """
    configure_coreweave_s3()
    notes: list[str] = []
    for source in sources:
        selected, note = _source_shards(source, prefix, max_shards=max_shards_per_source)
        if selected is None:
            notes.append(note)
            continue
        excerpts, report = _excerpts_from_shards(
            selected,
            counter=counter,
            checker=checker,
            budget_tokens=budget_tokens,
            max_documents_per_shard=max_documents_per_shard,
        )
        if excerpts:
            return NaturalPool(excerpts, source), dataclasses.replace(report, note="; ".join(notes))
        notes.append(f"{source}: decoded no usable paragraphs")
    return None, PoolReport(
        provider=GENERATED_HAYSTACK.provider,
        source=GENERATED_HAYSTACK.source,
        documents=0,
        excerpts=0,
        tokens=0,
        note="; ".join(notes) or "no haystack source requested",
    )
