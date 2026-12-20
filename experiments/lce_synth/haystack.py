# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Natural-document haystacks read from our own tokenized caches, in region.

The pool is built once per worker from a bounded prefix of a few shards and then
shared across samples, so a 1M-token sample copies text instead of re-reading
storage. Documents are decoded and re-split at paragraph boundaries; nothing is
cut mid-sentence, and each excerpt keeps its document id for provenance.

Only two narrow things touch object storage here: listing one directory and
reading a bounded number of shards. All of it must run inside the job's region.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pyarrow.parquet as pq
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath, prefix_join

from experiments.lce_synth.decon import DeconChecker
from experiments.lce_synth.families.base import NaturalExcerpt, NaturalPool
from experiments.lce_synth.text import HFTokenCounter, excerpt_chunks

HERO_DATA_PATHS = "experiments/datakit/hero_data_paths.json"
DEFAULT_MARIN_PREFIX = "s3://marin-us-east-02a/marin"
# Ranked by measured long-token supply (logbooks/162-lce-mix-natural).
DEFAULT_HAYSTACK_SOURCES = ("institutional_books", "sec-edgar", "ghalogs/public", "dolma4pdfs")
EXCERPT_TARGET_TOKENS = 2_000
MIN_USABLE_EXCERPT_TOKENS = 200
DEFAULT_POOL_TOKENS = 3_000_000
MAX_SHARDS_PER_SOURCE = 2
MAX_DOCUMENTS_PER_SHARD = 64


@dataclass(frozen=True)
class PoolReport:
    """What the pool builder found, recorded in the run summary."""

    provider: str
    source: str
    documents: int
    excerpts: int
    tokens: int
    dropped_contaminated: int = 0
    note: str = ""


def tokenized_source_dir(source: str, prefix: str) -> str | None:
    """Resolve a Datakit source name to its tokenized shard directory."""
    with open(HERO_DATA_PATHS) as handle:
        paths = json.load(handle)
    relative = paths.get(f"tokenize.marin/{source}")
    if relative is None:
        return None
    return prefix_join(prefix, relative)


def _read_documents(shard: str) -> list[tuple[str, list[int]]]:
    """Read whole documents from one tokenized shard, in order.

    Rows are chunks of a document keyed by ``id``; consecutive rows share an id.
    """
    documents: list[tuple[str, list[int]]] = []
    current_id: str | None = None
    current_ids: list[int] = []
    with StoragePath(shard).open("rb") as handle:
        parquet = pq.ParquetFile(handle)
        for batch in parquet.iter_batches(batch_size=512, columns=["id", "input_ids"]):
            ids = batch.column("id").to_pylist()
            token_lists = batch.column("input_ids").to_pylist()
            for document_id, token_ids in zip(ids, token_lists, strict=True):
                if document_id != current_id:
                    if current_id is not None:
                        documents.append((current_id, current_ids))
                    current_id = document_id
                    current_ids = []
                current_ids.extend(token_ids)
                if len(documents) >= MAX_DOCUMENTS_PER_SHARD:
                    return documents
    if current_id is not None:
        documents.append((current_id, current_ids))
    return documents


def load_natural_pool(
    counter: HFTokenCounter,
    *,
    prefix: str = DEFAULT_MARIN_PREFIX,
    sources: Sequence[str] = DEFAULT_HAYSTACK_SOURCES,
    budget_tokens: int = DEFAULT_POOL_TOKENS,
    checker: DeconChecker | None = None,
) -> tuple[NaturalPool | None, PoolReport]:
    """Build a natural-excerpt pool from the first source that yields text.

    With a ``checker``, an excerpt that matches an eval shingle is dropped here
    rather than failing the build later: natural text is never a label, so the
    right response to overlap is to exclude that excerpt, not the sample.
    """
    configure_coreweave_s3()
    notes: list[str] = []
    for source in sources:
        directory = tokenized_source_dir(source, prefix)
        if directory is None:
            notes.append(f"{source}: not in hero_data_paths")
            continue
        if not StoragePath(directory).exists():
            notes.append(f"{source}: missing {directory}")
            continue
        shards: list[str] = []
        for pattern in ("train/*.parquet", "*/*.parquet", "*.parquet"):
            shards = sorted(str(path) for path in StoragePath(prefix_join(directory, pattern)).glob())
            if shards:
                break
        if not shards:
            notes.append(f"{source}: no shards under {directory}")
            continue
        excerpts: list[NaturalExcerpt] = []
        tokens = 0
        documents = 0
        dropped = 0
        for shard in shards[:MAX_SHARDS_PER_SOURCE]:
            for document_id, token_ids in _read_documents(shard):
                documents += 1
                if len(token_ids) < MIN_USABLE_EXCERPT_TOKENS:
                    continue
                text = counter.decode(np.asarray(token_ids, dtype=np.int32))  # type: ignore[attr-defined]
                for chunk in excerpt_chunks(text, target_tokens=EXCERPT_TARGET_TOKENS, counter=counter):
                    excerpt_tokens = counter.count(chunk)
                    if excerpt_tokens < MIN_USABLE_EXCERPT_TOKENS:
                        continue
                    if checker is not None and any(checker.check_ids(np.asarray(counter.encode(chunk))).values()):
                        dropped += 1
                        continue
                    excerpts.append(NaturalExcerpt(doc_id=f"{source}:{document_id}", text=chunk, tokens=excerpt_tokens))
                    tokens += excerpt_tokens
                if tokens >= budget_tokens:
                    break
            if tokens >= budget_tokens:
                break
        if excerpts:
            report = PoolReport(
                provider="natural",
                source=source,
                documents=documents,
                excerpts=len(excerpts),
                tokens=tokens,
                dropped_contaminated=dropped,
                note="; ".join(notes),
            )
            return NaturalPool(excerpts, source), report
        notes.append(f"{source}: decoded no usable paragraphs")
    report = PoolReport(
        provider="generated",
        source="field-report grammar",
        documents=0,
        excerpts=0,
        tokens=0,
        note="; ".join(notes) or "no haystack source requested",
    )
    return None, report
