# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The run manifest of a finished component: parity, distributions and audits.

Aggregation reads only what the shards already wrote -- the per-cell manifests and
five columns of every chunk -- and produces ``SUMMARY.json`` plus its Markdown
rendering at the prefix root. The mix lane polls ``SUMMARY.json`` as the
completion marker, so this is the one file a consumer needs to find.

Nothing here generates data. The checks are hard failures: a cell whose chunks do
not tile its index range, whose recorded token total disagrees with its columns, a
duplicate sample id, or any surviving decontamination hit fails the aggregate.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import logging
from collections.abc import Sequence
from dataclasses import asdict, dataclass

import numpy as np
import pyarrow.parquet as pq
from rigging.filesystem.storage_path import StoragePath, prefix_join

from experiments.lce_synth import build
from experiments.lce_synth.text import MARIN_TOKENIZER

logger = logging.getLogger(__name__)

RUN_MANIFEST = "SUMMARY.json"
SUMMARY_MARKDOWN = "SUMMARY.md"
CELL_MANIFEST = "manifest.json"


@dataclass(frozen=True)
class CellMeasurements:
    """Exact length and answer distributions, and duplicate counts, per cell."""

    actual_tokens: dict[str, np.ndarray]
    answer_tokens: dict[str, np.ndarray]
    duplicates: dict[str, int]
    duplicate_ids: int


def scan_columns(cells: Sequence[build.CellManifest]) -> CellMeasurements:
    """Read only the columns aggregation needs: lengths, answers and duplicate keys."""
    actual: dict[str, list[np.ndarray]] = {}
    answers: dict[str, list[np.ndarray]] = {}
    seen_conversations: dict[str, set[bytes]] = {}
    duplicates: dict[str, int] = {}
    seen_ids: set[str] = set()
    duplicate_ids = 0
    for cell in cells:
        for chunk in cell.chunks:
            with StoragePath(chunk.file).open("rb") as handle:
                table = pq.read_table(
                    handle, columns=["sample_id", "question", "answer", "actual_tokens", "answer_tokens"]
                )
            actual.setdefault(cell.name, []).append(np.asarray(table["actual_tokens"], dtype=np.int64))
            answers.setdefault(cell.name, []).append(np.asarray(table["answer_tokens"], dtype=np.int64))
            seen = seen_conversations.setdefault(cell.name, set())
            for sample_id, question, answer in zip(
                table["sample_id"].to_pylist(), table["question"].to_pylist(), table["answer"].to_pylist(), strict=True
            ):
                if sample_id in seen_ids:
                    duplicate_ids += 1
                seen_ids.add(sample_id)
                digest = hashlib.blake2b(
                    "\x00".join(build.duplicate_key(question, answer)).encode(), digest_size=16
                ).digest()
                if digest in seen:
                    duplicates[cell.name] = duplicates.get(cell.name, 0) + 1
                seen.add(digest)
    return CellMeasurements(
        actual_tokens={name: np.concatenate(parts) for name, parts in actual.items()},
        answer_tokens={name: np.concatenate(parts) for name, parts in answers.items()},
        duplicates=duplicates,
        duplicate_ids=duplicate_ids,
    )


def assert_chunks_tile(cells: Sequence[build.CellManifest]) -> None:
    """A cell's chunks must cover its sample indexes once, in order."""
    for cell in cells:
        covered = 0
        for chunk in cell.chunks:
            if chunk.index_offset != covered:
                raise RuntimeError(
                    f"{cell.name}: chunk {chunk.chunk} starts at {chunk.index_offset}, expected {covered}"
                )
            covered += chunk.samples
        if covered != cell.samples:
            raise RuntimeError(f"{cell.name}: chunks cover {covered} samples, manifest says {cell.samples}")


@dataclass(frozen=True)
class CellSummary:
    """One cell in the run manifest, with exact distributions.

    The fields are flat on purpose: ``SUMMARY.json`` is a published artifact the
    mix lane reads, so its keys do not change when the internal cell manifest does.
    """

    family: str
    target_tokens: int
    samples: int
    tokens: int
    planned_tokens: int
    tokens_p50: int
    tokens_p90: int
    tokens_maximum: int
    answer_p50: int
    answer_p90: int
    answer_maximum: int
    chunks: int
    files: list[str]
    decon_hits: int
    duplicate_conversations: int
    haystack_sources: list[str]
    generator_git_sha: str

    @property
    def name(self) -> str:
        return build.cell_name(self.family, self.target_tokens)


@dataclass(frozen=True)
class RunManifest:
    """The durable record of a component build: every cell, and the parity totals."""

    prefix: str
    tokenizer: str
    vocab_version: str
    generator_git_sha: str
    decon_manifests: list[str]
    aggregate_generated_at: str
    duplicate_sample_ids: int
    cells: list[CellSummary]

    @property
    def duplicate_conversations(self) -> int:
        return sum(cell.duplicate_conversations for cell in self.cells)

    @property
    def samples(self) -> int:
        return sum(cell.samples for cell in self.cells)

    @property
    def tokens(self) -> int:
        return sum(cell.tokens for cell in self.cells)

    @property
    def planned_tokens(self) -> int:
        return sum(cell.planned_tokens for cell in self.cells)

    def to_json(self) -> str:
        return json.dumps(
            {
                "prefix": self.prefix,
                "tokenizer": self.tokenizer,
                "vocab_version": self.vocab_version,
                "generator_git_sha": self.generator_git_sha,
                "decon_manifests": self.decon_manifests,
                "aggregate_generated_at": self.aggregate_generated_at,
                "duplicate_conversations": self.duplicate_conversations,
                "duplicate_sample_ids": self.duplicate_sample_ids,
                "samples": self.samples,
                "tokens": self.tokens,
                "planned_tokens": self.planned_tokens,
                "cells": [{"name": cell.name, **asdict(cell)} for cell in self.cells],
            },
            indent=2,
            sort_keys=True,
        )

    def to_markdown(self) -> str:
        lines = [
            f"# component run at {self.prefix}",
            "",
            f"{self.samples} samples · {self.tokens:,} tokens · planned {self.planned_tokens:,} "
            f"({self.tokens / max(1, self.planned_tokens):.3f} parity) · generator {self.generator_git_sha}",
            f"decon manifests: {', '.join(self.decon_manifests)}",
            f"duplicate conversations (question + answer prefix): {self.duplicate_conversations} · "
            f"duplicate sample ids: {self.duplicate_sample_ids}",
            "",
            "| cell | samples | tokens | mean | p50 | p90 | max | answer p50 | answer p90 "
            "| answer max | decon | dup | chunks |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
        for cell in sorted(self.cells, key=lambda item: (item.target_tokens, item.family)):
            mean = cell.tokens // max(1, cell.samples)
            lines.append(
                f"| {cell.name} | {cell.samples} | {cell.tokens:,} | {mean:,} | {cell.tokens_p50:,} "
                f"| {cell.tokens_p90:,} | {cell.tokens_maximum:,} | {cell.answer_p50} | {cell.answer_p90} "
                f"| {cell.answer_maximum} | {cell.decon_hits} | {cell.duplicate_conversations} | {cell.chunks} |"
            )
        return "\n".join(lines) + "\n"


def run_aggregate(prefix: str) -> RunManifest:
    """Assemble, write and return the run manifest for the component at ``prefix``."""
    cells = load_cells(prefix)
    if not cells:
        raise RuntimeError(f"no cell manifests under {prefix_join(prefix, 'cells')}")
    measurements = scan_columns(cells)
    assert_chunks_tile(cells)
    manifest = _run_manifest(prefix, cells, measurements)
    build.write_text(prefix, RUN_MANIFEST, manifest.to_json())
    build.write_text(prefix, SUMMARY_MARKDOWN, manifest.to_markdown())
    logger.info("wrote %s and %s under %s", RUN_MANIFEST, SUMMARY_MARKDOWN, prefix)
    return manifest


def load_cells(prefix: str) -> list[build.CellManifest]:
    """Every per-cell manifest written under ``prefix/cells``, sorted by path."""
    cells: list[build.CellManifest] = []
    pattern = prefix_join(prefix, f"cells/*/*/{CELL_MANIFEST}")
    for path in sorted(str(item) for item in StoragePath(pattern).glob()):
        stored = json.loads(StoragePath(path).read_text())
        stored["chunks"] = [build.ChunkRecord(**chunk) for chunk in stored["chunks"]]
        cells.append(build.CellManifest(**stored))
    return cells


def _run_manifest(prefix: str, cells: Sequence[build.CellManifest], measurements: CellMeasurements) -> RunManifest:
    summaries = []
    for cell in sorted(cells, key=lambda item: (item.target_tokens, item.family)):
        tokens = measurements.actual_tokens[cell.name]
        answers = measurements.answer_tokens[cell.name]
        if int(tokens.sum()) != cell.tokens:
            raise RuntimeError(
                f"{cell.name}: written columns sum to {int(tokens.sum())} tokens, manifest says {cell.tokens}"
            )
        summaries.append(
            CellSummary(
                family=cell.family,
                target_tokens=cell.target_tokens,
                samples=cell.samples,
                tokens=cell.tokens,
                planned_tokens=cell.planned_tokens,
                chunks=len(cell.chunks),
                files=[chunk.file for chunk in cell.chunks],
                decon_hits=cell.decon_hits,
                haystack_sources=cell.haystack_sources,
                generator_git_sha=cell.generator_git_sha,
                tokens_p50=int(np.percentile(tokens, 50)),
                tokens_p90=int(np.percentile(tokens, 90)),
                tokens_maximum=int(tokens.max()),
                answer_p50=int(np.percentile(answers, 50)),
                answer_p90=int(np.percentile(answers, 90)),
                answer_maximum=int(answers.max()),
                duplicate_conversations=measurements.duplicates.get(cell.name, 0),
            )
        )
    if measurements.duplicate_ids:
        raise RuntimeError(f"{measurements.duplicate_ids} duplicate sample ids in the written parquet files")
    hits = sum(cell.decon_hits for cell in cells)
    if hits:
        raise RuntimeError(f"{hits} decontamination hits in a finished component")
    return RunManifest(
        prefix=prefix,
        tokenizer=MARIN_TOKENIZER,
        vocab_version=cells[0].vocab_version,
        generator_git_sha=cells[0].generator_git_sha,
        decon_manifests=cells[0].decon_manifests,
        aggregate_generated_at=dt.datetime.now(dt.UTC).isoformat(),
        duplicate_sample_ids=measurements.duplicate_ids,
        cells=summaries,
    )
