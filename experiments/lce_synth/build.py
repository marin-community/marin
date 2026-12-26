# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Shard builder: deterministic seeds in, verified samples and a manifest out.

One shard is one chunk of one ``(family, length bucket)`` cell. A production cell
carries tens of thousands of samples, so it is split into chunks that are built,
written and verified independently; the sample seed depends on the *cell-wide*
index, so chunk boundaries never change the text a rerun produces. Every sample's
seed is derived from the cell key and its index, so a rerun reproduces the same
text and answer on any machine. The sample id hashes the plan manifest alone; run
metadata such as the timestamp is added afterwards, so ids are stable across
reruns.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import random
import subprocess
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from rigging.filesystem.storage_path import StoragePath, prefix_join

from experiments.lce_synth import vocab
from experiments.lce_synth.decon import DeconIndex
from experiments.lce_synth.families import build_sample
from experiments.lce_synth.families.base import POSITION_BANDS, FamilyContext
from experiments.lce_synth.plan import SamplePlan, messages_from
from experiments.lce_synth.text import HFTokenCounter, flatten_turns
from experiments.lce_synth.verify import rank_correlation, verify_sample

logger = logging.getLogger(__name__)

DEFAULT_SEED = 20261219
# ~1000 samples per family. The 1M bucket carries fewer samples per family because
# it costs 20x a 32k sample; the band is still represented.
BUCKET_PLAN: tuple[tuple[int, int], ...] = (
    (32_768, 300),
    (65_536, 280),
    (131_072, 220),
    (262_144, 150),
    (1_048_576, 50),
)
LENGTH_TOLERANCE = 0.07
# A 32k doc_qa sample lands outside the band on roughly a quarter of attempts
# because its natural excerpts are ~2k tokens apiece. Ten attempts keeps the
# probability of a cell failing on sampling noise negligible (0.25^10 ≈ 1e-6) at
# no meaningful cost: retries only happen for the samples that miss.
MAX_ATTEMPTS = 10
PREVIEW_COUNT = 3
# Two samples count as the same record when the question and this answer prefix match.
DUPLICATE_ANSWER_PREFIX = 96

# Component C of the LCE mix: 30B tokens at the family weights chosen in the
# LCE mix proposal (marin-logbooks#162, component C), split across that
# curriculum's four length bands. These are policy, not measurement: change them
# only with a recorded decision.
FAMILY_WEIGHTS: dict[str, float] = {
    "instance_recall": 0.40,
    "state_tracking": 0.15,
    "aggregation": 0.15,
    "doc_qa": 0.15,
    "structure_queries": 0.15,
}
BAND_TOKENS: tuple[tuple[int, float], ...] = (
    (32_768, 5.0e9),
    (65_536, 9.0e9),
    (131_072, 10.0e9),
    (262_144, 6.0e9),
)
# Counts come from the target length because the assembler fills each sample to
# its target and the band tolerance absorbs the drift. A 1% headroom delivers at
# least the planned token total; the component is consumed at a fixed token
# budget, so a small overshoot is wasted supply, not a defect.
PLAN_HEADROOM = 1.01
# Tokens of rendered text per written chunk. Small enough that a worker's rows and
# parquet table fit in a few hundred MB, large enough to amortize a parquet file.
CHUNK_TOKENS = 32_000_000
STATS_SUFFIX = ".stats.json"


def bucket_label(target_tokens: int) -> str:
    """The short length label used in paths, names and manifests, e.g. ``65536 -> "64k"``."""
    return f"{target_tokens // 1024}k"


def cell_name(family: str, target_tokens: int) -> str:
    """The ``family-bucket`` label a cell, its chunks and its directory share."""
    return f"{family}-{bucket_label(target_tokens)}"


@dataclass(frozen=True)
class ShardTask:
    """One chunk of a ``(family, target length)`` cell: what a worker builds and writes."""

    family: str
    target_tokens: int
    count: int
    seed: int = DEFAULT_SEED
    index_offset: int = 0
    chunk: int = 0

    @property
    def name(self) -> str:
        return cell_name(self.family, self.target_tokens)

    @property
    def chunk_name(self) -> str:
        return f"{self.name}-{self.chunk:03d}"


@dataclass(frozen=True)
class CellPlan:
    """The planned work for one ``(family, length band)`` cell of component C."""

    family: str
    target_tokens: int
    count: int

    @property
    def name(self) -> str:
        return cell_name(self.family, self.target_tokens)

    @property
    def planned_tokens(self) -> int:
        return self.count * self.target_tokens


def component_plan(
    *,
    families: Sequence[str] | None = None,
    buckets: Sequence[int] | None = None,
    headroom: float = PLAN_HEADROOM,
) -> list[CellPlan]:
    """The component-C cells: family weights times band token budgets.

    The count for a cell is the band's token budget times the family's weight,
    divided by the target length, because every sample is assembled to its target.
    ``headroom`` covers the band tolerance's drift.
    """
    chosen = tuple(sorted(families or FAMILY_WEIGHTS))
    unknown = set(chosen) - set(FAMILY_WEIGHTS)
    if unknown:
        raise ValueError(f"no component-C weight for families {sorted(unknown)}")
    wanted = None if buckets is None else set(buckets)
    cells: list[CellPlan] = []
    for target_tokens, band_tokens in BAND_TOKENS:
        if wanted is not None and target_tokens not in wanted:
            continue
        for family in chosen:
            planned = band_tokens * FAMILY_WEIGHTS[family] * headroom
            cells.append(CellPlan(family=family, target_tokens=target_tokens, count=math.ceil(planned / target_tokens)))
    return cells


def chunk_tasks(cell: CellPlan, *, chunk_tokens: int = CHUNK_TOKENS, seed: int = DEFAULT_SEED) -> list[ShardTask]:
    """Split a cell into chunk tasks whose sample indexes tile the whole cell."""
    if chunk_tokens <= 0:
        raise ValueError("chunk_tokens must be positive")
    per_chunk = max(1, chunk_tokens // cell.target_tokens)
    return [
        ShardTask(
            family=cell.family,
            target_tokens=cell.target_tokens,
            count=min(per_chunk, cell.count - offset),
            seed=seed,
            index_offset=offset,
            chunk=chunk,
        )
        for chunk, offset in enumerate(range(0, cell.count, per_chunk))
    ]


@dataclass(frozen=True)
class SampleRow:
    """One generated sample, in the parquet schema."""

    sample_id: str
    family: str
    subfamily: str
    split: str
    target_tokens: int
    actual_tokens: int
    answer_tokens: int
    n_turns: int
    messages: str
    answer: str
    question: str
    manifest: str
    haystack_provider: str
    generator_git_sha: str


@dataclass(frozen=True)
class TokenPercentiles:
    """Length distribution of a shard's rendered conversations."""

    total: int
    minimum: int
    p50: int
    p90: int
    maximum: int


@dataclass(frozen=True)
class AnswerPercentiles:
    """Length distribution of a shard's answers."""

    p50: int
    p90: int
    maximum: int


@dataclass(frozen=True)
class ShardStats:
    """What one chunk reports to the run summary."""

    chunk: str
    cell: str
    family: str
    target_tokens: int
    index_offset: int
    split: str
    samples: int
    tokens: TokenPercentiles
    answer_tokens: AnswerPercentiles
    subfamilies: dict[str, int]
    out_of_band_rejects: int
    duplicate_rejects: int
    answer_ordinal_histogram: dict[str, int]
    answer_position_band_histogram: dict[str, int]
    needle_length_ordinal_rank_correlation: float
    natural_pool_source: str
    decon_manifests: list[str]
    decon_hits: int
    decon_hits_by_eval: dict[str, int]
    vocab_version: str


@dataclass
class ShardResult:
    """Rows plus the evidence the run summary needs."""

    task: ShardTask
    split: str
    rows: list[SampleRow] = field(default_factory=list)
    stats: ShardStats | None = None


def generator_git_sha() -> str:
    """The commit of the tree the job bundled; ``unknown`` for a bare checkout.

    An Iris task workspace is a bundle without git metadata, so ``git rev-parse``
    exits non-zero there; a host without git raises ``FileNotFoundError``.
    """
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10, check=True
        ).stdout.strip()
    except (FileNotFoundError, subprocess.CalledProcessError) as exc:
        logger.warning("recording generator_git_sha as unknown: %s", exc)
        return "unknown"


def sample_seed(task: ShardTask, *, split: str, index: int, attempt: int) -> int:
    payload = f"{task.seed}|{task.family}|{task.target_tokens}|{split}|{index}|{attempt}"
    return int.from_bytes(hashlib.sha256(payload.encode()).digest()[:8], "big") % (2**63)


def sample_id(manifest: dict[str, Any]) -> str:
    canonical = json.dumps(manifest, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()[:32]


def _encode_sample(counter: HFTokenCounter, plan: SamplePlan) -> np.ndarray:
    return np.asarray(counter.encode(flatten_turns(plan.turns)), dtype=np.int32)


def _decon_hits(checker: DeconIndex | None, token_ids: np.ndarray, *, task: ShardTask, index: int) -> dict[str, int]:
    """Hits per eval manifest, or a hard failure: a hit in generator text is a leak."""
    hits = checker.check_ids(token_ids) if checker is not None else {}
    if any(hits.values()):
        raise AssertionError(
            f"{task.name}: generated sample {index} matches an eval shingle: {hits}. "
            "This is a template or vocabulary leak, not a sampling artifact."
        )
    return hits


@dataclass
class ShardTally:
    """What the builder rejected and the per-family diagnostics the summary reports."""

    seen: set[tuple[str, str]] = field(default_factory=set)
    out_of_band: int = 0
    duplicate_rejects: int = 0
    answer_ordinals: list[int] = field(default_factory=list)
    needle_lengths: list[tuple[int, int]] = field(default_factory=list)
    band_of_answer: list[int] = field(default_factory=list)
    decon_hits: dict[str, int] = field(default_factory=dict)

    def record(self, plan: SamplePlan, hits: dict[str, int]) -> None:
        self.seen.add(duplicate_key(plan.question, plan.answer))
        self.needle_lengths.extend((needle.ordinal, len(needle.span)) for needle in plan.needles)
        for name, count in hits.items():
            self.decon_hits[name] = self.decon_hits.get(name, 0) + count
        self._record_answer_position(plan)

    def _record_answer_position(self, plan: SamplePlan) -> None:
        """Ordinal and position-band evidence; only instance recall numbers its instances."""
        if plan.answer_ordinal is None:
            return
        ordinal = plan.answer_ordinal
        needle = plan.needles[ordinal - 1]
        self.answer_ordinals.append(ordinal)
        self.band_of_answer.append(
            min(POSITION_BANDS - 1, needle.turn_index * POSITION_BANDS // max(1, len(plan.turns)))
        )


def duplicate_key(question: str, answer: str) -> tuple[str, str]:
    """The ``(question, answer prefix)`` pair a shard refuses to repeat."""
    return (question, answer[:DUPLICATE_ANSWER_PREFIX])


def build_shard(
    task: ShardTask,
    *,
    ctx: FamilyContext,
    counter: HFTokenCounter,
    checker: DeconIndex | None,
    git_sha: str,
    generated_at: str,
) -> ShardResult:
    """Build and verify every sample in one shard."""
    low = int(task.target_tokens * (1 - LENGTH_TOLERANCE))
    high = int(task.target_tokens * (1 + LENGTH_TOLERANCE))
    result = ShardResult(task=task, split=ctx.split)
    tally = ShardTally()

    for local_index in range(task.count):
        for attempt in range(MAX_ATTEMPTS):
            index = task.index_offset + local_index
            seed = sample_seed(task, split=ctx.split, index=index, attempt=attempt)
            plan = build_sample(
                family=task.family,
                ctx=ctx,
                rng=random.Random(seed),
                target_tokens=task.target_tokens,
                seed=seed,
            )
            token_ids = _encode_sample(counter, plan)
            if not low <= token_ids.size <= high:
                tally.out_of_band += 1
                continue
            verification = verify_sample(plan, counter)
            if duplicate_key(plan.question, plan.answer) in tally.seen:
                tally.duplicate_rejects += 1
                continue
            hits = _decon_hits(checker, token_ids, task=task, index=index)
            result.rows.append(_row(plan, token_ids.size, verification.answer_tokens, hits, git_sha, generated_at))
            tally.record(plan, hits)
            break
        else:
            raise RuntimeError(f"{task.chunk_name}: sample {index} failed to land in band after {MAX_ATTEMPTS} attempts")

    result.stats = _stats(
        task,
        result.rows,
        tally,
        ctx=ctx,
        checker=checker,
    )
    return result


def _row(
    plan: SamplePlan,
    actual_tokens: int,
    answer_tokens: int,
    decon_hits: dict[str, int],
    git_sha: str,
    generated_at: str,
) -> SampleRow:
    manifest = plan.manifest()
    identifier = sample_id(manifest)
    manifest.update(
        {
            "actual_tokens": actual_tokens,
            "answer_tokens": answer_tokens,
            "n_turns": len(plan.turns),
            "decontam": {"eval_shingle_hits": decon_hits or {}},
            "source_vocab_version": vocab.VOCAB_VERSION,
            "generator_git_sha": git_sha,
            "generated_at": generated_at,
        }
    )
    return SampleRow(
        sample_id=identifier,
        family=plan.family,
        subfamily=plan.subfamily,
        split=plan.split,
        target_tokens=plan.target_tokens,
        actual_tokens=actual_tokens,
        answer_tokens=answer_tokens,
        n_turns=len(plan.turns),
        messages=json.dumps(messages_from(plan.turns)),
        answer=plan.answer,
        question=plan.question,
        manifest=json.dumps(manifest),
        haystack_provider=plan.haystack.provider,
        generator_git_sha=git_sha,
    )


def _stats(
    task: ShardTask,
    rows: list[SampleRow],
    tally: ShardTally,
    *,
    ctx: FamilyContext,
    checker: DeconIndex | None,
) -> ShardStats:
    tokens = np.asarray([row.actual_tokens for row in rows], dtype=np.int64)
    answers = np.asarray([row.answer_tokens for row in rows], dtype=np.int64)
    subfamilies: dict[str, int] = {}
    for row in rows:
        subfamilies[row.subfamily] = subfamilies.get(row.subfamily, 0) + 1
    ordinal_histogram: dict[int, int] = {}
    for ordinal in tally.answer_ordinals:
        ordinal_histogram[ordinal] = ordinal_histogram.get(ordinal, 0) + 1
    band_histogram: dict[int, int] = {}
    for band in tally.band_of_answer:
        band_histogram[band] = band_histogram.get(band, 0) + 1
    if tally.needle_lengths:
        correlation = rank_correlation(
            [float(ordinal) for ordinal, _ in tally.needle_lengths],
            [float(length) for _, length in tally.needle_lengths],
        )
    else:
        correlation = 0.0
    return ShardStats(
        chunk=task.chunk_name,
        cell=task.name,
        family=task.family,
        target_tokens=task.target_tokens,
        index_offset=task.index_offset,
        split=ctx.split,
        samples=len(rows),
        tokens=TokenPercentiles(
            total=int(tokens.sum()),
            minimum=int(tokens.min()) if rows else 0,
            p50=int(np.percentile(tokens, 50)) if rows else 0,
            p90=int(np.percentile(tokens, 90)) if rows else 0,
            maximum=int(tokens.max()) if rows else 0,
        ),
        answer_tokens=AnswerPercentiles(
            p50=int(np.percentile(answers, 50)) if rows else 0,
            p90=int(np.percentile(answers, 90)) if rows else 0,
            maximum=int(answers.max()) if rows else 0,
        ),
        subfamilies=subfamilies,
        out_of_band_rejects=tally.out_of_band,
        duplicate_rejects=tally.duplicate_rejects,
        answer_ordinal_histogram={str(key): value for key, value in sorted(ordinal_histogram.items())},
        answer_position_band_histogram={str(key): value for key, value in sorted(band_histogram.items())},
        needle_length_ordinal_rank_correlation=correlation,
        natural_pool_source="" if ctx.natural is None else ctx.natural.source,
        decon_manifests=checker.names if checker is not None else [],
        decon_hits=int(sum(tally.decon_hits.values())),
        decon_hits_by_eval=tally.decon_hits,
        vocab_version=vocab.VOCAB_VERSION,
    )


def shard_directory(output_prefix: str, task: ShardTask) -> str:
    """The cell directory a chunk writes into."""
    return prefix_join(output_prefix, f"data/{task.family}/{bucket_label(task.target_tokens)}")


def shard_path(output_prefix: str, task: ShardTask, split: str) -> str:
    return prefix_join(shard_directory(output_prefix, task), f"{split}-{task.chunk_name}.parquet")


def stats_path(output_prefix: str, task: ShardTask, split: str) -> str:
    """The commit marker for a chunk: written only after its parquet is complete."""
    return prefix_join(shard_directory(output_prefix, task), f"{split}-{task.chunk_name}{STATS_SUFFIX}")


def write_shard(result: ShardResult, output_prefix: str, *, preview: str) -> str:
    """Write one chunk's parquet, then its stats sidecar, under ``data/<family>/<bucket>/``."""
    task = result.task
    if result.stats is None:
        raise RuntimeError(f"shard {task.chunk_name} produced no statistics")
    target = shard_path(output_prefix, task, result.split)
    table = pa.Table.from_pylist([asdict(row) for row in result.rows])
    with StoragePath(target).open("wb") as handle:
        pq.write_table(table, handle, compression="zstd")
    StoragePath(stats_path(output_prefix, task, result.split)).write_text(
        json.dumps(
            {"stats": asdict(result.stats), "preview": preview, "file": target},
            indent=2,
            sort_keys=True,
        )
    )
    return target


@dataclass(frozen=True)
class StoredChunk:
    """A finished chunk read back from its stats sidecar."""

    stats: ShardStats
    preview: str
    file: str


def load_chunk(output_prefix: str, task: ShardTask, split: str) -> StoredChunk | None:
    """The stored stats, preview and parquet path for a finished chunk, if any."""
    marker = stats_path(output_prefix, task, split)
    if not StoragePath(marker).exists():
        return None
    stored = json.loads(StoragePath(marker).read_text())
    parquet = stored["file"]
    if not StoragePath(parquet).exists():
        return None
    return StoredChunk(stats=_stats_from_dict(stored["stats"]), preview=stored["preview"], file=parquet)


def _stats_from_dict(stored: dict[str, Any]) -> ShardStats:
    tokens = stored["tokens"]
    answers = stored["answer_tokens"]
    fields = dict(stored)
    fields["tokens"] = TokenPercentiles(**tokens)
    fields["answer_tokens"] = AnswerPercentiles(**answers)
    return ShardStats(**fields)


def preview_markdown(result: ShardResult, limit: int = PREVIEW_COUNT) -> str:
    """A few readable previews: question, answer, and where the needle sits."""
    if not result.rows:
        return f"### {result.task.chunk_name}\n\n(no samples)\n"
    step = max(1, len(result.rows) // limit)
    lines = [f"### {result.task.chunk_name}", ""]
    for row in result.rows[::step][:limit]:
        manifest = json.loads(row.manifest)
        messages = json.loads(row.messages)
        first = messages[0]["content"][:240].replace("\n", " ")
        answer = row.answer.replace("\n", " ")
        if len(answer) > 320:
            answer = answer[:320] + " …"
        lines.extend(
            [
                f"- `{row.sample_id}` **{row.family}/{row.subfamily}** · {row.actual_tokens} tokens · "
                f"{row.n_turns} turns · answer {row.answer_tokens} tokens",
                f"  - opens: {first}",
                f"  - asks: {row.question[:300]}",
                f"  - answer: {answer}",
                f"  - needles: {len(manifest['needles'])}, knobs {manifest['knobs']}",
                "",
            ]
        )
    return "\n".join(lines)


def summary_json(stats: Sequence[ShardStats], *, extra: dict[str, Any] | None = None) -> str:
    return json.dumps({"chunks": [asdict(entry) for entry in stats], **(extra or {})}, indent=2, sort_keys=True)


@dataclass(frozen=True)
class ChunkRecord:
    """One written chunk, as its cell manifest lists it."""

    file: str
    chunk: str
    index_offset: int
    samples: int
    tokens: int
    answer_tokens_maximum: int
    decon_hits: int


@dataclass(frozen=True)
class CellManifest:
    """The durable manifest of one ``(family, length band)`` cell.

    Percentiles live in the run manifest, where they are computed exactly from the
    written columns; the cell manifest carries exact totals and the chunk list.
    """

    family: str
    target_tokens: int
    split: str
    planned_tokens: int
    samples: int
    tokens: int
    answer_tokens_maximum: int
    subfamilies: dict[str, int]
    out_of_band_rejects: int
    duplicate_rejects: int
    decon_manifests: list[str]
    decon_hits: int
    decon_hits_by_eval: dict[str, int]
    haystack_sources: list[str]
    generator_git_sha: str
    vocab_version: str
    chunks: list[ChunkRecord]

    @property
    def name(self) -> str:
        return cell_name(self.family, self.target_tokens)

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2, sort_keys=True)


def cell_manifests(
    stats: Sequence[ShardStats],
    files: dict[str, str],
    *,
    planned_tokens: dict[tuple[str, int], int],
    git_sha: str,
) -> list[CellManifest]:
    """Aggregate chunk statistics into one manifest per cell."""
    groups: dict[tuple[str, int], list[ShardStats]] = {}
    for entry in stats:
        groups.setdefault((entry.family, entry.target_tokens), []).append(entry)
    manifests: list[CellManifest] = []
    for (family, target_tokens), group in sorted(groups.items()):
        subfamilies: dict[str, int] = {}
        hits_by_eval: dict[str, int] = {}
        for entry in group:
            for name, count in entry.subfamilies.items():
                subfamilies[name] = subfamilies.get(name, 0) + count
            for name, count in entry.decon_hits_by_eval.items():
                hits_by_eval[name] = hits_by_eval.get(name, 0) + count
        manifests.append(
            CellManifest(
                family=family,
                target_tokens=target_tokens,
                split=group[0].split,
                planned_tokens=planned_tokens.get((family, target_tokens), 0),
                samples=sum(entry.samples for entry in group),
                tokens=sum(entry.tokens.total for entry in group),
                answer_tokens_maximum=max(entry.answer_tokens.maximum for entry in group),
                subfamilies=subfamilies,
                out_of_band_rejects=sum(entry.out_of_band_rejects for entry in group),
                duplicate_rejects=sum(entry.duplicate_rejects for entry in group),
                decon_manifests=group[0].decon_manifests,
                decon_hits=sum(entry.decon_hits for entry in group),
                decon_hits_by_eval=hits_by_eval,
                haystack_sources=sorted({entry.natural_pool_source for entry in group if entry.natural_pool_source}),
                generator_git_sha=git_sha,
                vocab_version=group[0].vocab_version,
                chunks=[
                    ChunkRecord(
                        file=files[entry.chunk],
                        chunk=entry.chunk,
                        index_offset=entry.index_offset,
                        samples=entry.samples,
                        tokens=entry.tokens.total,
                        answer_tokens_maximum=entry.answer_tokens.maximum,
                        decon_hits=entry.decon_hits,
                    )
                    for entry in sorted(group, key=lambda item: item.index_offset)
                ],
            )
        )
    return manifests


def write_text(output_prefix: str, relative: str, text: str) -> str:
    target = prefix_join(output_prefix, relative)
    StoragePath(target).write_text(text)
    return target
