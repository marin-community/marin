# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Shard builder: deterministic seeds in, verified samples and a manifest out.

One shard is one ``(family, length bucket)`` cell. Every sample's seed is derived
from the shard key and its index, so a rerun reproduces the same text and answer
on any machine. The sample id hashes the plan manifest alone; run metadata such as
the timestamp is added afterwards, so ids are stable across reruns.
"""

from __future__ import annotations

import hashlib
import json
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
from experiments.lce_synth.decon import DeconChecker
from experiments.lce_synth.families import build_sample
from experiments.lce_synth.families.base import POSITION_BANDS, FamilyContext
from experiments.lce_synth.plan import SamplePlan, messages_from
from experiments.lce_synth.text import HFTokenCounter, flatten_turns
from experiments.lce_synth.verify import rank_correlation, verify_sample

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
MAX_ATTEMPTS = 4
PREVIEW_COUNT = 3


@dataclass(frozen=True)
class ShardTask:
    """One ``(family, target length)`` cell of the smoke."""

    family: str
    target_tokens: int
    count: int
    seed: int = DEFAULT_SEED

    @property
    def name(self) -> str:
        return f"{self.family}-{self.target_tokens // 1024}k"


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
    """What one shard reports to the run summary."""

    shard: str
    family: str
    target_tokens: int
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
    haystack_provider: str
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
    except (FileNotFoundError, subprocess.CalledProcessError):
        return "unknown"


def sample_seed(task: ShardTask, *, split: str, index: int, attempt: int) -> int:
    payload = f"{task.seed}|{task.family}|{task.target_tokens}|{split}|{index}|{attempt}"
    return int.from_bytes(hashlib.sha256(payload.encode()).digest()[:8], "big") % (2**63)


def sample_id(manifest: dict[str, Any]) -> str:
    canonical = json.dumps(manifest, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()[:32]


def build_shard(
    task: ShardTask,
    *,
    ctx: FamilyContext,
    counter: HFTokenCounter,
    checker: DeconChecker | None,
    git_sha: str,
    generated_at: str,
) -> ShardResult:
    """Build and verify every sample in one shard."""
    low = int(task.target_tokens * (1 - LENGTH_TOLERANCE))
    high = int(task.target_tokens * (1 + LENGTH_TOLERANCE))
    seen: set[tuple[str, str]] = set()
    result = ShardResult(task=task, split=ctx.split)
    out_of_band = 0
    duplicate_rejects = 0
    answer_ordinals: list[int] = []
    needle_lengths: list[tuple[int, int]] = []
    band_of_answer: list[int] = []
    decon_hits_total: dict[str, int] = {}

    for index in range(task.count):
        for attempt in range(MAX_ATTEMPTS):
            seed = sample_seed(task, split=ctx.split, index=index, attempt=attempt)
            rng = random.Random(seed)
            plan = build_sample(
                family=task.family,
                ctx=ctx,
                rng=rng,
                target_tokens=task.target_tokens,
                seed=seed,
            )
            text = flatten_turns(plan.turns)
            token_ids = np.asarray(counter.encode(text), dtype=np.int32)
            if not low <= token_ids.size <= high:
                out_of_band += 1
                continue
            verification = verify_sample(plan, counter, token_ids=token_ids)
            signature = (plan.question, plan.answer[:96])
            if signature in seen:
                duplicate_rejects += 1
                continue
            hits = checker.check_ids(token_ids) if checker is not None else {}
            for name, count in hits.items():
                decon_hits_total[name] = decon_hits_total.get(name, 0) + count
            if any(hits.values()):
                raise AssertionError(
                    f"{task.name}: generated sample {index} matches an eval shingle: {hits}. "
                    "This is a template or vocabulary leak, not a sampling artifact."
                )
            seen.add(signature)
            result.rows.append(_row(plan, token_ids.size, verification.answer_tokens, hits, git_sha, generated_at))
            if "answer_ordinal" in plan.derivation and task.family == "instance_recall":
                answer_ordinals.append(int(plan.derivation["answer_ordinal"]))
            for needle in plan.needles:
                needle_lengths.append((needle.ordinal, len(needle.span)))
            if plan.needles and task.family == "instance_recall" and "answer_ordinal" in plan.derivation:
                answer_needle = plan.needles[int(plan.derivation["answer_ordinal"]) - 1]
                band = min(POSITION_BANDS - 1, answer_needle.turn_index * POSITION_BANDS // max(1, len(plan.turns)))
                band_of_answer.append(band)
            break
        else:
            raise RuntimeError(f"{task.name}: sample {index} failed to land in band after {MAX_ATTEMPTS} attempts")

    result.stats = _stats(
        task,
        result.rows,
        out_of_band=out_of_band,
        duplicate_rejects=duplicate_rejects,
        answer_ordinals=answer_ordinals,
        needle_lengths=needle_lengths,
        band_of_answer=band_of_answer,
        ctx=ctx,
        checker=checker,
        decon_hits_total=decon_hits_total,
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
            "quotable_turn_indices": [index for index, turn in enumerate(plan.turns) if turn.quotable],
            "decontam": {"eval_shingle_hits": decon_hits or {}, "minhash_max_jaccard": 0.0},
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
        haystack_provider=str(plan.haystack.get("provider", "generated")),
        generator_git_sha=git_sha,
    )


def _stats(
    task: ShardTask,
    rows: list[SampleRow],
    *,
    out_of_band: int,
    duplicate_rejects: int,
    answer_ordinals: list[int],
    needle_lengths: list[tuple[int, int]],
    band_of_answer: list[int],
    ctx: FamilyContext,
    checker: DeconChecker | None,
    decon_hits_total: dict[str, int],
) -> ShardStats:
    tokens = np.asarray([row.actual_tokens for row in rows], dtype=np.int64)
    answers = np.asarray([row.answer_tokens for row in rows], dtype=np.int64)
    subfamilies: dict[str, int] = {}
    for row in rows:
        subfamilies[row.subfamily] = subfamilies.get(row.subfamily, 0) + 1
    ordinal_histogram: dict[int, int] = {}
    for ordinal in answer_ordinals:
        ordinal_histogram[ordinal] = ordinal_histogram.get(ordinal, 0) + 1
    band_histogram: dict[int, int] = {}
    for band in band_of_answer:
        band_histogram[band] = band_histogram.get(band, 0) + 1
    if needle_lengths:
        correlation = rank_correlation(
            [float(ordinal) for ordinal, _ in needle_lengths],
            [float(length) for _, length in needle_lengths],
        )
    else:
        correlation = 0.0
    return ShardStats(
        shard=task.name,
        family=task.family,
        target_tokens=task.target_tokens,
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
        out_of_band_rejects=out_of_band,
        duplicate_rejects=duplicate_rejects,
        answer_ordinal_histogram={str(key): value for key, value in sorted(ordinal_histogram.items())},
        answer_position_band_histogram={str(key): value for key, value in sorted(band_histogram.items())},
        needle_length_ordinal_rank_correlation=correlation,
        haystack_provider=ctx.natural.source if ctx.natural is not None else "generated",
        decon_manifests=checker.names if checker is not None else [],
        decon_hits=int(sum(decon_hits_total.values())),
        decon_hits_by_eval=decon_hits_total,
        vocab_version=vocab.VOCAB_VERSION,
    )


def write_shard(result: ShardResult, output_prefix: str) -> str:
    """Write the shard's parquet under ``<prefix>/data/<family>/<bucket>/``."""
    task = result.task
    directory = prefix_join(output_prefix, f"data/{task.family}/{task.target_tokens // 1024}k")
    target = prefix_join(directory, f"{result.split}-{task.name}.parquet")
    table = pa.Table.from_pylist([asdict(row) for row in result.rows])
    with StoragePath(target).open("wb") as handle:
        pq.write_table(table, handle, compression="zstd")
    return target


def preview_markdown(result: ShardResult, limit: int = PREVIEW_COUNT) -> str:
    """A few readable previews: question, answer, and where the needle sits."""
    if not result.rows:
        return f"### {result.task.name}\n\n(no samples)\n"
    step = max(1, len(result.rows) // limit)
    lines = [f"### {result.task.name}", ""]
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
    return json.dumps({"shards": [asdict(entry) for entry in stats], **(extra or {})}, indent=2, sort_keys=True)


def write_text(output_prefix: str, relative: str, text: str) -> str:
    target = prefix_join(output_prefix, relative)
    StoragePath(target).write_text(text)
    return target
