# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Entry point for the in-region synthetic-generation jobs.

    python -m experiments.lce_synth decon --prefix <s3 prefix>
    python -m experiments.lce_synth generate --plan component-c --prefix <s3 prefix> --buckets 262144 ...
    python -m experiments.lce_synth aggregate --prefix <s3 prefix>
    python -m experiments.lce_synth report --prefix <s3 prefix>

All of them are meant to run inside an Iris task on ``cw-us-east-02a``, where
object storage, the Hugging Face token and the tokenizer are reachable and nothing
crosses the workstation. ``generate`` prints its summary and previews to stdout,
and ``aggregate``/``report`` read the stored outputs, so a run can be inspected
from the job log without downloading data.

A production component is built as one job per length band: each job writes the
cells for its band, so two jobs never write the same file and ``aggregate`` can
assemble the run manifest from the per-cell manifests.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import logging
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field

import numpy as np
import pyarrow.parquet as pq
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath, prefix_join
from rigging.log_setup import configure_logging

from experiments.lce_synth import build, decon, eval_corpora, haystack, vocab
from experiments.lce_synth.families import FAMILIES
from experiments.lce_synth.families.base import NaturalPool
from experiments.lce_synth.plan import GENERATED_HAYSTACK
from experiments.lce_synth.text import MARIN_TOKENIZER, HFTokenCounter
from experiments.lce_synth.worker import GenerateConfig, ShardReport, run_shard, worker_init

logger = logging.getLogger(__name__)

REMOTE_SCHEME = "s3://"
SUMMARY_JSON = "summary.json"
SUMMARY_MARKDOWN = "SUMMARY.md"
PREVIEWS_MARKDOWN = "PREVIEWS.md"
# The run manifest lives at the prefix root under the name the mix lane polls.
RUN_MANIFEST = "SUMMARY.json"
CELL_MANIFEST = "manifest.json"
PLAN_SMOKE = "smoke"
PLAN_COMPONENT_C = "component-c"


def _configure_storage(prefix: str) -> None:
    """Wire the in-region object store when ``prefix`` is remote."""
    if prefix.startswith(REMOTE_SCHEME):
        configure_coreweave_s3()


def run_decon(args: argparse.Namespace) -> None:
    """Freeze one 13-gram manifest per eval under ``prefix``/decon."""
    _configure_storage(args.prefix)
    counter = HFTokenCounter(MARIN_TOKENIZER)
    manifests_prefix = prefix_join(args.prefix, "decon")
    metas = []
    for name, corpus in eval_corpora.EVAL_CORPORA.items():
        if args.evals and name not in args.evals:
            continue
        logger.info("hashing %s at %s", name, corpus.revision)
        meta = decon.build_manifest(
            name=corpus.name,
            revision=corpus.revision,
            texts=corpus.loader(),
            output_prefix=manifests_prefix,
            counter=counter,
            note=corpus.note,
            sample_mod=1 if name == "ruler" else decon.SAMPLE_MOD,
        )
        metas.append(meta)
        logger.info("manifest %s: %s grams from %s documents", meta.name, meta.grams, meta.documents)
    print(json.dumps({"manifests": [json.loads(meta.to_json()) for meta in metas]}, indent=2))
    print(f"manifests written under {manifests_prefix}")


def _smoke_buckets(args: argparse.Namespace) -> tuple[tuple[int, int], ...]:
    """The ``(target tokens, sample count)`` cells an ad-hoc/smoke run builds."""
    if args.buckets:
        default_counts = dict(build.BUCKET_PLAN)
        buckets = tuple((int(tokens), default_counts.get(int(tokens), 100)) for tokens in args.buckets)
    else:
        buckets = build.BUCKET_PLAN
    if args.samples_per_family is not None:
        per_bucket = _distribute(args.samples_per_family, [tokens for tokens, _ in buckets])
        return tuple((tokens, per_bucket[index]) for index, (tokens, _) in enumerate(buckets))
    if args.scale != 1.0:
        return tuple((tokens, max(1, round(count * args.scale))) for tokens, count in buckets)
    return tuple(buckets)


@dataclass(frozen=True)
class PlannedRun:
    """The chunk tasks one invocation builds, plus the plan it came from."""

    tasks: list[build.ShardTask]
    planned_tokens: dict[tuple[str, int], int] = field(default_factory=dict)
    cells: int = 0


def _planned_run(args: argparse.Namespace, families: Sequence[str]) -> PlannedRun:
    """Resolve the plan into chunk tasks and per-cell planned tokens."""
    if args.plan == PLAN_COMPONENT_C:
        if args.samples_per_family is not None or args.scale != 1.0:
            raise ValueError("--samples-per-family and --scale are smoke-run options")
        cells = build.component_plan(families=families, buckets=args.buckets)
        tasks = [
            task for cell in cells for task in build.chunk_tasks(cell, chunk_tokens=args.chunk_tokens, seed=args.seed)
        ]
        planned = {(cell.family, cell.target_tokens): cell.planned_tokens for cell in cells}
        return PlannedRun(tasks=tasks, planned_tokens=planned, cells=len(cells))

    if args.samples_per_family is not None and args.scale != 1.0:
        raise ValueError("--scale and --samples-per-family are alternatives")
    tasks: list[build.ShardTask] = []
    planned: dict[tuple[str, int], int] = {}
    for family in families:
        for tokens, count in _smoke_buckets(args):
            cell = build.CellPlan(family=family, target_tokens=tokens, count=count)
            tasks.extend(build.chunk_tasks(cell, chunk_tokens=args.chunk_tokens, seed=args.seed))
            planned[(family, tokens)] = cell.planned_tokens
    return PlannedRun(tasks=tasks, planned_tokens=planned, cells=len(planned))


def _run_name(args: argparse.Namespace, tasks: Sequence[build.ShardTask]) -> str:
    if args.run_name:
        return args.run_name
    if args.plan == PLAN_SMOKE:
        return "smoke"
    targets = sorted({task.target_tokens for task in tasks})
    if len(targets) != 1:
        raise ValueError("a component-c job spans one length band; pass --run-name for a multi-band run")
    return f"band-{build.bucket_label(targets[0])}"


def _load_checker(args: argparse.Namespace, decon_prefix: str) -> decon.DeconChecker | None:
    if args.no_decon:
        return None
    checker = decon.DeconChecker.load(decon_prefix, list(eval_corpora.EVAL_CORPORA))
    if not checker.names:
        raise RuntimeError(f"no decon manifests under {decon_prefix}; run the decon subcommand first")
    return checker


def _haystack_sources(args: argparse.Namespace, tasks: Sequence[build.ShardTask]) -> tuple[str, ...]:
    """Longmino for the 256k band, books below it; one job spans one band."""
    if args.haystack_sources:
        return tuple(args.haystack_sources)
    targets = {task.target_tokens for task in tasks}
    if len(targets) != 1:
        return haystack.DEFAULT_HAYSTACK_SOURCES
    return haystack.sources_for(next(iter(targets)))


def _load_natural(
    args: argparse.Namespace,
    checker: decon.DeconChecker | None,
    tasks: Sequence[build.ShardTask],
) -> tuple[NaturalPool | None, str]:
    if args.no_natural:
        return None, ""
    counter = HFTokenCounter(MARIN_TOKENIZER)
    budget = args.haystack_budget_tokens
    if budget is None:
        budget = haystack.PRODUCTION_POOL_TOKENS if args.plan == PLAN_COMPONENT_C else haystack.DEFAULT_POOL_TOKENS
    shards = args.haystack_shards
    if shards is None:
        shards = 8 if args.plan == PLAN_COMPONENT_C else haystack.MAX_SHARDS_PER_SOURCE
    pool, report = haystack.load_natural_pool(
        counter,
        prefix=args.marin_prefix,
        sources=_haystack_sources(args, tasks),
        budget_tokens=budget,
        checker=checker,
        max_shards_per_source=shards,
    )
    logger.info("haystack: %s", report)
    return pool, "" if pool is None else pool.source


def _run_shards(
    tasks: Sequence[build.ShardTask], prefix: str, workers: int, config: GenerateConfig
) -> list[ShardReport]:
    with ProcessPoolExecutor(max_workers=workers, initializer=worker_init, initargs=(config,)) as pool:
        return list(pool.map(run_shard, tasks, [prefix] * len(tasks)))


@dataclass
class Completed:
    """What a job has from disk or from this run, keyed by chunk."""

    stats: list[build.ShardStats] = field(default_factory=list)
    files: dict[str, str] = field(default_factory=dict)
    previews: list[str] = field(default_factory=list)
    resumed: int = 0


def _collect_stored(prefix: str, tasks: Sequence[build.ShardTask], split: str) -> Completed:
    """Load the chunks a previous attempt already finished."""
    done = Completed()
    for task in tasks:
        stored = build.load_stats(prefix, task, split)
        if stored is None:
            continue
        done.stats.append(stored.stats)
        done.files[stored.stats.chunk] = stored.file
        done.previews.append(stored.preview)
        done.resumed += 1
    return done


def run_generate(args: argparse.Namespace) -> None:
    """Generate every requested chunk and write the job's summary."""
    prefix = args.prefix
    _configure_storage(prefix)
    families = args.families or sorted(FAMILIES)
    run = _planned_run(args, families)
    if not run.tasks:
        raise RuntimeError("the plan selected no cells")
    run_name = _run_name(args, run.tasks)
    decon_prefix = args.decon_prefix or prefix_join(prefix, "decon")
    checker = _load_checker(args, decon_prefix)
    natural, natural_source = _load_natural(args, checker, run.tasks)
    git_sha = args.git_sha or build.generator_git_sha()

    config = GenerateConfig(
        split=args.split,
        natural=natural,
        decon_prefix=None if checker is None else decon_prefix,
        eval_names=list(eval_corpora.EVAL_CORPORA),
        git_sha=git_sha,
    )
    completed = _collect_stored(prefix, run.tasks, args.split) if args.resume else Completed()
    pending = [task for task in run.tasks if task.chunk_name not in completed.files]
    logger.info(
        "%s: %s cells, %s chunks (%s resumed), %s natural excerpts from %s",
        run_name,
        run.cells,
        len(run.tasks),
        completed.resumed,
        len(natural.excerpts) if natural is not None else 0,
        natural_source or GENERATED_HAYSTACK.provider,
    )
    results = _run_shards(pending, prefix, args.workers, config)
    for result in results:
        completed.stats.append(result.stats)
        completed.files[result.stats.chunk] = result.path
        completed.previews.append(result.preview)

    stats = sorted(completed.stats, key=lambda entry: entry.chunk)
    manifests = build.cell_manifests(
        stats,
        completed.files,
        planned_tokens=run.planned_tokens,
        git_sha=git_sha,
    )
    summary = build.summary_json(
        stats,
        extra=_run_metadata(
            args,
            prefix=prefix,
            run_name=run_name,
            run=run,
            git_sha=git_sha,
            natural_source=natural_source,
            decon_prefix=decon_prefix,
            resumed=completed.resumed,
            manifests=manifests,
        ),
    )
    run_prefix = _write_run_outputs(prefix, run_name, manifests, completed, summary)
    print(summary)
    print(render_summary_markdown(manifests))
    logger.info("wrote cell manifests, %s/%s and previews under %s", run_prefix, SUMMARY_JSON, prefix)


def _run_metadata(
    args: argparse.Namespace,
    *,
    prefix: str,
    run_name: str,
    run: PlannedRun,
    git_sha: str,
    natural_source: str,
    decon_prefix: str,
    resumed: int,
    manifests: Sequence[build.CellManifest],
) -> dict:
    """The job-level record: plan policy, provenance, and what this attempt did."""
    return {
        "version": prefix.rsplit("/", 1)[-1],
        "run_name": run_name,
        "plan": args.plan,
        "family_weights": build.FAMILY_WEIGHTS if args.plan == PLAN_COMPONENT_C else {},
        "band_tokens": dict(build.BAND_TOKENS) if args.plan == PLAN_COMPONENT_C else {},
        "chunk_tokens": args.chunk_tokens,
        "seed": args.seed,
        "generated_at": dt.datetime.now(dt.UTC).isoformat(),
        "tokenizer": MARIN_TOKENIZER,
        "vocab_version": vocab.VOCAB_VERSION,
        "generator_git_sha": git_sha,
        "haystack_source": natural_source or GENERATED_HAYSTACK.provider,
        "haystack_sources": list(_haystack_sources(args, run.tasks)),
        "decon_source_prefix": decon_prefix,
        "chunks_resumed": resumed,
        "cells": [manifest.name for manifest in manifests],
    }


def _write_run_outputs(
    prefix: str,
    run_name: str,
    manifests: Sequence[build.CellManifest],
    completed: Completed,
    summary: str,
) -> str:
    """Write each cell manifest and this job's summary, table and previews."""
    for manifest in manifests:
        build.write_text(
            prefix,
            f"cells/{manifest.family}/{build.bucket_label(manifest.target_tokens)}/{CELL_MANIFEST}",
            manifest.to_json(),
        )
    run_prefix = f"runs/{run_name}"
    build.write_text(prefix, f"{run_prefix}/{SUMMARY_JSON}", summary)
    build.write_text(prefix, f"{run_prefix}/{SUMMARY_MARKDOWN}", render_summary_markdown(manifests))
    build.write_text(
        prefix, f"{run_prefix}/{PREVIEWS_MARKDOWN}", "\n\n".join(_one_preview_per_cell(manifests, completed))
    )
    return run_prefix


def _one_preview_per_cell(manifests: Sequence[build.CellManifest], completed: Completed) -> list[str]:
    """Preview the first chunk of each cell, so a band job prints one block per cell."""
    first_chunk = {manifest.name: manifest.chunks[0].chunk for manifest in manifests if manifest.chunks}
    wanted = set(first_chunk.values())
    return [preview for preview in completed.previews if _preview_chunk(preview) in wanted]


def _preview_chunk(preview: str) -> str:
    header = preview.splitlines()[0].removeprefix("### ").strip() if preview else ""
    return header


def render_summary_markdown(manifests: Sequence[build.CellManifest]) -> str:
    lines = [
        "| cell | samples | total tokens | mean tokens | answer max | decon hits | chunks |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for manifest in manifests:
        mean = manifest.tokens // max(1, manifest.samples)
        lines.append(
            f"| {manifest.name} | {manifest.samples} | {manifest.tokens} | {mean} "
            f"| {manifest.answer_tokens_maximum} | {manifest.decon_hits} | {len(manifest.chunks)} |"
        )
    return "\n".join(lines) + "\n"


def _distribute(total: int, tokens: list[int]) -> list[int]:
    """Split ``total`` samples across buckets in inverse proportion to cost."""
    cost = [1 + value / tokens[0] for value in tokens]
    inverse = [1 / value for value in cost]
    weights = [value / sum(inverse) for value in inverse]
    counts = [max(1, round(total * weight)) for weight in weights]
    return counts


def run_aggregate(args: argparse.Namespace) -> None:
    """Assemble the run manifest from every cell manifest and the written columns."""
    _configure_storage(args.prefix)
    cells = _load_cells(args.prefix)
    if not cells:
        raise RuntimeError(f"no cell manifests under {prefix_join(args.prefix, 'cells')}")
    measurements = _scan_columns(cells)
    _assert_chunks_tile(cells)
    manifest = _run_manifest(args.prefix, cells, measurements)
    build.write_text(args.prefix, RUN_MANIFEST, manifest.to_json())
    build.write_text(args.prefix, SUMMARY_MARKDOWN, manifest.to_markdown())
    print(manifest.to_markdown())
    logger.info("wrote %s and %s under %s", RUN_MANIFEST, SUMMARY_MARKDOWN, args.prefix)


def _load_cells(prefix: str) -> list[build.CellManifest]:
    cells: list[build.CellManifest] = []
    pattern = prefix_join(prefix, f"cells/*/*/{CELL_MANIFEST}")
    for path in sorted(str(item) for item in StoragePath(pattern).glob()):
        stored = json.loads(StoragePath(path).read_text())
        stored["chunks"] = [build.ChunkRecord(**chunk) for chunk in stored["chunks"]]
        cells.append(build.CellManifest(**stored))
    return cells


@dataclass(frozen=True)
class CellMeasurements:
    """Exact length and answer distributions, and duplicate counts, per cell."""

    actual_tokens: dict[str, np.ndarray]
    answer_tokens: dict[str, np.ndarray]
    duplicates: dict[str, int]
    duplicate_ids: int


def _scan_columns(cells: Sequence[build.CellManifest]) -> CellMeasurements:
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
                    (question + "\x00" + answer[: build.DUPLICATE_ANSWER_PREFIX]).encode(), digest_size=16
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


def _assert_chunks_tile(cells: Sequence[build.CellManifest]) -> None:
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
    """One cell in the run manifest, with exact distributions."""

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
                "cells": [{"name": cell.name, **cell.__dict__} for cell in self.cells],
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
                tokens_p50=int(np.percentile(tokens, 50)),
                tokens_p90=int(np.percentile(tokens, 90)),
                tokens_maximum=int(tokens.max()),
                answer_p50=int(np.percentile(answers, 50)),
                answer_p90=int(np.percentile(answers, 90)),
                answer_maximum=int(answers.max()),
                chunks=len(cell.chunks),
                files=[chunk.file for chunk in cell.chunks],
                decon_hits=cell.decon_hits,
                duplicate_conversations=measurements.duplicates.get(cell.name, 0),
                haystack_sources=cell.haystack_sources,
                generator_git_sha=cell.generator_git_sha,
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


def run_report(args: argparse.Namespace) -> None:
    """Print the stored run manifest, so a finished run can be read from a job log."""
    _configure_storage(args.prefix)
    manifest = json.loads(StoragePath(prefix_join(args.prefix, RUN_MANIFEST)).read_text())
    print(
        f"{manifest['samples']} samples · {manifest['tokens']:,} tokens · "
        f"generator {manifest['generator_git_sha']} · tokenizer {manifest['tokenizer']}"
    )
    print("")
    print("| cell | samples | tokens | p50 | p90 | max | answer p90 | decon | chunks |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for cell in sorted(manifest["cells"], key=lambda item: (item["target_tokens"], item["family"])):
        print(
            f"| {cell['name']} | {cell['samples']} | {cell['tokens']:,} | {cell['tokens_p50']:,} "
            f"| {cell['tokens_p90']:,} | {cell['tokens_maximum']:,} | {cell['answer_p90']} "
            f"| {cell['decon_hits']} | {cell['chunks']} |"
        )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="LCE synthetic long-context generators")
    subparsers = parser.add_subparsers(dest="command", required=True)

    decon_parser = subparsers.add_parser("decon", help="freeze eval shingle manifests")
    decon_parser.add_argument("--prefix", required=True)
    decon_parser.add_argument("--evals", nargs="*", default=None)
    decon_parser.set_defaults(func=run_decon)

    generate_parser = subparsers.add_parser("generate", help="build and verify chunks")
    generate_parser.add_argument("--prefix", required=True)
    generate_parser.add_argument("--plan", choices=(PLAN_SMOKE, PLAN_COMPONENT_C), default=PLAN_SMOKE)
    generate_parser.add_argument("--run-name", default=None)
    generate_parser.add_argument("--families", nargs="*", default=None)
    generate_parser.add_argument("--buckets", nargs="*", type=int, default=None)
    generate_parser.add_argument("--samples-per-family", type=int, default=None)
    generate_parser.add_argument("--scale", type=float, default=1.0)
    generate_parser.add_argument("--chunk-tokens", type=int, default=build.CHUNK_TOKENS)
    generate_parser.add_argument("--split", default="train")
    generate_parser.add_argument("--seed", type=int, default=build.DEFAULT_SEED)
    generate_parser.add_argument("--workers", type=int, default=24)
    generate_parser.add_argument("--resume", action="store_true")
    generate_parser.add_argument("--git-sha", default=None)
    generate_parser.add_argument("--marin-prefix", default=haystack.DEFAULT_MARIN_PREFIX)
    generate_parser.add_argument("--haystack-budget-tokens", type=int, default=None)
    generate_parser.add_argument("--haystack-shards", type=int, default=None)
    generate_parser.add_argument("--haystack-sources", nargs="*", default=None)
    generate_parser.add_argument("--no-natural", action="store_true")
    generate_parser.add_argument("--no-decon", action="store_true")
    generate_parser.add_argument(
        "--decon-prefix",
        default=None,
        help="reuse frozen manifests from another run instead of <prefix>/decon",
    )
    generate_parser.set_defaults(func=run_generate)

    aggregate_parser = subparsers.add_parser("aggregate", help="assemble the run manifest from cell manifests")
    aggregate_parser.add_argument("--prefix", required=True)
    aggregate_parser.set_defaults(func=run_aggregate)

    report_parser = subparsers.add_parser("report", help="print a stored run manifest")
    report_parser.add_argument("--prefix", required=True)
    report_parser.set_defaults(func=run_report)

    args = parser.parse_args(argv)
    configure_logging(logging.INFO)
    args.func(args)


if __name__ == "__main__":
    main()
