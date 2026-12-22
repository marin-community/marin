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
import json
import logging
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field

from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath, prefix_join
from rigging.log_setup import configure_logging

from experiments.lce_synth import build, decon, eval_corpora, haystack, vocab
from experiments.lce_synth import manifest as run_manifest
from experiments.lce_synth.families import FAMILIES
from experiments.lce_synth.families.base import NaturalPool
from experiments.lce_synth.plan import GENERATED_HAYSTACK
from experiments.lce_synth.text import MARIN_TOKENIZER, HFTokenCounter
from experiments.lce_synth.worker import GenerateConfig, ShardReport, run_shard, worker_init

logger = logging.getLogger(__name__)

REMOTE_SCHEME = "s3://"
SUMMARY_JSON = "summary.json"
PREVIEWS_MARKDOWN = "PREVIEWS.md"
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
    """The chunk tasks one invocation builds, plus the cells they came from."""

    tasks: list[build.ShardTask]
    cells: list[build.CellPlan]


def _planned_run(args: argparse.Namespace, families: Sequence[str]) -> PlannedRun:
    """Resolve the plan into chunk tasks and per-cell planned tokens."""
    if args.plan == PLAN_COMPONENT_C:
        if args.samples_per_family is not None or args.scale != 1.0:
            raise ValueError("--samples-per-family and --scale are smoke-run options")
        cells = build.component_plan(families=families, buckets=args.buckets)
        tasks = [
            task for cell in cells for task in build.chunk_tasks(cell, chunk_tokens=args.chunk_tokens, seed=args.seed)
        ]
        return PlannedRun(tasks=tasks, cells=cells)

    if args.samples_per_family is not None and args.scale != 1.0:
        raise ValueError("--scale and --samples-per-family are alternatives")
    tasks: list[build.ShardTask] = []
    cells: list[build.CellPlan] = []
    for family in families:
        for tokens, count in _smoke_buckets(args):
            cell = build.CellPlan(family=family, target_tokens=tokens, count=count)
            tasks.extend(build.chunk_tasks(cell, chunk_tokens=args.chunk_tokens, seed=args.seed))
            cells.append(cell)
    return PlannedRun(tasks=tasks, cells=cells)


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
    """The haystack sources for a job, by band unless overridden.

    The 256k band reads Longmino, shorter bands read the default ranked caches
    (books, filings, CI logs, PDFs). ``--haystack-sources`` wins; a job that spans
    several bands cannot pick one set and uses the defaults, so production jobs are
    one band each.
    """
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
    """The excerpt pool and its source name, or ``(None, "")`` when not requested."""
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
    if pool is None:
        raise RuntimeError(f"a natural haystack was requested but no source yielded text: {report.note}")
    return pool, pool.source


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
        stored = build.load_chunk(prefix, task, split)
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
        len(run.cells),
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
        planned_tokens={(cell.family, cell.target_tokens): cell.planned_tokens for cell in run.cells},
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
        "version": StoragePath(prefix).name,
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
            f"cells/{manifest.family}/{build.bucket_label(manifest.target_tokens)}/{run_manifest.CELL_MANIFEST}",
            manifest.to_json(),
        )
    run_prefix = f"runs/{run_name}"
    build.write_text(prefix, f"{run_prefix}/{SUMMARY_JSON}", summary)
    build.write_text(prefix, f"{run_prefix}/{run_manifest.SUMMARY_MARKDOWN}", render_summary_markdown(manifests))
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
    manifest = run_manifest.run_aggregate(args.prefix)
    print(manifest.to_markdown())


def run_report(args: argparse.Namespace) -> None:
    """Print the stored run summary, so a finished run can be read from a job log."""
    _configure_storage(args.prefix)
    print(StoragePath(prefix_join(args.prefix, run_manifest.SUMMARY_MARKDOWN)).read_text())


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
