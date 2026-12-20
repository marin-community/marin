# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Entry point for the in-region synthetic-generation jobs.

    python -m experiments.lce_synth decon --prefix <s3 prefix>
    python -m experiments.lce_synth generate --prefix <s3 prefix> --workers 25
    python -m experiments.lce_synth report --prefix <s3 prefix>

All three are meant to run inside an Iris task on ``cw-us-east-02a``, where object
storage, the Hugging Face token and the tokenizer are reachable and nothing
crosses the workstation. ``generate`` prints its summary and previews to stdout,
and ``report`` reprints a stored run, so a run can be read from the job log
without downloading data.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
from concurrent.futures import ProcessPoolExecutor

from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath, prefix_join
from rigging.log_setup import configure_logging

from experiments.lce_synth import build, decon, eval_corpora, haystack, vocab
from experiments.lce_synth.families import FAMILIES
from experiments.lce_synth.families.base import NaturalPool
from experiments.lce_synth.text import MARIN_TOKENIZER, HFTokenCounter
from experiments.lce_synth.worker import GenerateConfig, ShardReport, run_shard, worker_init

logger = logging.getLogger(__name__)

TOKENIZER = MARIN_TOKENIZER
SUMMARY_JSON = "summary.json"
SUMMARY_MARKDOWN = "SUMMARY.md"
PREVIEWS_MARKDOWN = "PREVIEWS.md"


def run_decon(args: argparse.Namespace) -> None:
    """Freeze one 13-gram manifest per eval under ``prefix``/decon."""
    if args.prefix.startswith("s3://"):
        configure_coreweave_s3()
    counter = HFTokenCounter(TOKENIZER)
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


def run_generate(args: argparse.Namespace) -> None:
    """Generate every requested shard and print the summary."""
    prefix = args.prefix
    if prefix.startswith("s3://"):
        configure_coreweave_s3()
    families = args.families or sorted(FAMILIES)
    if args.buckets:
        default_counts = dict(build.BUCKET_PLAN)
        buckets = tuple((int(tokens), default_counts.get(int(tokens), 100)) for tokens in args.buckets)
    else:
        buckets = build.BUCKET_PLAN
    if args.samples_per_family is not None:
        per_bucket = _distribute(args.samples_per_family, [tokens for tokens, _ in buckets])
        buckets = tuple((tokens, per_bucket[index]) for index, (tokens, _) in enumerate(buckets))
    elif args.scale != 1.0:
        buckets = tuple((tokens, max(1, round(count * args.scale))) for tokens, count in buckets)

    natural_source = ""
    natural: NaturalPool | None = None
    checker: decon.DeconChecker | None = None
    decon_prefix = args.decon_prefix or prefix_join(prefix, "decon")
    if not args.no_decon:
        checker = decon.DeconChecker.load(decon_prefix, list(eval_corpora.EVAL_CORPORA))
        if not checker.names:
            raise RuntimeError(f"no decon manifests under {prefix}/decon; run the decon subcommand first")
    if not args.no_natural:
        counter = HFTokenCounter(TOKENIZER)
        pool, report = haystack.load_natural_pool(
            counter,
            prefix=args.marin_prefix,
            budget_tokens=args.haystack_budget_tokens,
            checker=checker,
        )
        logger.info("haystack: %s", report)
        if pool is not None:
            natural = pool
            natural_source = pool.source

    config = GenerateConfig(
        prefix=prefix,
        split=args.split,
        seed=args.seed,
        natural=natural,
        decon_prefix=None if checker is None else decon_prefix,
        eval_names=list(eval_corpora.EVAL_CORPORA),
    )
    tasks = [
        build.ShardTask(family=family, target_tokens=tokens, count=count, split=args.split, seed=args.seed)
        for family in families
        for tokens, count in buckets
    ]
    logger.info(
        "%s shards, %s natural excerpts from %s",
        len(tasks),
        len(natural.excerpts) if natural is not None else 0,
        natural_source or "generated",
    )

    results: list[ShardReport] = []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=worker_init, initargs=(config,)) as pool:
        results.extend(pool.map(run_shard, tasks, [prefix] * len(tasks)))

    stats = [result.stats for result in results]
    summary = build.summary_json(
        stats,
        extra={
            "version": prefix.rsplit("/", 1)[-1],
            "generated_at": dt.datetime.now(dt.UTC).isoformat(),
            "tokenizer": TOKENIZER,
            "vocab_version": vocab.VOCAB_VERSION,
            "haystack_source": natural_source or "generated",
            "families": families,
            "buckets": [{"target_tokens": tokens, "count": count} for tokens, count in buckets],
        },
    )
    build.write_text(prefix, SUMMARY_JSON, summary)
    build.write_text(prefix, SUMMARY_MARKDOWN, render_summary_markdown(stats))
    previews = "\n\n".join(result.preview for result in results)
    build.write_text(prefix, PREVIEWS_MARKDOWN, previews)
    print(summary)
    print(previews)
    logger.info("wrote %s, %s and %s under %s", SUMMARY_JSON, SUMMARY_MARKDOWN, PREVIEWS_MARKDOWN, prefix)


def _distribute(total: int, tokens: list[int]) -> list[int]:
    """Split ``total`` samples across buckets in inverse proportion to cost."""
    cost = [1 + value / tokens[0] for value in tokens]
    inverse = [1 / value for value in cost]
    weights = [value / sum(inverse) for value in inverse]
    counts = [max(1, round(total * weight)) for weight in weights]
    return counts


def render_summary_markdown(stats: list[dict]) -> str:
    lines = [
        "| shard | samples | total tokens | p50 tokens | p90 tokens | answers p90 | max answer | decon hits |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for entry in stats:
        lines.append(
            "| {shard} | {samples} | {total} | {p50} | {p90} | {ap90} | {amax} | {hits} |".format(
                shard=entry["shard"],
                samples=entry["samples"],
                total=entry["tokens"]["total"],
                p50=entry["tokens"]["p50"],
                p90=entry["tokens"]["p90"],
                ap90=entry["answer_tokens"]["p90"],
                amax=entry["answer_tokens"]["max"],
                hits=entry.get("decon_hits", 0),
            )
        )
    return "\n".join(lines) + "\n"


def run_report(args: argparse.Namespace) -> None:
    """Print the stored summary and previews, so a run can be read from a job log."""
    if args.prefix.startswith("s3://"):
        configure_coreweave_s3()
    summary = json.loads(StoragePath(prefix_join(args.prefix, SUMMARY_JSON)).read_text())
    shards = summary["shards"]
    total_tokens = sum(shard["tokens"]["total"] for shard in shards)
    samples = sum(shard["samples"] for shard in shards)
    hits = sum(shard["decon_hits"] for shard in shards)
    print(f"version {summary['version']} | haystack {summary['haystack_source']} | tokenizer {summary['tokenizer']}")
    print(f"samples {samples} | tokens {total_tokens:,} | decon hits {hits}")
    print("")
    print("| shard | n | total tokens | p50 | p90 | max | ans p50 | ans p90 | ans max | oob | dups | decon |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for shard in shards:
        print(
            "| {shard} | {n} | {total:,} | {p50:,} | {p90:,} | {max:,} | "
            "{a50} | {a90} | {amax} | {oob} | {dups} | {hits} |".format(
                shard=shard["shard"],
                n=shard["samples"],
                total=shard["tokens"]["total"],
                p50=shard["tokens"]["p50"],
                p90=shard["tokens"]["p90"],
                max=shard["tokens"]["max"],
                a50=shard["answer_tokens"]["p50"],
                a90=shard["answer_tokens"]["p90"],
                amax=shard["answer_tokens"]["max"],
                oob=shard["out_of_band_rejects"],
                dups=shard["duplicate_rejects"],
                hits=shard["decon_hits"],
            )
        )
    print("")
    preview_lines = StoragePath(prefix_join(args.prefix, PREVIEWS_MARKDOWN)).read_text().splitlines()
    print("\n".join(preview_lines[: args.preview_lines]))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="LCE synthetic long-context generators")
    subparsers = parser.add_subparsers(dest="command", required=True)

    decon_parser = subparsers.add_parser("decon", help="freeze eval shingle manifests")
    decon_parser.add_argument("--prefix", required=True)
    decon_parser.add_argument("--evals", nargs="*", default=None)
    decon_parser.set_defaults(func=run_decon)

    generate_parser = subparsers.add_parser("generate", help="build and verify shards")
    generate_parser.add_argument("--prefix", required=True)
    generate_parser.add_argument("--families", nargs="*", default=None)
    generate_parser.add_argument("--buckets", nargs="*", type=int, default=None)
    generate_parser.add_argument("--samples-per-family", type=int, default=None)
    generate_parser.add_argument("--scale", type=float, default=1.0)
    generate_parser.add_argument("--split", default="train")
    generate_parser.add_argument("--seed", type=int, default=build.DEFAULT_SEED)
    generate_parser.add_argument("--workers", type=int, default=24)
    generate_parser.add_argument("--marin-prefix", default=haystack.DEFAULT_MARIN_PREFIX)
    generate_parser.add_argument("--haystack-budget-tokens", type=int, default=haystack.DEFAULT_POOL_TOKENS)
    generate_parser.add_argument("--no-natural", action="store_true")
    generate_parser.add_argument("--no-decon", action="store_true")
    generate_parser.add_argument(
        "--decon-prefix",
        default=None,
        help="reuse frozen manifests from another run instead of <prefix>/decon",
    )
    generate_parser.set_defaults(func=run_generate)

    report_parser = subparsers.add_parser("report", help="print a stored run summary")
    report_parser.add_argument("--prefix", required=True)
    report_parser.add_argument("--preview-lines", type=int, default=80)
    report_parser.set_defaults(func=run_report)

    args = parser.parse_args(argv)
    configure_logging(logging.INFO)
    args.func(args)


if __name__ == "__main__":
    main()
