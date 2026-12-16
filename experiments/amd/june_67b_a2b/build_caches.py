# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Tokenize each snowball source into one Levanter store and write ``caches.json`` (source name to store path).

Each source must already be downloaded and normalized under ``MARIN_PREFIX`` by
``experiments.datakit.scripts.trigger_sources``. Every step is content-addressed under ``MARIN_PREFIX`` and skips
work that already finished, so a run over the full list after per-batch runs only writes ``caches.json``::

    python -m experiments.amd.june_67b_a2b.build_caches --caches-json caches.json --sources coderforge,svg
    python -m experiments.amd.june_67b_a2b.build_caches --caches-json caches.json
"""

import argparse
import json
import logging

from levanter.tokenizers import TokenizerBackend
from marin.datakit.sources import all_sources
from marin.execution.step_runner import StepRunner
from marin.execution.step_spec import StepSpec
from marin.processing.tokenize.attributes import tokenize_attributes_step
from marin.processing.tokenize.store_builder import build_levanter_store_step
from rigging.log_setup import configure_logging

from experiments.amd.june_67b_a2b.snowball_data import SNOWBALL_SOURCES
from experiments.marin_tokenizer import marin_tokenizer


def cache_steps(names: list[str], max_workers: int) -> dict[str, StepSpec]:
    """One store-building step per source, keyed by source name."""
    registry = all_sources()
    steps = {}
    for name in names:
        tokenized = tokenize_attributes_step(
            name=f"datakit/tokenize/{name}",
            train_normalize=registry[name].normalized,
            tokenizer=marin_tokenizer,
            tokenizer_backend=TokenizerBackend.HF,
            max_workers=max_workers,
        )
        steps[name] = build_levanter_store_step(
            name=f"snowball/cache/{name}", tokenize_steps=[tokenized], max_workers=max_workers
        )
    return steps


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--caches-json", required=True, help="Where to write the source-to-store map.")
    parser.add_argument("--sources", help="Comma-separated subset of SNOWBALL_SOURCES (default: all of them).")
    parser.add_argument("--max-workers", type=int, default=4096, help="Workers per tokenize and store step.")
    parser.add_argument("--max-concurrent", type=int, default=8, help="Steps run at once.")
    args = parser.parse_args()
    names = args.sources.split(",") if args.sources else list(SNOWBALL_SOURCES)
    unknown = sorted(set(names) - set(SNOWBALL_SOURCES))
    if unknown:
        parser.error(f"not snowball sources: {unknown}")

    configure_logging(logging.INFO)
    steps = cache_steps(names, args.max_workers)
    StepRunner().run(list(steps.values()), max_concurrent=args.max_concurrent)
    with open(args.caches_json, "w") as f:
        json.dump({name: step.output_path for name, step in steps.items()}, f, indent=2)


if __name__ == "__main__":
    main()
