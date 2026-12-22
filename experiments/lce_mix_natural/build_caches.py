# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Tokenize the LCE mix's external components into flat Levanter caches.

Two inputs are text rather than tokenized caches, so they are converted in region with the
Marin tokenizer before the mixture can band them by document length:

- cross-repo contexts from the #161 lane (component B2), one ``text`` column per context;
- synthetic instruction families from ``experiments/lce_synth`` (component C), whose rows
  carry a ``messages`` chat list that is rendered to text here.

Everything else in the mix reads caches that already exist. Run in region on cw-us-east-02a
at batch priority; nothing is copied across regions.
"""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Sequence

from fray.types import ResourceConfig
from levanter.data.text.formats import TextLmDatasetFormat
from levanter.tokenizers import TokenizerBackend
from marin.processing.tokenize._core import (
    drop_sidecars,
    glob_with_sizes,
    parquet_window_hint,
    tokenize_pipeline,
)
from marin.processing.tokenize.store_builder import build_from_datasets, write_stats_json
from marin.processing.tokenize.tokenize import TokenizeConfig, tokenize
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import prefix_join
from zephyr.context import ZephyrContext
from zephyr.dataset import Dataset
from zephyr.readers import load_file

from experiments.lce_mix_natural.mix import (
    CROSSREPO_CACHE,
    SYNTH_BUCKETS,
    SYNTH_CACHE_ROOT,
    SYNTH_FAMILIES,
    SYNTH_ROOT,
)
from experiments.marin_tokenizer import marin_tokenizer

logger = logging.getLogger(__name__)

WORKER = ResourceConfig(ram="24g", disk="20g")
MAX_WORKERS = 64


def render_messages(messages: str | Sequence[dict]) -> str:
    """Render a chat transcript to plain text with role markers, one block per turn.

    Pretraining keeps loss on every token, so the transcript is text rather than a masked
    chat format: the roles are ordinary tokens the tokenizer already knows.
    """
    turns = json.loads(messages) if isinstance(messages, str) else messages
    if not isinstance(turns, list) or not turns:
        raise ValueError("A synthetic sample must carry a nonempty messages list")
    blocks = []
    for turn in turns:
        role = turn.get("role")
        content = turn.get("content")
        if not isinstance(role, str) or not isinstance(content, str):
            raise ValueError(f"Malformed chat turn: {turn!r}")
        blocks.append(f"{role}: {content}")
    return "\n\n".join(blocks) + "\n"


def tokenize_crossrepo(globs: Sequence[str], output: str, *, text_key: str) -> None:
    """Tokenize the cross-repo context rows, from every glob, into one flat cache."""
    tokenize(
        TokenizeConfig(
            train_paths=list(globs),
            validation_paths=[],
            cache_path=output,
            tokenizer=marin_tokenizer,
            format=TextLmDatasetFormat(text_key=text_key),
            tags=["lce:B2", "crossrepo-longctx"],
            max_workers=MAX_WORKERS,
            worker_resources=WORKER,
        )
    )


def tokenize_synthetic(input_root: str, output_root: str, family: str, bucket: str) -> str:
    """Render one synthetic family/bucket population to text and tokenize it."""
    pattern = prefix_join(prefix_join(prefix_join(input_root, "data"), family), bucket)
    files = drop_sidecars(glob_with_sizes([prefix_join(pattern, "*.parquet")]))
    if not files:
        raise FileNotFoundError(f"No synthetic parquet rows under {pattern}")
    output = prefix_join(prefix_join(output_root, family), bucket)
    ds = (
        Dataset.from_list([[entry.path] for entry in files])
        .flat_map(lambda paths: paths)
        .flat_map(load_file)
        .map(lambda row: {"text": render_messages(row["messages"])})
    )
    tokenized, batch_size = tokenize_pipeline(
        ds,
        data_format=TextLmDatasetFormat(),
        sample_count=None,
        sample_parquet_path=parquet_window_hint([entry.path for entry in files]),
        levanter_batch_size=None,
    )
    ctx = ZephyrContext(
        resources=WORKER,
        max_workers=min(MAX_WORKERS, len(files)),
        name=f"tokenize-{family}-{bucket}",
    )
    ctx.put("tokenizer_name", marin_tokenizer)
    ctx.put("tokenizer_backend", TokenizerBackend.HF)
    split_path = prefix_join(output, "train")
    ledger = build_from_datasets(ctx=ctx, dataset=tokenized, output_path=split_path, batch_size=batch_size)
    stats_path, _ = write_stats_json(split_path, ledger)
    logger.info("%s/%s: %d rows, stats at %s", family, bucket, ledger.total_num_rows, stats_path)
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("crossrepo", "synth"))
    parser.add_argument("--input", default="", help="comma-separated crossrepo parquet globs")
    parser.add_argument("--text-key", default="text")
    parser.add_argument("--output", default=CROSSREPO_CACHE)
    parser.add_argument("--input-root", default=SYNTH_ROOT)
    parser.add_argument("--output-root", default=SYNTH_CACHE_ROOT)
    parser.add_argument("--family", default="")
    parser.add_argument("--bucket", default="")
    args = parser.parse_args()

    configure_coreweave_s3()
    logging.basicConfig(level=logging.INFO)
    if args.mode == "crossrepo":
        globs = [glob.strip() for glob in args.input.split(",") if glob.strip()]
        if not globs:
            raise ValueError("--input is required for the crossrepo mode")
        tokenize_crossrepo(globs, args.output, text_key=args.text_key)
        print(json.dumps({"crossrepo": args.output, "globs": globs}))
        return

    families = [args.family] if args.family else list(SYNTH_FAMILIES)
    buckets = [args.bucket] if args.bucket else list(SYNTH_BUCKETS)
    built = [
        tokenize_synthetic(args.input_root, args.output_root, family, bucket)
        for family in families
        for bucket in buckets
    ]
    print(json.dumps({"synth": built}, indent=2))


if __name__ == "__main__":
    main()
