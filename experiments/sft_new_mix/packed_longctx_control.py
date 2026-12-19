# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Measure the actual replay allocation and next-token EOS loss in the Packed control."""

import json
import warnings
from collections import Counter
from dataclasses import replace

import click
import draccus
import jax
import numpy as np
from haliax import Axis
from levanter.data.dataset import ListAsyncDataset
from levanter.data.mixture import MixtureDataset
from levanter.data.text.datasets import LmDataConfig
from levanter.store.cache import CacheCatalog
from rigging.filesystem.storage_path import StoragePath

CONTROL = "s3://marin-rno2a/marin/experiments/sftscale134/packed-snowball-v1/manifest-v2/data.json"
CONTEXT = 262_144
BATCH = 256
UPDATES = 655
EOS = 128001
SEED = 0


def schedule_counts(data: LmDataConfig) -> dict[str, int]:
    """Count the training positions supplied by each component of the fixed recipe."""
    if not isinstance(data.train_weights, dict):
        raise ValueError("Packed uses fixed, named component weights")
    data_key = jax.random.split(jax.random.PRNGKey(SEED), 4)[0]
    mixture_key = jax.random.split(data_key)[0]
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=r"Dataset .* has 0 samples in the block")
        placeholders = {name: ListAsyncDataset([]) for name in data.components}
        mixture = MixtureDataset(
            datasets=placeholders,
            weights=data.train_weights,
            stop_strategy=data.stop_strategy,
            key=mixture_key,
            block_size=data.mixture_block_size,
        )
    blocks, final_size = divmod(BATCH * UPDATES, mixture.block_size)
    counts = mixture.sequence_counts_before_block(blocks)
    if final_size:
        partial_counts = Counter(mixture.dataset_index[slot >> 16] for slot in mixture._get_block(blocks)[:final_size])
        for name, count in partial_counts.items():
            counts[name] += count
    return {name: count * CONTEXT for name, count in counts.items()}


def replay_mask_counts(data: LmDataConfig, names: list[str], num_samples: int) -> dict[str, int]:
    """Count EOS targets and verify the exact next-token loss at pack boundaries."""
    if data.cache_catalog is None:
        raise ValueError("Expected a cache catalog in the Packed manifest")
    catalog = CacheCatalog.load(data.cache_catalog)
    counts: Counter[str] = Counter()
    for name in names:
        # The control component and its tokenizer select the real Packed training dataset.
        entry = catalog.entry("train", name)
        if entry is None:
            raise ValueError(f"Missing cache entry {name}")
        subset = replace(data, components={name: data.components[name]}, train_weights={name: 1.0})
        caches = subset.build_caches("train")
        dataset = subset.build_token_datasets(caches, Axis("position", CONTEXT), split="train")[name]
        sequence = dataset.as_sync_dataset()
        indices = np.linspace(0, len(sequence) - 1, num=min(num_samples, len(sequence)), dtype=int)
        for index in indices:
            example = sequence[int(index)]
            tokens = np.asarray(example.tokens)
            weights = np.asarray(example.loss_weight) > 0
            segment_pair = example.attn_mask.segment_ids
            if segment_pair is None:
                raise ValueError("Expected explicit packed segment IDs")
            segments = np.asarray(segment_pair[0])
            same_segment = (segments[:-1] >= 0) & (segments[:-1] == segments[1:])
            eos_targets = (tokens[1:] == EOS) & same_segment
            counts["sequences"] += 1
            counts["real_tokens"] += int(np.count_nonzero(segments >= 0))
            counts["eos_targets"] += int(np.count_nonzero(eos_targets))
            counts["unweighted_eos_targets"] += int(np.count_nonzero(eos_targets & ~weights[:-1]))
            counts["incorrect_weights"] += int(np.count_nonzero(weights[:-1] != same_segment)) + int(weights[-1])
            end = (segments >= 0) & np.r_[segments[:-1] != segments[1:], True]
            counts["segments"] += int(np.count_nonzero(end))
            counts["unterminated_segments"] += int(np.count_nonzero(end & (tokens != EOS)))
            start = (segments >= 0) & np.r_[True, segments[:-1] != segments[1:]]
            counts["bos_segments"] += int(np.count_nonzero(start & (tokens == 128000)))
    return dict(counts)


@click.command()
@click.option("--manifest", default=CONTROL)
@click.option("--samples", type=click.IntRange(min=0), default=0)
def main(manifest: str, samples: int) -> None:
    """Print aggregate control counts without exposing source text."""
    data = draccus.decode(LmDataConfig, json.loads(StoragePath(manifest).read_text()))
    counts = schedule_counts(data)
    replay = [name for name in counts if not name.startswith("sft/")]
    totals = {
        "mixture_block_size": data.mixture_block_size,
        "total_positions": sum(counts.values()),
        "replay_positions": sum(counts[name] for name in replay),
        "replay_active_components": sum(counts[name] > 0 for name in replay),
        "replay_components": len(replay),
        "sft_1005_positions": sum(count for name, count in counts.items() if name.startswith("sft/1005/")),
        "phase3_positions": counts["sft/packed/phase3-pooled-nmax"],
        "phase1_positions": counts["sft/packed/phase1-n31623"],
    }
    click.echo("packed_schedule " + json.dumps(totals, sort_keys=True))
    if samples:
        selected = sorted(replay, key=counts.__getitem__, reverse=True)[:3]
        click.echo("packed_replay_mask " + json.dumps(replay_mask_counts(data, selected, samples), sort_keys=True))


if __name__ == "__main__":
    main()
