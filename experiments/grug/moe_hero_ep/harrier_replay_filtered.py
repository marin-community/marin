# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Slice the Harrier cooldown cells to a replay budget and drop machine-generated text from the slice."""

import argparse
import asyncio
import itertools
import json
import math
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
from fray.types import ResourceConfig
from levanter.store.cache import ShardedCacheLayout, TreeCache
from marin.execution.artifact import Artifact
from marin.execution.lazy import ArtifactStep, StepContext, lower
from marin.execution.remote import remote
from marin.execution.step_runner import StepRunner
from marin.processing.replay_filter import ReplayTokenizer, kept_replay_tokens, replay_removals
from marin.processing.tokenize.store_builder import build_from_datasets
from rigging.filesystem.cluster_config import marin_temp_bucket
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath, prefix_join
from tokenizers import Tokenizer
from zephyr.context import ZephyrContext
from zephyr.dataset import Dataset

from experiments.grug.moe_hero_ep.harrier_length_stats import (
    LengthStatsConfig,
    harrier_length_statistics,
    length_statistics_step,
    run_length_stats,
)
from experiments.grug.moe_hero_ep.harrier_long_context_mix import (
    _COOLDOWN_WEIGHTS,
    LONG_CONTEXT_SKEW,
    read_length_tokens,
)
from experiments.grug.moe_hero_ep.harrier_mix_2026_08_18 import HARRIER_MIX_2026_08_18_STORE
from experiments.marin_tokenizer import marin_tokenizer

# Replay tokens requested for two Mochi SFT epochs of 34B replay tokens.
REPLAY_DRAW_TOKENS = 68_000_000_000
DOCUMENT_MARKERS = ("<|begin_of_text|>", "<|end_of_text|>")
_VERSION = "2026.12.11"
# Each cell is sampled as this many runs of adjacent documents, spread evenly over its rows.
_BLOCKS_PER_CELL = 4096
_PART_TOKENS = 250_000_000
# Flush size of the cache writer, in documents. Long-context documents reach millions of tokens.
_WRITE_BATCH_DOCUMENTS = 256
_MAX_WORKERS = 256
_CONCURRENT_CELLS = 32
_EXEMPLAR = {"input_ids": np.empty(0, dtype=np.int32)}


def _cell_cache_dir(store: str, cell: str) -> str:
    return prefix_join(store, f"cluster={int(cell[1:3])}/quality={int(cell[4])}")


def cell_slice_tokens(short: int, long: int, weight: float, draw_tokens: int, skew: int) -> int:
    """Estimate the pre-filter slice at the source length proportions.

    The cell supplies ``weight * draw_tokens``. Length skew takes ``skew * long / (short + skew * long)`` of
    that from long documents, so the long partition, not the cell total, sets the size.
    """
    total = short + long
    if not total:
        return 0
    repeat = skew if long else 1
    return min(total, math.ceil(weight * draw_tokens * repeat * total / (short + skew * long)))


def slice_blocks(rows: int, tokens: int, slice_tokens: int, blocks: int) -> list[tuple[int, int]]:
    """Row ranges that hold about ``slice_tokens``: equal runs of documents at even spacing over the cell."""
    blocks = min(blocks, rows)
    if not blocks or not slice_tokens:
        return []
    run = min(math.ceil(rows / blocks), math.ceil(rows * slice_tokens / tokens / blocks))
    starts = [index * rows // blocks for index in range(blocks)]
    return [(start, min(start + run, end)) for start, end in itertools.pairwise([*starts, rows])]


@dataclass(frozen=True)
class _SliceTask:
    cache_dir: str
    blocks: tuple[tuple[int, int], ...]
    tokenizer: str
    document_markers: tuple[str, ...]


def _load_tokenizer(name: str) -> Tokenizer:
    return Tokenizer.from_pretrained(name)


def _filtered_documents(task: _SliceTask) -> Iterator[dict[str, np.ndarray]]:
    configure_coreweave_s3()
    tokenizer = ReplayTokenizer(_load_tokenizer(task.tokenizer), document_markers=task.document_markers)
    cache = TreeCache.load(task.cache_dir, _EXEMPLAR)

    async def read(start: int, stop: int) -> tuple[np.ndarray, np.ndarray]:
        offsets = await cache.flat_field_document_offsets("input_ids", start, stop)
        (tokens,) = await cache.get_flat_field_batch("input_ids", [int(offsets[0])], int(offsets[-1] - offsets[0]))
        return offsets - offsets[0], np.asarray(tokens)

    for start, stop in task.blocks:
        offsets, tokens = asyncio.run(read(start, stop))
        for begin, end in itertools.pairwise(offsets):
            ids = tokens[begin:end]
            kept = kept_replay_tokens(ids, list(replay_removals(ids, tokenizer)))
            if len(kept):
                yield {"input_ids": kept}


@dataclass(frozen=True)
class ReplayFilterConfig:
    output_path: str
    store: str
    stats_path: str
    weights: tuple[tuple[str, float], ...]
    draw_tokens: int
    skew: int
    tokenizer: str
    document_markers: tuple[str, ...]


def write_filtered_replay(config: ReplayFilterConfig, *, blocks: int, part_tokens: int, context: ZephyrContext) -> None:
    """Write one filtered cache per cell under ``output_path``, at the cell paths of the source store.

    ``context`` is an entered shared pool. Cells run on it side by side, up to its pipeline limit.
    """
    configure_coreweave_s3()
    length_tokens = read_length_tokens(config.stats_path)
    total_weight = sum(weight for _, weight in config.weights)

    def write_cell(cell: str, weight: float) -> None:
        output_dir = _cell_cache_dir(config.output_path, cell)
        if StoragePath(ShardedCacheLayout.parse(output_dir).ledger).exists():
            return
        short, long = length_tokens[cell]
        target = cell_slice_tokens(short, long, weight / total_weight, config.draw_tokens, config.skew)
        cache_dir = _cell_cache_dir(config.store, cell)
        rows = TreeCache.load(cache_dir, _EXEMPLAR).flat_field_num_rows("input_ids")
        ranges = slice_blocks(rows, short + long, target, blocks)
        parts = min(len(ranges), math.ceil(target / part_tokens))
        tasks = [
            _SliceTask(cache_dir, tuple(ranges[part::parts]), config.tokenizer, config.document_markers)
            for part in range(parts)
        ]
        build_from_datasets(
            ctx=context,
            dataset=Dataset.from_list(tasks).flat_map(_filtered_documents),
            output_path=output_dir,
            batch_size=_WRITE_BATCH_DOCUMENTS,
        )

    with ThreadPoolExecutor(max_workers=context.max_concurrent_pipelines) as pool:
        for written in [pool.submit(write_cell, cell, weight) for cell, weight in config.weights]:
            written.result()


def _run_filtered_replay(config: ReplayFilterConfig) -> Artifact:
    context = ZephyrContext(
        resources=ResourceConfig(cpu=1, ram="8g", disk="8g"),
        coordinator_resources=ResourceConfig(cpu=1, ram="4g", preemptible=False),
        max_workers=_MAX_WORKERS,
        chunk_storage_prefix=marin_temp_bucket(ttl_days=1, prefix="zephyr", source_prefix=config.output_path),
        max_concurrent_pipelines=_CONCURRENT_CELLS,
        name="harrier-replay-filter",
    )
    with context:
        write_filtered_replay(config, blocks=_BLOCKS_PER_CELL, part_tokens=_PART_TOKENS, context=context)
    return Artifact(path=config.output_path)


def harrier_replay_filtered() -> ArtifactStep[Artifact]:
    """A filtered slice of every cooldown cell, readable in place of the Harrier store for replay."""
    length_statistics = harrier_length_statistics()

    def build_config(ctx: StepContext) -> ReplayFilterConfig:
        return ReplayFilterConfig(
            output_path=ctx.output_path,
            store=ctx.artifact_path(HARRIER_MIX_2026_08_18_STORE),
            stats_path=ctx.artifact_path(length_statistics),
            weights=tuple(_COOLDOWN_WEIGHTS.items()),
            draw_tokens=REPLAY_DRAW_TOKENS,
            skew=LONG_CONTEXT_SKEW,
            tokenizer=marin_tokenizer,
            document_markers=DOCUMENT_MARKERS,
        )

    return ArtifactStep(
        name="grug/moe-hero/harrier-replay-filtered",
        version=_VERSION,
        artifact_type=Artifact,
        run=remote(_run_filtered_replay, resources=ResourceConfig(cpu=1, ram="4g", disk="8g")),
        build_config=build_config,
        deps=(HARRIER_MIX_2026_08_18_STORE, length_statistics),
    )


def retained_capacity(counts: dict[str, tuple[int, int]], weights: dict[str, float], skew: int) -> dict[str, int]:
    """Maximum global replay draws before the most-sampled partition of each cell repeats on average."""
    total_weight = sum(weights.values())
    capacities = {}
    for cell, weight in weights.items():
        short, long = counts[cell]
        # A long token draws skew times as often as a short token within this cell.
        max_frequency = skew if long else 1
        capacities[cell] = math.floor((short + skew * long) * total_weight / (max_frequency * weight))
    return capacities


def _run_filtered_length_stats(config: LengthStatsConfig) -> Artifact:
    artifact = run_length_stats(config)
    capacities = retained_capacity(read_length_tokens(config.output_path), _COOLDOWN_WEIGHTS, LONG_CONTEXT_SKEW)
    achievable = min(capacities.values())
    report = {
        "requested_draw_tokens": REPLAY_DRAW_TOKENS,
        "achievable_draw_tokens": achievable,
        "meets_requested_budget": achievable >= REPLAY_DRAW_TOKENS,
        "capacity_by_cell": capacities,
    }
    StoragePath(prefix_join(config.output_path, "replay-capacity.json")).write_text(json.dumps(report, indent=2))
    return artifact


def harrier_replay_filtered_length_statistics() -> ArtifactStep[Artifact]:
    """Length statistics of the filtered slice, for the long-context skew over it."""
    return length_statistics_step(
        "grug/moe-hero/harrier-replay-filtered-length-stats",
        _VERSION,
        harrier_replay_filtered(),
        tuple(_COOLDOWN_WEIGHTS),
        run=_run_filtered_length_stats,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    StepRunner().run([lower(harrier_replay_filtered_length_statistics())], dry_run=args.dry_run)


if __name__ == "__main__":
    main()
