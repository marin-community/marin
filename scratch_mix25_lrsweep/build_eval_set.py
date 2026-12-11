# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Build the Mix25 SFT LR sweep's held-out loss set: every SFT store by sampling share plus a Harrier replay slice.

Excludes every document any sweep run read. Each run is the ladder SFT launcher's own data config (pooled SFT
stores plus Harrier length-skew replay, seed 0, read from ``mixture_start_step``), so the script lowers the real
config per rung, replays ``LmDataConfig.train_mixture`` over stand-in datasets whose items are
``(source key, sequence index)``, and maps SFT packs to document ranges and replay sequences to flat-stream token
spans. A sample of mapped sequences is checked token for token against the real mixture.

Rows carry cached ``input_ids`` as stored (BOS and EOS included) and decoded ``text``; documents are capped at the
65,536-token training context.

Usage: python scratch_mix25_lrsweep/build_eval_set.py --out s3://.../docs_v1.jsonl
"""

import argparse
import asyncio
import collections
import dataclasses
import hashlib
import json
import logging
import random
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor

import fsspec
import haliax as hax
import jax
import numpy as np
from levanter.data.dataset import AsyncDataset
from levanter.data.mixture import ConcatDataset, MixtureDataset
from levanter.data.text.datasets import (
    ConcatDatasetComponent,
    DatasetComponent,
    LengthSkewDatasetComponent,
    LmDataConfig,
    _length_bucket_weights,
    dataset_for_component,
)
from levanter.data.text.length_bucket import LengthBucketIndex, load_bucket_length_stats
from levanter.schedule import BatchSchedule
from levanter.store.cache import TreeCache
from levanter.tokenizers import load_tokenizer
from marin.execution.lazy import materialized_config
from rigging.filesystem.s3_compat import configure_coreweave_s3

from experiments.grug.moe_hero_ep.launch_h100_ladder_sft import SFT_REPLAY_FRACTION, build_h100_ladder_sft_run
from experiments.grug.moe_hero_ep.launch_hero_sft import REPLAY_COMPONENT_PREFIX, SFT_POOLED_COMPONENT, SFT_TOKENIZER

logger = logging.getLogger(__name__)

PREFIX = "s3://marin-us-east-02a/marin"
CHECKPOINTS = {
    "d512": "s3://marin-us-east-08a/marin/grug/hinted-lce25-d512-ctx65k/2026.12.01/checkpoints/step-5267",
    "d768": "s3://marin-us-east-08a/marin/grug/hinted-lce25-d768-ctx65k/2026.12.01/checkpoints/step-15303",
    "d1024": "s3://marin-us-east-08a/marin/grug/hinted-lce25-d1024-ctx65k/2026.12.01/checkpoints/step-40941",
    "d1536": "s3://marin-us-east-08a/marin/grug/hinted-lce25-d1536-ctx65k/2026.12.01/checkpoints/step-121631",
}
CONTEXT = 65_536
MIN_TOKENS, MAX_TOKENS = 300, CONTEXT
LENGTH_THRESHOLDS = (16_384, 32_768)
SFT_FLOOR_DOCS = 4
SFT_PROPORTIONAL_DOCS = 1400
REPLAY_DOCS = 250
VERIFY_SEQUENCES = 8
SEED = "mix25-lr-sweep-heldout-v1"


class IndexDataset(AsyncDataset[tuple[str, int]]):
    """Stand-in for a component dataset: item ``i`` is ``(key, i)``."""

    def __init__(self, key: str, length: int):
        super().__init__()
        self.key = key
        self.length = length

    async def async_len(self) -> int:
        return self.length

    def is_finite(self) -> bool:
        return True

    async def get_batch(self, indices: Sequence[int]) -> Sequence[tuple[str, int]]:
        return [(self.key, int(i)) for i in indices]


@dataclasses.dataclass
class SftStore:
    path: str
    lengths: np.ndarray
    pack_starts: np.ndarray  # pack p holds documents pack_starts[p] .. pack_starts[p + 1] - 1

    @property
    def packs(self) -> int:
        return len(self.pack_starts) - 1


@dataclasses.dataclass
class ReplayBucket:
    component: str
    path: str
    bucket: object
    index: LengthBucketIndex
    sequences: int


@dataclasses.dataclass(frozen=True)
class RunPlan:
    size: str
    first_index: int
    sequences: int


def sft_key(child: str) -> str:
    return f"sft|{child}"


def replay_key(component: str, bucket) -> str:
    return f"replay|{component}/{bucket}"


def load_sft_store(child: DatasetComponent, cache: TreeCache) -> SftStore:
    dataset = dataset_for_component(
        child, hax.Axis("position", CONTEXT), cache, eos_id=None, block_cross_document_attention=True, remainder="drop"
    )
    packed = dataset.packed
    lengths = jax.tree.leaves(packed._lengths)[0].astype(np.int32)
    ranges = packed._pack_indices
    starts = np.array([r.start for r in ranges] + [ranges[-1].stop], dtype=np.int64)
    assert all(r.step == 1 for r in ranges) and np.all(starts[1:-1] == [r.stop for r in ranges[:-1]])
    assert child.cache_dir is not None
    return SftStore(child.cache_dir, lengths, starts)


def load_sources(config: LmDataConfig, workers: int) -> tuple[dict[str, SftStore], dict[str, ReplayBucket]]:
    caches = config.build_caches("train")
    sft: dict[str, SftStore] = {}
    replay: dict[str, ReplayBucket] = {}
    pooled = config.components[SFT_POOLED_COMPONENT]
    assert isinstance(pooled, ConcatDatasetComponent)
    children = {name: child for name, child in pooled.children.items()}
    with ThreadPoolExecutor(workers) as pool:
        stores = pool.map(lambda n: load_sft_store(children[n], caches[f"{SFT_POOLED_COMPONENT}/{n}"]), children)
        for name, store in zip(children, stores, strict=True):
            sft[sft_key(name)] = store
            logger.info("%s: %d documents in %d packs", name, len(store.lengths), store.packs)
    for name, component in config.components.items():
        if not name.startswith(REPLAY_COMPONENT_PREFIX):
            continue
        assert isinstance(component, LengthSkewDatasetComponent), name
        stats = load_bucket_length_stats(component.stats_path)
        index = LengthBucketIndex(
            caches[name], component.threshold, statistics=stats.buckets[component.stats_key], chunk_rows=stats.chunk_rows
        )
        assert component.child.cache_dir is not None
        for bucket in _length_bucket_weights(component, CONTEXT):
            key = replay_key(name, bucket)
            replay[key] = ReplayBucket(
                name, component.child.cache_dir, bucket, index, index.token_count(bucket) // CONTEXT
            )
    return sft, replay


def stand_in_mixture(config: LmDataConfig, sft: dict[str, SftStore], replay: dict[str, ReplayBucket]) -> MixtureDataset:
    def stand_ins(self, caches, Pos, *, split):
        datasets = {}
        for name, component in self.components.items():
            if not self._has_nonzero_weight(name):
                continue
            if isinstance(component, ConcatDatasetComponent):
                datasets[name] = ConcatDataset(
                    {child: IndexDataset(sft_key(child), sft[sft_key(child)].packs) for child in component.children}
                )
            else:
                assert isinstance(component, LengthSkewDatasetComponent), name
                for bucket in _length_bucket_weights(component, Pos.size):
                    key = replay_key(name, bucket)
                    datasets[f"{name}/{bucket}"] = IndexDataset(key, replay[key].sequences)
        return datasets

    original = LmDataConfig.build_token_datasets, LmDataConfig.build_caches
    LmDataConfig.build_token_datasets, LmDataConfig.build_caches = stand_ins, lambda self, split: {}
    try:
        return train_mixture(config)
    finally:
        LmDataConfig.build_token_datasets, LmDataConfig.build_caches = original


def train_mixture(config: LmDataConfig) -> MixtureDataset:
    """The mixture as grug's ``build_train_dataset`` makes it (trainer seed 0, no data seed); ``mixture_start_step``
    places its first index."""
    data_key, _ = jax.random.split(jax.random.PRNGKey(0), 2)
    return config.train_mixture(hax.Axis("position", CONTEXT), BATCH_SCHEDULE, key=data_key)


BATCH_SCHEDULE = BatchSchedule(64)


# Every sweep recipe whose reads the held-out set must avoid: (label, replay fraction, steps per rung or None).
FULL_RECIPE = ("full", SFT_REPLAY_FRACTION, None)
TENTH_STEPS = {"d512": 9, "d768": 27, "d1024": 73, "d1536": 215}
TENTH_RECIPE = ("tenth", 0.10, TENTH_STEPS)


def run_config(size: str, replay_fraction: float, steps: int | None) -> tuple[LmDataConfig, RunPlan]:
    handle = build_h100_ladder_sft_run(
        run_id=f"heldout-{size}",
        size=size,
        initialize_from=CHECKPOINTS[size],
        version="heldout-dev",
        replay_fraction=replay_fraction,
        steps=steps,
    )
    config = materialized_config(handle, PREFIX)
    trainer = config.trainer.trainer
    batch = trainer.train_batch_size
    assert batch == BATCH_SCHEDULE.batch_size_at_step(0), batch
    assert config.model.max_seq_len == CONTEXT
    assert config.trainer.data_seed is None and trainer.seed == 0
    start = config.data.mixture_start_step
    assert start is not None
    steps = trainer.num_train_steps - start
    return config.data, RunPlan(size, BATCH_SCHEDULE.global_data_offset_by_step(start), steps * batch)


def consumed(mixture: MixtureDataset, plan: RunPlan) -> list[tuple[str, int]]:
    indices = list(range(plan.first_index, plan.first_index + plan.sequences))
    items = []
    for start in range(0, len(indices), 65_536):
        items.extend(asyncio.run(mixture.get_batch(indices[start : start + 65_536])))
    return items


async def replay_spans(bucket: ReplayBucket, sequence: int) -> list[tuple[int, int]]:
    return await bucket.index.source_spans(bucket=bucket.bucket, start=sequence * CONTEXT, length=CONTEXT)


def merged_intervals(spans: list[tuple[int, int]]) -> tuple[np.ndarray, np.ndarray]:
    spans = sorted((s, s + n) for s, n in spans)
    starts, ends = [], []
    for s, e in spans:
        if starts and s <= ends[-1]:
            ends[-1] = max(ends[-1], e)
        else:
            starts.append(s)
            ends.append(e)
    return np.array(starts, dtype=np.int64), np.array(ends, dtype=np.int64)


def quotas(weights: dict[str, float], total: int, floor: int) -> dict[str, int]:
    """``floor`` docs per source plus ``total`` more apportioned by weight with largest remainders."""
    norm = sum(weights.values())
    targets = {name: total * weight / norm for name, weight in weights.items()}
    counts = {name: floor + int(target) for name, target in targets.items()}
    for name in sorted(targets, key=lambda n: targets[n] % 1, reverse=True)[
        : total + floor * len(weights) - sum(counts.values())
    ]:
        counts[name] += 1
    return counts


def flat_document_ends(cache: TreeCache) -> np.ndarray:
    """End token of every document in the cache's flat stream; document i starts at ends[i - 1] (0 for i = 0)."""
    offsets = cache._ensure_flat_field_offsets("input_ids")
    cache._flat_field_offsets.clear()
    return offsets[1:]


def verify(config: LmDataConfig, plan: RunPlan, items: list[tuple[str, int]], sft, replay) -> int:
    """Check sampled stand-in items against the real mixture's tokens; returns the number checked."""
    real = train_mixture(config)
    rng = random.Random(SEED)
    picks = sorted(rng.sample(range(len(items)), VERIFY_SEQUENCES))
    kinds = {items[p][0].split("|")[0] for p in picks}
    if "replay" not in kinds:
        picks[-1] = next(i for i, item in enumerate(items) if item[0].startswith("replay|"))
    examples = asyncio.run(real.get_batch([plan.first_index + p for p in picks]))
    for p, example in zip(picks, examples, strict=True):
        key, index = items[p]
        tokens = np.asarray(example.tokens)
        if key.startswith("sft|"):
            store = sft[key]
            docs = list(range(int(store.pack_starts[index]), int(store.pack_starts[index + 1])))
            cache = TreeCache.load(store.path, exemplar={"input_ids": np.zeros((0,), dtype=np.int32)})
            expected = np.concatenate([np.asarray(d["input_ids"]) for d in cache.get_batch_sync(docs)])[:CONTEXT]
        else:
            bucket = replay[key]
            spans = asyncio.run(replay_spans(bucket, index))
            cache = bucket.index.cache
            expected = np.concatenate(
                [asyncio.run(cache.get_flat_field_batch("input_ids", [s], n))[0] for s, n in spans]
            )
        n = len(expected)
        assert np.array_equal(
            tokens[:n], expected
        ), f"{plan.size} item {p} ({key}, {index}) does not match the real mixture"
        logger.info("verified %s sequence %d: %s %d (%d tokens)", plan.size, p, key, index, n)
    return len(picks)


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--replay-fraction", type=float, default=SFT_REPLAY_FRACTION, help="Replay share of the weights.")
    args = parser.parse_args()
    configure_coreweave_s3()
    tokenizer = load_tokenizer(SFT_TOKENIZER)
    bos, eos = tokenizer.bos_token_id, tokenizer.eos_token_id

    configs = {
        f"{size}-{label}": run_config(size, fraction, steps[size] if steps else None)
        for label, fraction, steps in (FULL_RECIPE, TENTH_RECIPE)
        for size in CHECKPOINTS
    }
    reference = configs["d1536-full"][0]
    for size, (config, plan) in configs.items():
        assert set(config.components) == set(reference.components), size
        logger.info("%s: %d sequences from global index %d", size, plan.sequences, plan.first_index)
    sft, replay = load_sources(reference, args.workers)

    streams = {}
    run_stats = {}
    for size, (config, plan) in configs.items():
        mixture = stand_in_mixture(config, sft, replay)
        items = consumed(mixture, plan)
        assert len(set(items)) == len(items), f"{size} repeats a sequence"
        streams[size] = items
        run_stats[size] = {
            "sequences": len(items),
            "sft_sequences": sum(k.startswith("sft|") for k, _ in items),
            "replay_sequences": sum(k.startswith("replay|") for k, _ in items),
        }
        logger.info("%s: %s", size, run_stats[size])
    longest = max(streams.values(), key=len)
    prefix_shared = all(longest[: len(items)] == items for items in streams.values())
    logger.info("all rungs read prefixes of the longest stream: %s", prefix_shared)

    union = set().union(*map(set, streams.values()))
    used_docs: dict[str, set[int]] = collections.defaultdict(set)
    replay_used: dict[str, list[tuple[int, int]]] = collections.defaultdict(list)
    replay_items = [(k, i) for k, i in union if k.startswith("replay|")]

    async def gather_spans():
        sem = asyncio.Semaphore(256)

        async def one(key, index):
            async with sem:
                return replay[key].path, await replay_spans(replay[key], index)

        return await asyncio.gather(*(one(k, i) for k, i in replay_items))

    for path, spans in asyncio.run(gather_spans()):
        replay_used[path].extend(spans)
    for key, index in union:
        if key.startswith("sft|"):
            store = sft[key]
            used_docs[key].update(range(int(store.pack_starts[index]), int(store.pack_starts[index + 1])))

    verified = verify(configs["d512-tenth"][0], configs["d512-tenth"][1], streams["d512-tenth"], sft, replay)

    out = fsspec.open(args.out, "w").open()
    rows = []

    def decode(ids: np.ndarray) -> str:
        body = ids.tolist()
        if body and body[0] == bos:
            body = body[1:]
        if body and body[-1] == eos:
            body = body[:-1]
        return tokenizer.decode(body)

    def emit(row: dict, ids: np.ndarray) -> None:
        out.write(json.dumps({**row, "text": decode(ids), "input_ids": ids.tolist()}, ensure_ascii=False) + "\n")
        rows.append(row)

    # The pooled component is one shuffled concatenation, so a store's sampling share is its share of packs.
    total_packs = sum(store.packs for store in sft.values())
    sft_weights = {key: store.packs / total_packs for key, store in sft.items()}
    sft_quota = quotas(sft_weights, SFT_PROPORTIONAL_DOCS, SFT_FLOOR_DOCS)
    shortfalls = {}
    length_table = {}
    for key, quota in sorted(sft_quota.items()):
        name = key.removeprefix("sft|")
        store = sft[key]
        rng = np.random.default_rng(int(hashlib.sha256(f"{SEED}/{name}".encode()).hexdigest()[:16], 16))
        eligible = np.flatnonzero((store.lengths >= MIN_TOKENS) & (store.lengths <= MAX_TOKENS))
        length_table[f"sft/{name}"] = {
            "documents": len(store.lengths),
            "eligible": len(eligible),
            "over_context": int((store.lengths > MAX_TOKENS).sum()),
        }
        picked = [int(d) for d in rng.permutation(eligible) if int(d) not in used_docs[key]][:quota]
        if len(picked) < quota:
            shortfalls[f"sft/{name}"] = (len(picked), quota)
        if not picked:
            continue
        cache = TreeCache.load(store.path, exemplar={"input_ids": np.zeros((0,), dtype=np.int32)})
        for doc, record in zip(picked, cache.get_batch_sync(picked), strict=True):
            ids = np.asarray(record["input_ids"])
            weight = (1 - args.replay_fraction) * sft_weights[key] / len(picked)
            emit({"set": f"sft/{name}", "id": f"{name}/{doc}", "tokens": len(ids), "weight": weight}, ids)

    replay_weights = collections.defaultdict(float)
    reference_weights = reference.train_weights
    assert isinstance(reference_weights, dict)
    for name, weight in reference_weights.items():
        if name.startswith(REPLAY_COMPONENT_PREFIX) and weight > 0:
            replay_weights[name] += weight
    replay_total = sum(replay_weights.values())
    replay_quota = {k: v for k, v in quotas(dict(replay_weights), REPLAY_DOCS, 0).items() if v}
    component_buckets = {b.component: b for b in replay.values()}
    for name, quota in sorted(replay_quota.items()):
        bucket = component_buckets[name]
        cache = bucket.index.cache
        ends = flat_document_ends(cache)
        used_starts, used_ends = merged_intervals(replay_used.get(bucket.path, []))
        rng = random.Random(f"{SEED}/{name}")
        picked, tries = [], 0
        while len(picked) < quota and tries < 50 * quota:
            tries += 1
            doc = rng.randrange(len(ends))
            start, end = (int(ends[doc - 1]) if doc else 0), int(ends[doc])
            if not MIN_TOKENS <= end - start <= MAX_TOKENS or doc in picked:
                continue
            i = int(np.searchsorted(used_starts, end, side="left"))
            if i > 0 and used_ends[i - 1] > start:
                continue
            picked.append(doc)
        if len(picked) < quota:
            shortfalls[f"replay/{name}"] = (len(picked), quota)
        for doc, record in zip(picked, cache.get_batch_sync(picked), strict=True):
            ids = np.asarray(record["input_ids"])
            weight = args.replay_fraction * replay_weights[name] / replay_total / len(picked)
            emit(
                {
                    "set": f"replay/{name.removeprefix(REPLAY_COMPONENT_PREFIX)}",
                    "id": f"{bucket.path}/{doc}",
                    "tokens": len(ids),
                    "weight": weight,
                },
                ids,
            )

    out.close()
    tokens = np.array([row["tokens"] for row in rows])
    summary = {
        "out": args.out,
        "context": CONTEXT,
        "documents": len(rows),
        "tokens": int(tokens.sum()),
        "token_quantiles": {q: int(np.quantile(tokens, q)) for q in (0.5, 0.9, 0.99, 1.0)},
        "documents_over": {t: int((tokens > t).sum()) for t in LENGTH_THRESHOLDS},
        "sft_documents": sum(row["set"].startswith("sft/") for row in rows),
        "replay_documents": sum(row["set"].startswith("replay/") for row in rows),
        "sources": len({row["set"] for row in rows}),
        "shortfalls": shortfalls,
        "excluded_sft_documents": sum(map(len, used_docs.values())),
        "excluded_replay_sequences": len(replay_items),
        "runs": run_stats,
        "rungs_share_one_stream": prefix_shared,
        "verified_sequences": verified,
        "sft_length_profile": length_table,
    }
    with fsspec.open(args.out.removesuffix(".jsonl") + ".summary.json", "w") as handle:
        handle.write(json.dumps(summary, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if k != "sft_length_profile"}, indent=1))


if __name__ == "__main__":
    main()
