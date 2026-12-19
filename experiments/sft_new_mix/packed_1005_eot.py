# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Re-tokenize the Packed 10/05 serialized chat with its existing final EOT."""

import json
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass, replace
from functools import lru_cache

import click
import draccus
import numpy as np
from fray.types import ResourceConfig
from haliax import Axis
from levanter.data.text._batch_tokenizer import BatchTokenizer
from levanter.data.text.datasets import LmDataConfig
from levanter.store.cache import CacheCatalog, CacheCatalogEntry, TreeCache
from levanter.tokenizers import load_tokenizer
from marin.processing.tokenize.store_builder import build_from_datasets, write_stats_json
from rigging.filesystem.storage_path import StoragePath, prefix_join
from zephyr.context import ZephyrContext
from zephyr.dataset import Dataset

from experiments.post_training.sft_mixes import SERIALIZED_CHAT_FORMAT, SFT_MIX_TOKENIZER
from experiments.sft_new_mix.packed_longctx_control import CONTEXT, CONTROL, schedule_counts
from experiments.sft_new_mix.packed_longctx_manifest import json_text, selected_ledger, write_diff

SOURCE_PREFIX = "sft/1005/"
BOS = 128000
EOT = 128009
LEGACY_END = (EOT, 220, 128001)
TOKEN_EXEMPLAR = {"input_ids": np.zeros(0, dtype=np.int32)}
READ_BATCH = 16
MAX_WORKERS = 128


@dataclass(frozen=True)
class ChatShard:
    component: str
    cache_dir: str
    start: int
    stop: int


@lru_cache(maxsize=1)
def chat_tokenizer() -> BatchTokenizer:
    """Configure the standard encoder to keep the terminator in rendered chat."""
    tokenizer = load_tokenizer(SFT_MIX_TOKENIZER)
    return BatchTokenizer(tokenizer, enforce_eos=False, long_string_workaround=True)


def reencode_shard(shard: ChatShard) -> Iterator[dict[str, list[int]]]:
    """Recover rendered text from the preserved 10/05 row, and encode it afresh."""
    cache = TreeCache.load(shard.cache_dir, TOKEN_EXEMPLAR)
    processor = chat_tokenizer()
    for start in range(shard.start, shard.stop, READ_BATCH):
        rows = cache.get_batch_sync(range(start, min(start + READ_BATCH, shard.stop)))
        rendered = []
        for row in rows:
            ids = row["input_ids"]
            if ids[0] != BOS or tuple(ids[-3:]) != LEGACY_END:
                raise ValueError(f"Unexpected legacy boundary in {shard.component} near row {start}")
            rendered.append({"text": processor.tokenizer.decode(ids[1:-2].tolist())})
        for offset, (old, new) in enumerate(zip(rows, processor(rendered), strict=True)):
            if not np.array_equal(old["input_ids"][:-2], new["input_ids"]):
                raise ValueError(f"Body token parity failed in {shard.component} at row {start + offset}")
            yield new


def validate_packs(manifest: LmDataConfig, names: list[str]) -> dict[str, int]:
    """Audit EOT targets, assistant-only weights, and segment crossings in real packs."""
    audit = replace(manifest, components={name: manifest.components[name] for name in names}, train_weights=None)
    caches = audit.build_caches("train")
    datasets = audit.build_token_datasets(caches, Axis("position", CONTEXT), split="train")
    prefix = np.asarray(SERIALIZED_CHAT_FORMAT["assistant_prefix"])
    counts: Counter[str] = Counter()
    for dataset in datasets.values():
        samples = dataset.as_sync_dataset()
        for index in (0, len(samples) - 1):
            sample = samples[index]
            ids = np.asarray(sample.tokens)
            weights = np.asarray(sample.loss_weight) > 0
            segment_pair = sample.attn_mask.segment_ids
            if segment_pair is None:
                raise ValueError("The Packed SFT slice must carry segment IDs")
            segments = np.asarray(segment_pair[0])
            starts = np.flatnonzero((segments >= 0) & np.r_[True, segments[:-1] != segments[1:]])
            ends = np.flatnonzero((segments >= 0) & np.r_[segments[:-1] != segments[1:], True])
            if np.any(ids[ends] != EOT) or not np.all(weights[ends - 1]) or np.any(weights[ends]):
                raise ValueError("Packed conversations must supervise their final EOT with no cross-boundary loss")
            for start, end in zip(starts, ends, strict=True):
                headers = np.flatnonzero(ids[start : end + 1] == prefix[0]) + start
                for header, stop in zip(headers, np.r_[headers[1:], end + 1], strict=True):
                    assistant = np.array_equal(ids[header : header + len(prefix)], prefix)
                    if not assistant and np.any(weights[header - 1 : stop - 1]):
                        raise ValueError("Packed 10/05 has loss on a non-assistant turn")
                    if assistant:
                        if ids[stop - 1] != EOT or not weights[stop - 2]:
                            raise ValueError("An assistant turn is missing its supervised EOT")
                        counts["assistant_eot_targets"] += 1
            counts["sequences"] += 1
            counts["conversation_eot_targets"] += len(ends)
    if counts["sequences"] < 8 or not counts["conversation_eot_targets"]:
        raise ValueError(f"Too few real Packed examples in the EOT audit: {counts}")
    return dict(counts)


@click.command()
@click.option("--output", required=True, help="Regional destination for the cache, manifest, and audit.")
def main(output: str) -> None:
    """Preserve the decontaminated row order and republish only the 10/05 cache refs."""
    original = json.loads(StoragePath(CONTROL).read_text())
    control = draccus.decode(LmDataConfig, original)
    catalog = CacheCatalog.load(original["cache_catalog"])
    train = catalog.splits["train"]
    source = {name: entry for name, entry in train.items() if name.startswith(SOURCE_PREFIX)}
    shards = []
    for name, entry in sorted(source.items()):
        start = 0
        for shard_name in entry.ledger.finished_shards:
            stop = start + entry.ledger.shard_rows[shard_name]
            if stop > start:
                shards.append(ChatShard(name, entry.cache_dir, start, stop))
            start = stop
        if start != entry.ledger.total_num_rows:
            raise ValueError(f"Shard row offsets do not match the control ledger for {name}")
    if len(source) != 216 or not shards:
        raise ValueError("Expected the complete 216-component Packed 10/05 slice")
    context = ZephyrContext(name="packed-1005-eot", resources=ResourceConfig(cpu=2, ram="12g"), max_workers=MAX_WORKERS)
    cache_path = prefix_join(output, "cache")
    dataset = Dataset.from_list(shards).flat_map(reencode_shard)
    ledger = build_from_datasets(ctx=context, dataset=dataset, output_path=cache_path, batch_size=READ_BATCH)
    _, stats = write_stats_json(cache_path, ledger)
    if len(ledger.finished_shards) != len(shards):
        raise ValueError("The EOT build changed the 10/05 shard count")
    ledger = replace(ledger, finished_shards=sorted(ledger.finished_shards))

    by_component = {name: [] for name in source}
    for index, shard in enumerate(shards):
        name = f"part-{index:05d}-of-{len(shards):05d}"
        if ledger.shard_rows[name] != shard.stop - shard.start:
            raise ValueError(f"The EOT build changed the row count of shard {name}")
        by_component[shard.component].append(name)
    updated = dict(train)
    for name, entries in by_component.items():
        pinned = selected_ledger(ledger, entries)
        old = source[name].ledger
        if pinned.total_num_rows != old.total_num_rows:
            raise ValueError(f"The EOT build changed the row count of {name}")
        if pinned.field_counts["input_ids"] != old.field_counts["input_ids"] - 2 * old.total_num_rows:
            raise ValueError(f"The EOT build changed tokens outside the original two-token suffix of {name}")
        updated[name] = CacheCatalogEntry(cache_path, pinned)

    data = json.loads(json_text(original))
    data["cache_catalog"] = prefix_join(output, "cache_catalog.json")
    for name in source:
        data["components"][name]["cache_dir"] = cache_path
    variant = draccus.decode(LmDataConfig, data)
    positions = schedule_counts(control)
    if schedule_counts(variant) != positions:
        raise ValueError("The EOT build changed the Packed mixture schedule")
    CacheCatalog(splits={**catalog.splits, "train": updated}).write(data["cache_catalog"])
    active = sorted(source, key=positions.__getitem__, reverse=True)[:4]
    packed = validate_packs(variant, active)
    summary = {**stats, **packed, "scheduled_1005_positions": sum(positions[name] for name in source)}
    StoragePath(prefix_join(output, "summary.json")).write_text(json_text(summary))
    write_diff(prefix_join(output, "data.diff"), json_text(original), json_text(data))
    StoragePath(prefix_join(output, "data.json")).write_text(json_text(data))
    click.echo("packed_1005_eot " + json.dumps(summary))


if __name__ == "__main__":
    main()
