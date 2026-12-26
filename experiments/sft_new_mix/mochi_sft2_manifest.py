# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Build and verify the Mochi SFT2 LmDataConfig manifest with a single swappable replay block.

Mix shares (80 / 10 / 10, carrying over Packed Snowball proportions):
- 80% new SFT pool (split proportionally by measured Mochi token count so every slice gets equal passes):
  phase3-pooled-nmax, phase3-terminal-bench, phase3-tb-science-lite, phase1-n31623,
  lean-arm3-goedel, lean-arm3-nemotron, bigmochi-trace-repair
- 10% decontaminated 10/05 SFT (216 stores; swappable between control and EOT-128009)
- 10% long-context replay block (the single open gate: 'v10-2' vs 'clean-books')

Verifies zero Snowball cache reuse, 262k packed sequences (BOS, EOT/EOS targets, loss masks,
zero cross-segment loss), and realized MixtureDataset schedule proportions.
"""

from __future__ import annotations

import json
import logging
import warnings
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace
from enum import StrEnum

import click
import draccus
import jax
import numpy as np
from haliax import Axis
from levanter.data.dataset import ListAsyncDataset
from levanter.data.mixture import MixtureDataset
from levanter.data.text.datasets import LmDataConfig
from levanter.store.cache import CacheCatalog, CacheCatalogEntry, CacheLedger
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath, prefix_join
from rolloutengine.chat_template import MARIN_CHAT_TEMPLATE

from experiments.post_training.sft_mixes import SERIALIZED_CHAT_FORMAT, SFT_MIX_TOKENIZER
from experiments.sft_new_mix.build_mochi_sft2_stores import (
    BOS_ID,
    EOS_ID,
    EOT_ID,
    PACK,
    SEQ_LEN,
    STORE_SUBDIRS,
)
from experiments.sft_new_mix.build_mochi_sft2_stores import (
    DEFAULT_OUTPUT_ROOT as DEFAULT_STORES_ROOT,
)
from experiments.sft_new_mix.mochi_sft2_clean_books_replay import (
    OUTPUT_RELATIVE as CLEAN_BOOKS_OUTPUT_RELATIVE,
)
from experiments.sft_new_mix.mochi_sft2_clean_books_replay import (
    replay_steps as clean_books_replay_steps,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


class ReplayVariant(StrEnum):
    V10_2 = "v10-2"
    CLEAN_BOOKS = "clean-books"
    RICARDO_CLEAN_BOOKS = "ricardo-clean-books"
    RICARDO_LEAN_REPAIR_BOOKS = "ricardo-lean-repair-books"


RICARDO_PHASE3_SUBDIRS = {
    "sft/mochisft2/phase3-pooled-nmax": STORE_SUBDIRS["sft/mochisft2/phase3-pooled-nmax"],
    "sft/mochisft2/phase3-terminal-bench": STORE_SUBDIRS["sft/mochisft2/phase3-terminal-bench"],
    "sft/mochisft2/phase3-tb-science-lite": STORE_SUBDIRS["sft/mochisft2/phase3-tb-science-lite"],
}
RICARDO_LEAN_REPAIR_SUBDIRS = {
    **RICARDO_PHASE3_SUBDIRS,
    "sft/mochisft2/lean-arm3-goedel": STORE_SUBDIRS["sft/mochisft2/lean-arm3-goedel"],
    "sft/mochisft2/lean-arm3-nemotron": STORE_SUBDIRS["sft/mochisft2/lean-arm3-nemotron"],
    "sft/mochisft2/bigmochi-trace-repair": STORE_SUBDIRS["sft/mochisft2/bigmochi-trace-repair"],
}


DEFAULT_OUTPUT_ROOT = "s3://marin-us-east-08a/marin/experiments/mochi-sft2/manifests"
DEFAULT_DECONTAM_1005_MANIFEST = "s3://marin-us-east-02a/marin/grug_sft/stores/1005-decontaminated-2026.12.08.json"
DEFAULT_V10_2_MANIFEST = "s3://marin-us-east-08a/marin/users/benfeuer/exp3-data-mix/2026.11.25-v10-1-balanced-toolconv/release-v10.1/data.json"
DEFAULT_CLEAN_BOOKS_PREFIX = "s3://marin-us-east-02a/marin"

MIXTURE_BLOCK_SIZE = 64_000
PACK_LOOKAHEAD = 128

NEW_SFT_SHARE = 0.80
RICARDO_TWO_COMPONENT_SHARE = 0.90
SFT_1005_SHARE = 0.10
REPLAY_SHARE = 0.10

FORBIDDEN_SNOWBALL_SUBSTRINGS = ("marin-rno2a", "sftscale134", "lean-snowball")

STORED_CHAT_FORMAT = {
    "type": "chat",
    "chat_template": MARIN_CHAT_TEMPLATE,
    "mask_user_turns": True,
    "pack": PACK,
    "slice_strategy": "raise",
}
TEXT_FORMAT = {"type": "text"}


def _default_clean_books_cache() -> str:
    store_step, _ = clean_books_replay_steps(prefix_join(DEFAULT_CLEAN_BOOKS_PREFIX, CLEAN_BOOKS_OUTPUT_RELATIVE))
    return store_step.output_path


def _cached_component(cache_dir: str, fmt: dict) -> dict:
    return {
        "type": "cached",
        "cache_dir": cache_dir,
        "flat_cache": True,
        "format": fmt,
        "pack": PACK,
        "pack_lookahead_window": PACK_LOOKAHEAD,
    }


def _load_ledgers_parallel(paths: dict[str, str], max_workers: int = 32) -> dict[str, CacheLedger]:
    ledgers: dict[str, CacheLedger] = {}
    with ThreadPoolExecutor(max_workers=min(max_workers, max(1, len(paths)))) as pool:
        futures = {pool.submit(CacheLedger.load, path): key for key, path in paths.items()}
        for fut in as_completed(futures):
            key = futures[fut]
            ledger = fut.result()
            if not ledger.is_finished:
                raise ValueError(f"Unfinished cache ledger for {key} at {paths[key]}")
            ledgers[key] = ledger
    return ledgers


def _extract_v10_replay_weights(v10_data: dict, replay_keys: list[str]) -> dict[str, float]:
    train_weights = v10_data["train_weights"]
    if isinstance(train_weights, dict):
        raw = {k: float(train_weights.get(k, 0.0)) for k in replay_keys}
    elif isinstance(train_weights, list) and train_weights:
        acc = dict.fromkeys(replay_keys, 0.0)
        for _, stage_w in train_weights:
            stage_sum = sum(float(stage_w.get(k, 0.0)) for k in replay_keys)
            if stage_sum > 0:
                for k in replay_keys:
                    acc[k] += float(stage_w.get(k, 0.0)) / stage_sum
        raw = {k: v / len(train_weights) for k, v in acc.items()}
    else:
        raise ValueError(f"Unexpected train_weights format in V10 manifest: {type(train_weights)}")
    total = sum(raw.values())
    if total <= 0:
        raise ValueError("Non-positive total replay weight in V10 manifest")
    return {k: v / total for k, v in raw.items()}


def _assert_no_snowball_path(label: str, path: str) -> None:
    if any(token in path for token in FORBIDDEN_SNOWBALL_SUBSTRINGS):
        raise ValueError(f"Forbidden Snowball cache path in {label}: {path}")


def _verify_no_snowball_caches(manifest: dict, catalog: CacheCatalog) -> None:
    """Assert zero paths reference Snowball caches."""
    for name, comp in manifest["components"].items():
        _assert_no_snowball_path(f"component {name}", comp.get("cache_dir", ""))
    for split_entries in catalog.splits.values():
        for name, entry in split_entries.items():
            _assert_no_snowball_path(f"catalog {name}", entry.cache_dir)


def _verify_packed_sequences(data: LmDataConfig, component_names: list[str], num_samples: int = 8) -> dict[str, dict]:
    """Decode real 262k packed sequences for each sampled component and verify BOS, EOT/EOS, and loss masks."""
    results: dict[str, dict] = {}
    for name in component_names:
        is_replay = name.startswith("replay/") or not name.startswith("sft/")
        is_chat = name.startswith("sft/mochisft2/")
        subset = replace(data, components={name: data.components[name]}, train_weights={name: 1.0})
        caches = subset.build_caches("train")
        dataset = subset.build_token_datasets(caches, Axis("position", SEQ_LEN), split="train")[name].as_sync_dataset()
        indices = np.linspace(0, len(dataset) - 1, num=min(num_samples, len(dataset)), dtype=int)
        counts: Counter[str] = Counter()
        for idx in indices:
            example = dataset[int(idx)]
            tokens = np.asarray(example.tokens)
            weights = np.asarray(example.loss_weight) > 0
            seg_pair = example.attn_mask.segment_ids
            if seg_pair is None:
                raise ValueError(f"Missing segment_ids in packed sequence for {name}")
            segments = np.asarray(seg_pair[0])
            same_seg = (segments[:-1] >= 0) & (segments[:-1] == segments[1:])
            cross_seg_loss = int(np.count_nonzero(weights[:-1] & ~same_seg)) + int(weights[-1])
            counts["sequences"] += 1
            counts["real_tokens"] += int(np.count_nonzero(segments >= 0))
            counts["loss_tokens"] += int(np.count_nonzero(weights))
            counts["cross_seg_loss"] += cross_seg_loss

            end = (segments >= 0) & np.r_[segments[:-1] != segments[1:], True]
            start = (segments >= 0) & np.r_[True, segments[:-1] != segments[1:]]
            counts["segments"] += int(np.count_nonzero(end))
            counts["bos_segments"] += int(np.count_nonzero(start & (tokens == BOS_ID)))
            if is_replay:
                eos_targets = (tokens[1:] == EOS_ID) & same_seg
                counts["eos_targets"] += int(np.count_nonzero(eos_targets))
                counts["unweighted_eos_targets"] += int(np.count_nonzero(eos_targets & ~weights[:-1]))
                counts["unterminated_segments"] += int(np.count_nonzero(end & (tokens != EOS_ID)))
            elif is_chat:
                eot_targets = (tokens[1:] == EOT_ID) & same_seg
                counts["eot_targets"] += int(np.count_nonzero(eot_targets))
                counts["weighted_eot_targets"] += int(np.count_nonzero(eot_targets & weights[:-1]))
                counts["end_eot_segments"] += int(np.count_nonzero(end & (tokens == EOT_ID)))
                counts["end_eos_segments"] += int(np.count_nonzero(end & (tokens == EOS_ID)))
        if counts["cross_seg_loss"] > 0:
            raise ValueError(f"Cross-segment loss leak detected in {name}: {counts['cross_seg_loss']}")
        if is_replay and counts["unweighted_eos_targets"] > 0:
            raise ValueError(f"Unweighted EOS targets in replay {name}: {counts['unweighted_eos_targets']}")
        if is_chat and counts["end_eos_segments"] > 0:
            raise ValueError(f"Chat component {name} ended with generic EOS 128001 instead of EOT 128009")
        results[name] = {
            **dict(counts),
            "fill_share": round(counts["real_tokens"] / (counts["sequences"] * SEQ_LEN), 5),
            "loss_share": round(counts["loss_tokens"] / max(1, counts["real_tokens"]), 5),
        }
    return results


def _realized_schedule_shares(data: LmDataConfig, *, updates: int, batch_size: int) -> dict[str, float]:
    data_key = jax.random.split(jax.random.PRNGKey(0), 4)[0]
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
    blocks, final_size = divmod(batch_size * updates, mixture.block_size)
    counts = mixture.sequence_counts_before_block(blocks)
    if final_size:
        partial = Counter(mixture.dataset_index[slot >> 16] for slot in mixture._get_block(blocks)[:final_size])
        for name, c in partial.items():
            counts[name] += c
    total = sum(counts.values())
    grouped: Counter[str] = Counter()
    for name, c in counts.items():
        if name.startswith("sft/mochisft2/"):
            grouped[name] += c
        elif name.startswith("sft/1005/"):
            grouped["sft/1005/*"] += c
        else:
            grouped["replay/*"] += c
    return {k: round(v / total, 5) for k, v in sorted(grouped.items())}


@click.command()
@click.option("--replay-variant", type=click.Choice([v.value for v in ReplayVariant]), required=True)
@click.option("--stores-root", default=DEFAULT_STORES_ROOT)
@click.option("--output-root", default=DEFAULT_OUTPUT_ROOT)
@click.option("--decontam-1005-manifest", default=DEFAULT_DECONTAM_1005_MANIFEST)
@click.option("--v10-2-manifest", default=DEFAULT_V10_2_MANIFEST)
@click.option("--clean-books-cache", default=None)
@click.option("--updates", type=int, default=5240)
@click.option("--batch-size", type=int, default=32)
@click.option("--verify-samples", type=int, default=8)
def main(
    replay_variant: str,
    stores_root: str,
    output_root: str,
    decontam_1005_manifest: str,
    v10_2_manifest: str,
    clean_books_cache: str | None,
    updates: int,
    batch_size: int,
    verify_samples: int,
) -> None:
    configure_coreweave_s3()
    variant = ReplayVariant(replay_variant)
    out_dir = prefix_join(output_root, variant.value)
    no_1005 = variant in (ReplayVariant.RICARDO_CLEAN_BOOKS, ReplayVariant.RICARDO_LEAN_REPAIR_BOOKS)

    if variant == ReplayVariant.RICARDO_CLEAN_BOOKS:
        active_subdirs = RICARDO_PHASE3_SUBDIRS
    elif variant == ReplayVariant.RICARDO_LEAN_REPAIR_BOOKS:
        active_subdirs = RICARDO_LEAN_REPAIR_SUBDIRS
    else:
        active_subdirs = STORE_SUBDIRS
    new_sft_share = RICARDO_TWO_COMPONENT_SHARE if no_1005 else NEW_SFT_SHARE
    new_sft_paths = {comp: prefix_join(stores_root, f"{subdir}/train") for comp, subdir in active_subdirs.items()}

    s1005_stores: dict[str, dict] = {}
    s1005_total_packed = 0
    all_sft_paths = dict(new_sft_paths)
    if not no_1005:
        s1005_raw = json.loads(StoragePath(decontam_1005_manifest).read_text())
        s1005_stores = s1005_raw["stores"]
        s1005_total_packed = sum(int(rec["packed_sequences"]) for rec in s1005_stores.values())
        for name, rec in sorted(s1005_stores.items()):
            all_sft_paths[f"sft/1005/{name}"] = prefix_join(rec["cache_path"], "train")

    logger.info("Loading %d SFT cache ledgers...", len(all_sft_paths))
    sft_ledgers = _load_ledgers_parallel(all_sft_paths)

    components: dict[str, dict] = {}
    weights: dict[str, float] = {}
    catalog_entries: dict[str, CacheCatalogEntry] = {}

    # New SFT pool split proportionally by unique Mochi tokens (80% in 3-block mix, 90% in 2-component mix)
    new_sft_tokens = {comp: int(sft_ledgers[comp].field_counts["input_ids"]) for comp in new_sft_paths}
    new_sft_total = sum(new_sft_tokens.values())
    slice_summary: dict[str, dict] = {}
    for comp, split_path in new_sft_paths.items():
        ledger = sft_ledgers[comp]
        w = new_sft_share * (new_sft_tokens[comp] / new_sft_total)
        components[comp] = _cached_component(split_path, STORED_CHAT_FORMAT)
        weights[comp] = w
        catalog_entries[comp] = CacheCatalogEntry(cache_dir=split_path, ledger=ledger)
        slice_summary[comp] = {
            "rows": int(ledger.total_num_rows),
            "unique_tokens": new_sft_tokens[comp],
            "weight": round(w, 6),
        }

    # 10% decontaminated 10/05 SFT (omitted in the 2-component ricardo-clean-books mix)
    if s1005_stores:
        s1005_rows = 0
        s1005_tokens = 0
        for name, rec in sorted(s1005_stores.items()):
            comp = f"sft/1005/{name}"
            split_path = all_sft_paths[comp]
            ledger = sft_ledgers[comp]
            w = SFT_1005_SHARE * (int(rec["packed_sequences"]) / s1005_total_packed)
            components[comp] = _cached_component(split_path, SERIALIZED_CHAT_FORMAT)
            weights[comp] = w
            catalog_entries[comp] = CacheCatalogEntry(cache_dir=split_path, ledger=ledger)
            s1005_rows += int(ledger.total_num_rows)
            s1005_tokens += int(ledger.field_counts["input_ids"])
        slice_summary["sft/1005/*"] = {
            "components": len(s1005_stores),
            "rows": s1005_rows,
            "unique_tokens": s1005_tokens,
            "weight": SFT_1005_SHARE,
        }

    # 10% swappable replay block
    replay_sample_comp: str
    if variant == ReplayVariant.V10_2:
        v10_raw = json.loads(StoragePath(v10_2_manifest).read_text())
        v10_catalog = CacheCatalog.load(v10_raw["cache_catalog"])
        replay_keys = sorted(k for k in v10_raw["components"] if not k.startswith("sft/"))
        rel_weights = _extract_v10_replay_weights(v10_raw, replay_keys)
        replay_rows = 0
        replay_tokens = 0
        for key in replay_keys:
            entry = v10_catalog.entry("train", key)
            if entry is None:
                raise ValueError(f"Missing V10.2 catalog entry for {key}")
            components[key] = _cached_component(entry.cache_dir, TEXT_FORMAT)
            weights[key] = REPLAY_SHARE * rel_weights[key]
            catalog_entries[key] = entry
            replay_rows += int(entry.ledger.total_num_rows)
            replay_tokens += int(entry.ledger.field_counts["input_ids"])
        replay_sample_comp = max(replay_keys, key=rel_weights.__getitem__)
        slice_summary["replay/v10-2"] = {
            "components": len(replay_keys),
            "rows": replay_rows,
            "unique_tokens": replay_tokens,
            "weight": REPLAY_SHARE,
        }
    else:
        replay_key = "replay/clean-books"
        books_path = clean_books_cache or _default_clean_books_cache()
        ledger = CacheLedger.load(books_path)
        if not ledger.is_finished:
            raise ValueError(f"Clean books replay ledger not finished at {books_path}")
        components[replay_key] = _cached_component(books_path, TEXT_FORMAT)
        weights[replay_key] = REPLAY_SHARE
        catalog_entries[replay_key] = CacheCatalogEntry(cache_dir=books_path, ledger=ledger)
        replay_sample_comp = replay_key
        slice_summary["replay/clean-books"] = {
            "components": 1,
            "rows": int(ledger.total_num_rows),
            "unique_tokens": int(ledger.field_counts["input_ids"]),
            "weight": REPLAY_SHARE,
        }

    catalog_path = prefix_join(out_dir, "cache_catalog.json")
    catalog = CacheCatalog(splits={"train": catalog_entries})
    manifest = {
        "tokenizer": SFT_MIX_TOKENIZER,
        "cache_dir": None,
        "cache_catalog": catalog_path,
        "components": components,
        "train_weights": weights,
        "auto_build_caches": False,
        "shuffle": True,
        "block_cross_document_attention": True,
        "mixture_block_size": MIXTURE_BLOCK_SIZE,
        "stop_strategy": "restart",
    }

    _verify_no_snowball_caches(manifest, catalog)
    StoragePath(out_dir).mkdirs()
    StoragePath(catalog_path).write_text(catalog.to_json())
    manifest_path = prefix_join(out_dir, "data.json")
    StoragePath(manifest_path).write_text(json.dumps(manifest, sort_keys=True))

    data = draccus.decode(LmDataConfig, manifest)
    sample_comps = [*new_sft_paths.keys(), replay_sample_comp]
    if s1005_stores:
        sample_comps.insert(-1, "sft/1005/nemotron_sft_v3/math_v3/train")
    packed_checks = _verify_packed_sequences(data, sample_comps, num_samples=verify_samples)
    realized = _realized_schedule_shares(data, updates=updates, batch_size=batch_size)

    receipt = {
        "replay_variant": variant.value,
        "manifest_path": manifest_path,
        "cache_catalog_path": catalog_path,
        "component_count": len(components),
        "new_sft_total_tokens": new_sft_total,
        "slices": slice_summary,
        "schedule_eval": {"updates": updates, "batch_size": batch_size, "realized_shares": realized},
        "packed_sequence_checks": packed_checks,
    }
    (StoragePath(out_dir) / "verification_receipt.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    logger.info("Mochi SFT2 manifest (%s) verified:\n%s", variant.value, json.dumps(receipt, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
