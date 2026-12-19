# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Create a Packed manifest whose replay caches change but whose schedule stays identical."""

import difflib
import json
from dataclasses import replace

import click
import draccus
from haliax import Axis
from levanter.data.text.datasets import LmDataConfig
from levanter.store.cache import CacheCatalog, CacheCatalogEntry, CacheLedger
from rigging.filesystem.storage_path import StoragePath, prefix_join

from experiments.sft_new_mix.packed_longctx_control import CONTEXT, CONTROL, replay_mask_counts, schedule_counts


def selected_ledger(ledger: CacheLedger, shards: list[str]) -> CacheLedger:
    """Use a subset of the existing physical shards under the same cache root."""
    selected = set(shards)
    names = [name for name in ledger.finished_shards if name in selected]
    return replace(
        ledger,
        finished_shards=names,
        total_num_rows=sum(ledger.shard_rows[name] for name in names),
        shard_rows={name: ledger.shard_rows[name] for name in names},
        field_counts={"input_ids": sum(ledger.field_counts_by_shard[name]["input_ids"] for name in names)},
        field_counts_by_shard={name: ledger.field_counts_by_shard[name] for name in names},
    )


def replay_entries(cache_path: str, coverage: dict[str, int]) -> dict[str, CacheCatalogEntry]:
    """Distribute clean shards in proportion to the control's realized replay allocation."""
    ledger = CacheLedger.load(cache_path)
    shard_sizes = {name: ledger.field_counts_by_shard[name]["input_ids"] for name in ledger.finished_shards}
    active = {name: positions for name, positions in coverage.items() if positions}
    if len(shard_sizes) < len(active):
        raise ValueError(f"Cannot assign {len(shard_sizes)} nonempty shards to {len(active)} active replay slots")
    assignments: dict[str, list[str]] = {name: [] for name in active}
    tokens = dict.fromkeys(active, 0)
    for shard, size in sorted(shard_sizes.items(), key=lambda item: (-item[1], item[0])):
        slot = min(active, key=lambda name: (tokens[name] / active[name], -active[name], name))
        assignments[slot].append(shard)
        tokens[slot] += size
    if any(tokens[name] < active[name] for name in active):
        raise ValueError("At least one active replay cache has fewer source tokens than assigned training positions")
    active_entries = {
        name: CacheCatalogEntry(cache_path, selected_ledger(ledger, shards)) for name, shards in assignments.items()
    }
    allocated_tokens = sum(entry.ledger.field_counts["input_ids"] for entry in active_entries.values())
    if allocated_tokens != ledger.field_counts["input_ids"]:
        raise ValueError("The active replay slots do not cover the clean store exactly once")
    # Levanter opens caches even for positive-weight slots that round to zero samples.
    # A single valid shard keeps those entries readable without changing the schedule.
    inactive = CacheCatalogEntry(cache_path, selected_ledger(ledger, [min(shard_sizes, key=shard_sizes.__getitem__)]))
    return {name: active_entries[name] if positions else inactive for name, positions in coverage.items()}


def json_text(value: object) -> str:
    return json.dumps(value, indent=2, sort_keys=True) + "\n"


def write_diff(path: str, control: str, variant: str) -> None:
    diff = difflib.unified_diff(
        control.splitlines(keepends=True),
        variant.splitlines(keepends=True),
        fromfile="packed-control",
        tofile="packed-longctx",
    )
    StoragePath(path).write_text("".join(diff))


@click.command()
@click.option("--store", required=True, help="Completed Datakit Levanter replay cache.")
@click.option("--output", required=True, help="Regional manifest and receipt directory.")
def main(store: str, output: str) -> None:
    """Replace the control cache paths, validate the replay packs, and publish the config diff."""
    original = json.loads(StoragePath(CONTROL).read_text())
    control = draccus.decode(LmDataConfig, original)
    data = json.loads(json_text(original))
    control_catalog = CacheCatalog.load(original["cache_catalog"])
    positions = schedule_counts(control)
    replay = {name: count for name, count in positions.items() if not name.startswith("sft/")}
    entries = replay_entries(store, replay)
    data["cache_catalog"] = prefix_join(output, "cache_catalog.json")
    for name in replay:
        data["components"][name]["cache_dir"] = entries[name].cache_dir

    updated_catalog = CacheCatalog(
        splits={**control_catalog.splits, "train": {**control_catalog.splits["train"], **entries}}
    )
    variant = draccus.decode(LmDataConfig, data)
    if schedule_counts(variant) != positions:
        raise ValueError("Variant changed the realized component allocation")
    reverted = {
        **data,
        "cache_catalog": original["cache_catalog"],
        "components": {
            name: {**config, "cache_dir": original["components"][name]["cache_dir"]} if name in replay else config
            for name, config in data["components"].items()
        },
    }
    if reverted != original:
        raise ValueError("Variant changed fields outside the replay cache references")

    updated_catalog.write(data["cache_catalog"])
    active = {name: count for name, count in replay.items() if count}
    active_data = replace(
        variant,
        components={name: variant.components[name] for name in active},
        train_weights={name: 1.0 for name in active},
    )
    caches = active_data.build_caches("train")
    datasets = active_data.build_token_datasets(caches, Axis("position", CONTEXT), split="train")
    coverage = {name: len(dataset.as_sync_dataset()) for name, dataset in datasets.items()}
    if any(coverage[name] * CONTEXT < active[name] for name in active):
        raise ValueError("At least one replay cache would wrap during the Packed run")

    selected = sorted(active, key=active.__getitem__, reverse=True)[:4]
    masks = replay_mask_counts(variant, selected, 2)
    if (
        masks["sequences"] < 8
        or not masks["eos_targets"]
        or masks["eos_targets"] != masks["segments"]
        or masks["bos_segments"] != masks["segments"]
        or any(masks[name] for name in ("incorrect_weights", "unweighted_eos_targets", "unterminated_segments"))
    ):
        raise ValueError(f"Failed packed replay verification: {masks}")
    summary = {
        "control_manifest": CONTROL,
        "replay_scheduled_positions": sum(active.values()),
        "replay_unique_store_tokens": sum(entries[name].ledger.field_counts["input_ids"] for name in active),
        "replay_documents": sum(entries[name].ledger.total_num_rows for name in active),
        "replay_positions_by_component": replay,
        "available_packed_sequences_by_active_component": coverage,
        "packed_samples": masks,
    }
    StoragePath(prefix_join(output, "summary.json")).write_text(json_text(summary))
    write_diff(prefix_join(output, "data.diff"), json_text(original), json_text(data))
    StoragePath(prefix_join(output, "data.json")).write_text(json_text(data))
    counts = {
        key: summary[key] for key in ("replay_scheduled_positions", "replay_unique_store_tokens", "replay_documents")
    }
    click.echo("packed_longctx_manifest " + json.dumps({**counts, "packed_samples": masks}))


if __name__ == "__main__":
    main()
