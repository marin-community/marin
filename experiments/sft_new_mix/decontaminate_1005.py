# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Drop evaluation-contaminated conversations from 10/05-format SFT stores.

The decontamination scan of the 10/05 stores wrote a drop list: one row per (store, shard, row,
evaluation record) pair, where ``row`` is the position of a conversation in that shard of the store.
This script copies every store that has drop rows into a new store without those conversations and
writes a manifest in the layout of the 10/05 manifest. A store with no drop rows keeps its record.

A drop row is a position in the store that was scanned. A store whose ``cache_path`` differs from
the scanned manifest holds other rows at those positions, so the script stops when such a store has
drop rows. Drop rows for a store that the input manifest leaves out are ignored.

Print the plan without reading or writing a store::

    uv run python experiments/sft_new_mix/decontaminate_1005.py --dry-run

Copy the stores and write the manifest::

    uv run python experiments/sft_new_mix/decontaminate_1005.py --manifest-output <path>.json
"""

import argparse
import hashlib
import json
import logging
from collections.abc import Iterator, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from fray.types import ResourceConfig
from haliax import Axis
from levanter.data.text.datasets import PackedTokenDataset
from levanter.store.cache import CacheLedger, TreeCache, consolidate_shard_cache_ledgers, write_levanter_cache
from levanter.store.tree_store import TreeStore
from marin.execution.artifact import read_artifact
from marin.execution.step_runner import StepRunner
from marin.execution.step_spec import StepSpec
from marin.processing.tokenize.store_builder import LevanterSplitStats, LevanterStoreData
from rigging.filesystem.storage_path import StoragePath, prefix_join
from rigging.log_setup import configure_logging
from zephyr.context import ZephyrContext
from zephyr.dataset import Dataset

from experiments.grug.moe_hero_ep.launch_hero_sft import SFT_STORES_MANIFEST, SftStore

logger = logging.getLogger(__name__)

DROP_LIST = "s3://marin-us-east-02a/marin/analysis/contam_report/sft_full_ab_step400407/verified_pairs.parquet"
SPLIT = "train"
STEP_PREFIX = "datakit/decontaminated-store/sft"
TOKEN_FIELD = "input_ids"
TOKEN_EXEMPLAR = {TOKEN_FIELD: np.zeros(0, dtype=np.int32)}
READ_ROWS = 64
WRITE_BATCH_ROWS = 256
MAX_SHARD_WORKERS = 64
SHARD_WORKER_RESOURCES = ResourceConfig(cpu=2, ram="16g", disk="5g")

DropRows = Mapping[str, Mapping[str, frozenset[int]]]
"""Dropped row positions by store name, then by shard name."""


def read_drop_rows(path: str) -> dict[str, dict[str, frozenset[int]]]:
    """Read the distinct (store, shard, row) positions of a drop list."""
    with StoragePath(path).open("rb") as stream:
        table = pq.read_table(stream, columns=["store", "shard", "row"])
    rows: dict[str, dict[str, set[int]]] = {}
    for store, shard, row in zip(*(table[column].to_pylist() for column in table.column_names), strict=True):
        rows.setdefault(store, {}).setdefault(shard, set()).add(row)
    return {store: {shard: frozenset(dropped) for shard, dropped in shards.items()} for store, shards in rows.items()}


def read_stores(manifest: str) -> tuple[dict, dict[str, SftStore]]:
    """Read a 10/05-format store manifest: its whole JSON object and its typed store records."""
    raw = json.loads(StoragePath(manifest).read_text())
    return raw, {name: SftStore(**record) for name, record in raw["stores"].items()}


def contaminated_stores(
    stores: Mapping[str, SftStore], scanned: Mapping[str, SftStore], drop_rows: DropRows
) -> dict[str, Mapping[str, frozenset[int]]]:
    """The drop rows of every manifest store that has them, after checking that each store was scanned."""
    contaminated = {name: drop_rows[name] for name in stores if name in drop_rows}
    unscanned = sorted(
        name for name in contaminated if name not in scanned or stores[name].cache_path != scanned[name].cache_path
    )
    if unscanned:
        raise ValueError(
            f"The drop list does not describe these stores, because their cache paths differ from the scanned "
            f"manifest: {unscanned}. Scan them again before decontamination."
        )
    return contaminated


def _drop_rows_digest(shards: Mapping[str, frozenset[int]]) -> str:
    canonical = json.dumps({shard: sorted(rows) for shard, rows in sorted(shards.items())})
    return hashlib.sha256(canonical.encode()).hexdigest()


def kept_rows(shard_path: str, dropped: frozenset[int]) -> Iterator[dict[str, np.ndarray]]:
    """Yield the conversations of one store shard in order, without the dropped positions."""
    store = TreeStore.open(TOKEN_EXEMPLAR, shard_path, mode="r", cache_metadata=True)
    kept = [row for row in range(len(store)) if row not in dropped]
    for start in range(0, len(kept), READ_ROWS):
        yield from store.get_batch_sync(kept[start : start + READ_ROWS])


@dataclass(frozen=True)
class ShardCopy:
    source: str
    destination: str
    dropped: frozenset[int]


def _copy_shard(copy: ShardCopy) -> str:
    if not StoragePath(prefix_join(copy.destination, ".success")).exists():
        written = write_levanter_cache(
            kept_rows(copy.source, copy.dropped), copy.destination, metadata={}, batch_size=WRITE_BATCH_ROWS
        )
        if written["count"] == 0:
            raise ValueError(f"Every conversation of {copy.source} is in the drop list")
    return copy.destination


def decontaminate_store(source_cache: str, output_cache: str, shards: Mapping[str, frozenset[int]]) -> CacheLedger:
    """Copy one store shard by shard without its dropped conversations, keeping shard names and row order."""
    source_split = prefix_join(source_cache, SPLIT)
    output_split = prefix_join(output_cache, SPLIT)
    source = CacheLedger.load(source_split)
    unknown = sorted(set(shards) - set(source.shard_rows))
    if unknown:
        raise ValueError(f"The drop list names shards that {source_cache} does not have: {unknown}")
    for shard, rows in shards.items():
        if max(rows) >= source.shard_rows[shard] or min(rows) < 0:
            raise ValueError(f"The drop list names rows outside {shard} of {source_cache}")

    copies = [
        ShardCopy(prefix_join(source_split, shard), prefix_join(output_split, shard), shards.get(shard, frozenset()))
        for shard in source.shard_rows
    ]
    ctx = ZephyrContext(
        resources=SHARD_WORKER_RESOURCES,
        max_workers=min(MAX_SHARD_WORKERS, len(copies)),
        name="decontaminate-sft-store",
    )
    written = ctx.execute(Dataset.from_list(copies).map(_copy_shard)).results
    ledger = consolidate_shard_cache_ledgers(written, output_split, TOKEN_EXEMPLAR)

    expected = source.total_num_rows - sum(len(rows) for rows in shards.values())
    if ledger.total_num_rows != expected:
        raise ValueError(f"{output_cache} holds {ledger.total_num_rows} conversations, expected {expected}")
    return ledger


def decontaminate_step(name: str, store: SftStore, shards: Mapping[str, frozenset[int]]) -> StepSpec:
    """The step that writes the decontaminated copy of one store."""

    def _fn(output_path: str) -> LevanterStoreData:
        ledger = decontaminate_store(store.cache_path, output_path, shards)
        stats = LevanterSplitStats(
            path=prefix_join(output_path, SPLIT),
            total_elements=ledger.total_num_rows,
            total_tokens=ledger.field_counts[TOKEN_FIELD],
        )
        return LevanterStoreData(
            cache_path=output_path,
            splits={SPLIT: stats},
            source_dirs=[{SPLIT: prefix_join(store.cache_path, SPLIT)}],
            tokenizer=store.tokenizer,
        )

    return StepSpec(
        name=f"{STEP_PREFIX}/{name}",
        fn=_fn,
        hash_attrs={"source_cache_path": store.cache_path, "drop_rows_sha256": _drop_rows_digest(shards)},
    )


def _packed_sequences(cache_path: str, max_length: int) -> int:
    cache = TreeCache.load(prefix_join(cache_path, SPLIT), TOKEN_EXEMPLAR)
    packed = PackedTokenDataset(
        cache, Axis("position", max_length), max_segments_per_example=max_length, slice_strategy="left"
    )
    return len(packed.as_sync_dataset())


def decontaminated_record(store: SftStore, step: StepSpec) -> SftStore:
    """The manifest record of a decontaminated store, with its sequences packed again."""
    built = read_artifact(step.output_path, LevanterStoreData)
    return SftStore(
        built.cache_path, store.tokenizer, store.max_length, _packed_sequences(built.cache_path, store.max_length)
    )


def decontaminated_manifest(
    raw: Mapping, source_manifest: str, drop_list: str, replaced: Mapping[str, SftStore]
) -> dict:
    """The input manifest with the decontaminated stores in place and a record of the drop list."""
    stores = {name: asdict(replaced[name]) if name in replaced else record for name, record in raw["stores"].items()}
    return {
        **raw,
        "stores": stores,
        "decontamination": {
            "source_manifest": Path(source_manifest).name,
            "drop_list": drop_list,
            "stores": sorted(replaced),
        },
    }


def describe_plan(
    stores: Mapping[str, SftStore], drop_rows: DropRows, contaminated: Mapping[str, Mapping[str, frozenset[int]]]
) -> str:
    dropped = {name: sum(len(rows) for rows in shards.values()) for name, shards in contaminated.items()}
    absent = sorted(set(drop_rows) - set(stores))
    lines = [
        f"{len(stores)} stores: copy {len(contaminated)} without {sum(dropped.values())} conversations, "
        f"keep {len(stores) - len(contaminated)}.",
        *(
            f"  drop {count:>6} conversations in {len(contaminated[name]):>3} shards of {name}"
            for name, count in sorted(dropped.items(), key=lambda item: -item[1])
        ),
    ]
    if absent:
        lines.append(f"The drop list also names {len(absent)} stores that the manifest leaves out: {absent}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", default=str(SFT_STORES_MANIFEST), help="Store manifest to decontaminate.")
    parser.add_argument(
        "--scanned-manifest", default=str(SFT_STORES_MANIFEST), help="Store manifest that the drop list was built from."
    )
    parser.add_argument("--drop-list", default=DROP_LIST, help="Parquet file with store, shard and row columns.")
    parser.add_argument("--dry-run", action="store_true", help="Print the plan and stop.")
    parser.add_argument("--manifest-output", help="Where to write the decontaminated store manifest.")
    parser.add_argument("--max-concurrent", type=int, default=4, help="Stores to copy at the same time.")
    args = parser.parse_args()
    if not args.dry_run and not args.manifest_output:
        parser.error("a run needs --manifest-output")

    raw, stores = read_stores(args.manifest)
    _, scanned = read_stores(args.scanned_manifest)
    drop_rows = read_drop_rows(args.drop_list)
    contaminated = contaminated_stores(stores, scanned, drop_rows)
    print(describe_plan(stores, drop_rows, contaminated), flush=True)
    if args.dry_run:
        return

    steps = {name: decontaminate_step(name, stores[name], shards) for name, shards in contaminated.items()}
    StepRunner().run(list(steps.values()), max_concurrent=args.max_concurrent)
    replaced = {name: decontaminated_record(stores[name], step) for name, step in steps.items()}
    manifest = decontaminated_manifest(raw, args.manifest, args.drop_list, replaced)
    StoragePath(args.manifest_output).write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    logger.info("Copied %d stores and wrote the manifest to %s", len(replaced), args.manifest_output)


if __name__ == "__main__":
    configure_logging(logging.INFO)
    main()
