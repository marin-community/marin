# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Stage-2 selection index for the 2026.10.05 Grug SFT replay.

Replays, without tokens, exactly which SFT examples the run consumed and in
what order. One training example is one packed sequence of a tokenized store;
one store row is one document (conversation). The output is one row per
store row, in store row order:

- ``source_key``    — allocation key of ``training_data_mix.json``;
- ``cache_row``     — store row index (positional; ledger ``finished_shards``
  order, which equals tokenize parquet row order);
- ``normalized_id`` — the tokenize/normalized ``id`` (xxh3-128 of rendered
  text) identifying the document in the normalized parquet, whose
  ``source_id`` is the normalized-chat document id;
- ``replay_order``  — global read position (steps 157000..161749 read
  positions 0..1,215,999) of the packed sequence that consumed the row.
  Every row is consumed by exactly one packed sequence in this run (one
  full epoch, no RESTART wraparound), so the value is a single position;
- ``token_count``   — tokens contributed by the row to its packed sequence.

CPU-only and token-free: it reads each store's ``shard_ledger.json``, the
per-shard ``input_ids/offsets`` zarr (cumulative token counts), and the
``id`` column of the tokenize parquet shards (join columns only, never
tokens). jax 0.11.1 — the run's version — supplies the seed chain and the
mixture block permutation.

Sampler chain being replayed (launcher commit ``ce7c77ab``):

1. ``PRNGKey(0)`` → split → ``data_key``; ``data_key`` → split →
   ``(mix_key, shuffle_key)`` (``build_train_dataset``).
2. ``LmDataConfig.train_sets`` wraps every component in one
   ``PermutationDataset`` (Feistel) with subkeys of ``shuffle_key`` drawn in
   component-dict order: 183 ``sft/source/<name>`` (sorted allocation keys),
   ``sft/pooled``, 166 ``pretrain/<record>``, ``pretrain/pooled``. SFT
   components are ``PackedTokenDataset``s: greedy packs
   (``pack_documents``, no lookahead, slice left) over store rows in
   store-row order, then the Feistel permutation over pack indices. The
   pooled component's Feistel permutes the concatenated pack index space;
   each child's packs keep their within-child order.
3. ``MixtureDataset`` (block_size 64,000, RESTART, randomize_blocks=True)
   draws per block b:
   ``jax.random.permutation(fold_in(mix_key, b), unpermuted_ids)`` over
   ``(dataset_id << 16) + dataset_index`` slots; slot k of block b resolves
   to ``dataset_index`` plus the component's cumulative count over prior
   blocks (each block is its own weight stage). Per-block counts come from
   ``_one_epoch_weights`` (SFT counts spread evenly over 19 blocks; replay
   draws fill the remainder by largest remainder); the integer-count round
   trip through weight normalization is lossless for this mix. The run read
   each of the 19 blocks exactly once (one epoch), and
   ``verify_data_epochs(max_data_epochs=1)`` passed at launch, so no RESTART
   wraparound occurred and every packed sequence — hence every store row —
   was consumed exactly once.

`sft/pooled` is a ``ConcatDataset`` of the pooled sources' packed datasets
in sorted-allocation-key order; a draw into it first goes through the
pooled Feistel perm, then resolves to a child by ``searchsorted`` over the
children's pack counts.
"""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import dataclass
from pathlib import Path

import fsspec
import jax
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import tensorstore as ts

logger = logging.getLogger(__name__)

# --- run constants (launcher + mix plan) ---

TRAINER_SEED = 0
CONTEXT = 262_144
BATCH = 256
MIXTURE_BLOCK_SIZE = 64_000
STEPS = 4_750
RUN_SEQUENCES = STEPS * BATCH  # 1,216,000
NUM_BLOCKS = RUN_SEQUENCES // MIXTURE_BLOCK_SIZE  # 19

STORES_MANIFEST = "gs://marin-us-central2/grug_sft/stores/full-ab-packed-2026.09.29.json"
MIX_PATH = "experiments/datakit/replay/full_ab_mix_ce7c77ab.json"
REPLAY_JSON_PATH = "experiments/datakit/replay/replay_skew8_ce7c77ab.json"

MIN_SAMPLES_PER_BLOCK = 1.000001
SFT_COMPONENT_PREFIX = "sft/source/"
SFT_POOLED_COMPONENT = "sft/pooled"
PRETRAIN_COMPONENT_PREFIX = "pretrain/"
TOKENIZER = "gs://marin-us-central2/grug_sft/tokenizer/2026.09.18"

# Component counts of the 2026.10.05 full-ab mix (W&B mixture/weight/* keys).
EXPECTED_SFT_SOURCE_COMPONENTS = 183
EXPECTED_POOLED_SOURCES = 33
EXPECTED_TOTAL_COMPONENTS = 351
EXPECTED_TOTAL_PACKED = 968_596


@dataclass(frozen=True)
class StoreIndex:
    """Row-level facts of one tokenized store, read without tokens."""

    cache_path: str
    total_rows: int
    doc_tokens: np.ndarray  # per-row token counts
    row_ids: list[str]  # normalized ids, in row order


@dataclass(frozen=True)
class SourcePlan:
    """One SFT allocation key and its component placement."""

    name: str
    cache_path: str
    packed_sequences: int
    allocated_tokens: int
    pooled: bool


# --- storage access (behind one seam for testability) ---


class StoreReader:
    """Reads ledgers, jagged offsets and tokenize parquet ids from a store."""

    def __init__(self, fs):
        self.fs = fs

    @classmethod
    def for_path(cls, path: str) -> StoreReader:
        protocol = "gs" if path.startswith("gs://") else "file"
        return cls(fsspec.filesystem(protocol))

    def read_json(self, path: str) -> dict | list:
        """Read JSON from a gs:// or local path, regardless of this reader's protocol."""
        if path.startswith("gs://"):
            fs = self.fs if self.fs.protocol == "gs" else fsspec.filesystem("gs")
        else:
            fs = self.fs if self.fs.protocol == "file" else fsspec.filesystem("file")
        with fs.open(path, "rb") as f:
            return json.loads(f.read())

    def read_offsets(self, offsets_path: str, count: int) -> np.ndarray:
        """Read the first ``count`` entries of a jagged-array offsets zarr."""
        if offsets_path.startswith("gs://"):
            _, rest = offsets_path.split("://", 1)
            bucket, _, key = rest.partition("/")
            kvstore = {"driver": "gcs", "bucket": bucket, "path": key}
        else:
            kvstore = {"driver": "file", "path": str(Path(offsets_path))}
        dataset = ts.open({"driver": "zarr3", "kvstore": kvstore}, read=True).result()
        return np.asarray(dataset[0:count].read().result(), dtype=np.int64)

    def tokenize_row_ids(self, tokenize_dir: str) -> list[str]:
        """All ``id`` join values of a tokenize artifact's train shards, in row order.

        Shard order is sorted by path, matching the store builder's
        ``_split_shard_paths`` (sorted shard paths, in-file row order).
        """
        split_dir = f"{tokenize_dir}/train"
        names = sorted(n.rsplit("/", 1)[-1] for n in self.fs.ls(split_dir) if n.endswith(".parquet"))
        ids: list[str] = []
        for name in names:
            with self.fs.open(f"{split_dir}/{name}", "rb") as f:
                table = pq.read_table(f, columns=["id"])
                ids.extend(table.column("id").to_pylist())
        return ids


def resolve_tokenize_dir(reader: StoreReader, cache_path: str) -> str:
    """Follow a store artifact to its tokenize artifact directory."""
    artifact = reader.read_json(f"{cache_path}/.artifact.json")
    return artifact["dep_paths"][0]


def load_store_index(reader: StoreReader, cache_path: str, with_ids: bool = True) -> StoreIndex:
    """Read a store's ledger + offsets (and tokenize ids) without tokens."""
    ledger = reader.read_json(f"{cache_path}/train/shard_ledger.json")
    # Per-shard offsets: slot 0 holds the shard's row count (a sentinel), slots
    # 1..rows hold per-row END positions with a per-shard baseline. GreedyPrepackedDataset
    # reads offsets[0:rows+1], zeroes slot 0, and diffs — mirror that exactly.
    lengths: list[np.ndarray] = []
    for shard_name in ledger["finished_shards"]:
        rows = int(ledger["shard_rows"][shard_name])
        if rows == 0:
            continue
        if "input_ids" not in ledger["field_counts_by_shard"].get(shard_name, {}):
            raise ValueError(f"{cache_path}: shard {shard_name} missing input_ids count")
        shard_offsets = reader.read_offsets(f"{cache_path}/train/{shard_name}/input_ids/offsets", rows + 1)
        if int(shard_offsets[0]) != rows:
            raise ValueError(f"{cache_path}: shard {shard_name} offset sentinel {shard_offsets[0]} != {rows} rows")
        shard_offsets = shard_offsets.copy()
        shard_offsets[0] = 0
        lengths.append(np.diff(shard_offsets))
    doc_tokens = np.concatenate(lengths) if lengths else np.zeros(0, dtype=np.int64)
    total_rows = int(ledger["total_num_rows"])
    if len(doc_tokens) != total_rows:
        raise ValueError(f"{cache_path}: expected {total_rows} rows, got {len(doc_tokens)}")
    if not np.all(doc_tokens >= 0):
        raise ValueError(f"{cache_path}: negative document length")
    row_ids = reader.tokenize_row_ids(resolve_tokenize_dir(reader, cache_path)) if with_ids else []
    if with_ids and len(row_ids) != total_rows:
        raise ValueError(
            f"{cache_path}: {len(row_ids)} tokenize ids for {total_rows} store rows — "
            "tokenize shards and store rows are not co-partitioned"
        )
    return StoreIndex(cache_path=cache_path, total_rows=total_rows, doc_tokens=doc_tokens, row_ids=row_ids)


# --- launcher-faithful sampler pieces ---


def data_keys() -> tuple:
    """(mix_key, shuffle_key) exactly as ``build_train_dataset`` derived them."""
    data_key, _model_key = jax.random.split(jax.random.PRNGKey(TRAINER_SEED))
    mix_key, shuffle_key = jax.random.split(data_key)
    return mix_key, shuffle_key


def _cpu_key(key):
    return jax.device_put(jax.device_get(key))


def unpermuted_ids(counts: np.ndarray) -> np.ndarray:
    """``(dataset_id << 16) + dataset_index`` slots of one block (launcher)."""
    ids = np.zeros(int(counts.sum()), dtype=np.int64)
    start = 0
    for i, count in enumerate(counts):
        ids[start : start + int(count)] = (i << 16) + np.arange(int(count), dtype=np.int64)
        start += int(count)
    return ids


def component_subkeys(shuffle_key, num_components: int) -> list:
    """Subkeys for each component, in component-dict order (key_iterator)."""
    keys: list = []
    key = shuffle_key
    for _ in range(num_components):
        key, subkey = jax.random.split(key)
        keys.append(_cpu_key(subkey))
    return keys


class FeistelPermutation:
    """The Feistel permutation the run used, vendored for exactness.

    Round keys come from ``np.random.Generator(PCG64(jax.random.randint(key, (), 0, 2**30)))``
    with ``rounds=5`` and cycle-walking — identical to levanter's
    ``FeistelPermutation`` at the launcher commit.
    """

    def __init__(self, length: int, prng_key):
        self.length = length
        self.m = 1 << (max(length - 1, 0)).bit_length() if length > 1 else 1
        self.rounds = 5
        self.bits = max(self.m.bit_length() - 1, 1)
        self.left_bits = self.bits // 2
        self.right_bits = self.bits - self.left_bits
        self.r_mask = np.uint64((1 << self.right_bits) - 1)
        seed = int(jax.random.randint(_cpu_key(prng_key), (), 0, 2**30).item())
        rng = np.random.Generator(np.random.PCG64(seed))
        self.keys = rng.integers(0, 1 << self.right_bits, size=self.rounds, dtype=np.uint64)

    def _f(self, right: np.ndarray, key: np.uint64) -> np.ndarray:
        masked = right & self.r_mask
        return (masked * np.uint64(2654435761) + key) & self.r_mask

    def _rounds_fn(self, x: np.ndarray) -> np.ndarray:
        right = x & self.r_mask
        left = x >> np.uint64(self.right_bits)
        for key in self.keys:
            new_left = right
            new_right = left ^ self._f(right, key)
            left, right = new_left, new_right
        out = (left << np.uint64(self.right_bits)) | right
        if not isinstance(out, np.ndarray):
            out = np.array(out)
        return out

    def apply(self, indices: np.ndarray) -> np.ndarray:
        indices = np.asarray(indices, dtype=np.uint64)
        if self.length == 1:
            return np.zeros_like(indices)
        out = self._rounds_fn(indices)
        mask = out >= self.length
        cycles = 0
        while np.any(mask):
            if cycles >= 1000:
                raise RuntimeError("Feistel cycle-walking exceeded 1000 iterations")
            out[mask] = self._rounds_fn(out[mask])
            mask = out >= self.length
            cycles += 1
        return out


def one_epoch_schedule(
    sft_counts: dict[str, int],
    replay_weights: dict[str, float],
    *,
    block_size: int,
    run_sequences: int,
    batch: int = BATCH,
) -> list[dict[str, int]]:
    """The launcher's one-epoch block counts per block, over SFT + replay components."""
    if run_sequences % block_size:
        raise ValueError("One-epoch source mixing requires complete mixture blocks")
    if block_size % batch:
        raise ValueError("Mixture block boundaries must fall on training steps")
    num_blocks = run_sequences // block_size
    if any(count < num_blocks for count in sft_counts.values()):
        raise ValueError("Each SFT component needs at least one example per mixture block")
    replay_total = sum(replay_weights.values())
    blocks: list[dict[str, int]] = []
    for block in range(num_blocks):
        counts = {
            name: ((block + 1) * length // num_blocks) - (block * length // num_blocks)
            for name, length in sft_counts.items()
        }
        replay_draws = block_size - sum(counts.values())
        targets = {name: replay_draws * weight / replay_total for name, weight in replay_weights.items()}
        replay_counts = {name: max(1, int(target)) for name, target in targets.items()}
        remainder = replay_draws - sum(replay_counts.values())
        if remainder < 0:
            raise ValueError("Replay components do not fit in the mixture block")
        by_remainder = sorted(targets, key=lambda name: targets[name] % 1, reverse=True)
        for name in by_remainder[:remainder]:
            replay_counts[name] += 1
        counts.update(replay_counts)
        if sum(counts.values()) != block_size:
            raise ValueError(f"Block {block} counts do not sum to block size")
        blocks.append(counts)
    return blocks


def pack_documents_ranges(lengths: np.ndarray, max_length: int) -> list[tuple[int, int]]:
    """Greedy pack ranges (start, stop) — launcher-era semantics, no lookahead.

    Documents are consumed in order; each pack takes consecutive documents
    until the next would exceed capacity, then a new pack starts. A single
    document longer than capacity forms its own pack, sliced left at read
    time (the row is still consumed and counted once).
    """
    packs: list[tuple[int, int]] = []
    n = len(lengths)
    i = 0
    while i < n:
        start = i
        total = int(lengths[i])
        while i + 1 < n and total + int(lengths[i + 1]) <= max_length:
            i += 1
            total += int(lengths[i])
        packs.append((start, i + 1))
        i += 1
    return packs


def build_component_plan(
    allocations: dict[str, int],
    stores: dict[str, dict],
    *,
    sft_fraction: float,
    block_size: int,
    replay: dict[str, dict],
    run_sequences: int = RUN_SEQUENCES,
) -> tuple[list[SourcePlan], list[str], dict[str, float]]:
    """Rebuild the component dict order and pre-schedule weights.

    Returns (sft_plans, component_order, weights) where component_order is the
    MixtureDataset dataset_index order: non-pooled SFT components (sorted by
    allocation key), ``sft/pooled``, pretrain concat records in replay-json
    order (minus the one folded into the replay tail), then
    ``pretrain/pooled``.
    """
    token_budget = sum(allocations.values())
    if token_budget <= 0:
        raise ValueError("SFT token allocation must be positive")

    num_blocks = run_sequences // block_size
    pooled_names = {name for name in allocations if int(stores[name]["packed_sequences"]) < num_blocks}

    component_order: list[str] = []
    weights: dict[str, float] = {}
    pooled_names_ordered: list[str] = []
    pooled_weight = 0.0
    minimum_weight = MIN_SAMPLES_PER_BLOCK / block_size
    for name, allocated in sorted(allocations.items()):
        record = stores[name]
        if record["tokenizer"] != TOKENIZER:
            raise ValueError(f"{name} uses tokenizer {record['tokenizer']}, expected {TOKENIZER}")
        if int(record["max_length"]) != CONTEXT:
            raise ValueError(f"{name} uses context length {record['max_length']}, expected {CONTEXT}")
        if int(record["packed_sequences"]) <= 0:
            raise ValueError(f"{name} has no packed training sequences")
        if allocated != int(record["packed_sequences"]) * CONTEXT:
            raise ValueError(
                f"{name} allocates {allocated} positions but its store has "
                f"{int(record['packed_sequences']) * CONTEXT}"
            )
        weight = sft_fraction * allocated / token_budget
        if name in pooled_names:
            pooled_names_ordered.append(name)
            pooled_weight += weight
        else:
            component_order.append(SFT_COMPONENT_PREFIX + name)
            weights[SFT_COMPONENT_PREFIX + name] = weight

    if pooled_names_ordered and pooled_weight < minimum_weight:
        smallest = min(weights, key=weights.__getitem__)
        component_order.remove(smallest)
        pooled_names_ordered.append(smallest.removeprefix(SFT_COMPONENT_PREFIX))
        pooled_weight += weights.pop(smallest)
    if pooled_names_ordered:
        component_order.append(SFT_POOLED_COMPONENT)
        weights[SFT_POOLED_COMPONENT] = pooled_weight

    replay_tail_weight = 0.0
    has_replay_tail = False
    for name, record in replay.items():
        share = (1.0 - sft_fraction) * float(record["weight"])
        if share * block_size < MIN_SAMPLES_PER_BLOCK:
            has_replay_tail = True
            replay_tail_weight += share
        else:
            component_order.append(PRETRAIN_COMPONENT_PREFIX + name)
            weights[PRETRAIN_COMPONENT_PREFIX + name] = share
    if has_replay_tail and replay_tail_weight * block_size < MIN_SAMPLES_PER_BLOCK:
        smallest = min((k for k in weights if k.startswith(PRETRAIN_COMPONENT_PREFIX)), key=weights.__getitem__)
        component_order.remove(smallest)
        replay_tail_weight += weights.pop(smallest)
    if has_replay_tail:
        component_order.append(PRETRAIN_COMPONENT_PREFIX + "pooled")
        weights[PRETRAIN_COMPONENT_PREFIX + "pooled"] = replay_tail_weight

    sft_plans = [
        SourcePlan(
            name=name,
            cache_path=stores[name]["cache_path"],
            packed_sequences=int(stores[name]["packed_sequences"]),
            allocated_tokens=int(allocations[name]),
            pooled=name in pooled_names,
        )
        for name in sorted(allocations)
    ]
    return sft_plans, component_order, weights


@dataclass(frozen=True)
class SelectionRow:
    """One output row: a store row and the packed sequence that consumed it."""

    source_key: str
    cache_row: int
    normalized_id: str
    replay_order: int  # global read position of the consuming packed sequence
    token_count: int


def replay_sampler(
    sft_plans: list[SourcePlan],
    component_order: list[str],
    block_counts: list[dict[str, int]],
    *,
    store_indexes: dict[str, StoreIndex],
    mix_key=None,
    shuffle_key=None,
) -> dict[str, np.ndarray]:
    """Replay the one-epoch sampler and return, per source key, per-row read positions.

    Returns a dict mapping each SFT source key to an int64 array of length
    ``total_rows`` whose entry r is the global read position of the packed
    sequence that consumed store row r (or -1 if the row was not consumed —
    which does not happen in this run).
    """
    if mix_key is None or shuffle_key is None:
        mix_key, shuffle_key = data_keys()

    index_of = {name: i for i, name in enumerate(component_order)}
    subkeys = component_subkeys(shuffle_key, len(component_order))

    # SFT packs: per-source greedy pack ranges over store rows.
    packs_of: dict[str, list[tuple[int, int]]] = {}
    for plan in sft_plans:
        store_index = store_indexes[plan.name]
        packs = pack_documents_ranges(store_index.doc_tokens, CONTEXT)
        if len(packs) != plan.packed_sequences:
            raise ValueError(f"{plan.name}: recomputed {len(packs)} packs, manifest says {plan.packed_sequences}")
        if not plan.pooled:
            packs_of[SFT_COMPONENT_PREFIX + plan.name] = packs

    # sft/pooled: ConcatDataset of pooled children in sorted-allocation-key order.
    pooled_names = [p.name for p in sft_plans if p.pooled]
    pooled_packs: list[tuple[str, int, int]] = []
    if pooled_names:
        for name in pooled_names:
            child_packs = pack_documents_ranges(store_indexes[name].doc_tokens, CONTEXT)
            pooled_packs.extend((name, start, stop) for start, stop in child_packs)

    # Feistel permutations over component index spaces (pack indices for SFT
    # components; the pooled perm is over the concatenated pack index space).
    perms: dict[str, FeistelPermutation] = {}
    for name, packs in packs_of.items():
        perms[name] = FeistelPermutation(len(packs), subkeys[index_of[name]])
    if pooled_names:
        perms[SFT_POOLED_COMPONENT] = FeistelPermutation(len(pooled_packs), subkeys[index_of[SFT_POOLED_COMPONENT]])

    # positions[source][cache_row] = global read position (or -1)
    positions: dict[str, np.ndarray] = {
        plan.name: np.full(store_indexes[plan.name].total_rows, -1, dtype=np.int64) for plan in sft_plans
    }

    # Cumulative per-component counts across blocks (dataset_index offsets).
    cumulative = {name: 0 for name in component_order}

    for block, counts in enumerate(block_counts):
        names = [n for n in component_order if counts.get(n, 0) > 0]
        count_vec = np.array([counts[n] for n in names], dtype=np.int64)
        base_ids = unpermuted_ids(count_vec)
        rng_key = jax.random.fold_in(mix_key, block)
        permuted = np.asarray(jax.device_get(jax.random.permutation(rng_key, base_ids)))
        if len(permuted) != MIXTURE_BLOCK_SIZE:
            raise ValueError(f"Block {block} has {len(permuted)} slots, expected {MIXTURE_BLOCK_SIZE}")

        for slot in range(len(permuted)):
            pid = int(permuted[slot])
            name = names[pid >> 16]
            if name.startswith(PRETRAIN_COMPONENT_PREFIX):
                continue
            dataset_index = (pid & 0xFFFF) + cumulative[name]
            position = block * MIXTURE_BLOCK_SIZE + slot
            if name == SFT_POOLED_COMPONENT:
                # One PermutationDataset over the whole ConcatDataset: the
                # Feistel perm maps the drawn concat index, then ConcatDataset
                # resolves the child by searchsorted over child lengths and the
                # pack index within the child is the raw local index.
                concat_idx = int(perms[name].apply(np.array([dataset_index]))[0])
                child, start, stop = pooled_packs[concat_idx]
                arr = positions[child]
                for row in range(start, stop):
                    arr[row] = position
            else:
                pack_idx = int(perms[name].apply(np.array([dataset_index]))[0])
                start, stop = packs_of[name][pack_idx]
                arr = positions[name.removeprefix(SFT_COMPONENT_PREFIX)]
                for row in range(start, stop):
                    arr[row] = position
        for name in names:
            if name.startswith(SFT_COMPONENT_PREFIX) or name == SFT_POOLED_COMPONENT:
                cumulative[name] += counts[name]
        logger.info("replayed block %d/%d", block + 1, len(block_counts))

    return positions


def validate_positions(
    positions: dict[str, np.ndarray],
    store_indexes: dict[str, StoreIndex],
    sft_plans: list[SourcePlan],
    *,
    check_total: bool = True,
) -> dict[str, int]:
    """Validate the replay: every row consumed, every pack drawn exactly once.

    A position maps to one packed sequence, which covers many rows, so the
    per-source invariants are: every row has a position, and the number of
    distinct positions equals the pack count (distinct positions = distinct
    packs drawn; the sampler draws ``packed_sequences`` packs in total, so
    equality means each was drawn exactly once).

    Returns per-source token totals consumed by the run (actual document
    tokens; positions are ``allocations_tokens = packs x context`` and are
    checked separately in :func:`build_component_plan`).
    """
    total_packed = 0
    tokens_consumed: dict[str, int] = {}
    for plan in sft_plans:
        arr = positions[plan.name]
        store_index = store_indexes[plan.name]
        if arr.min() < 0:
            raise ValueError(f"{plan.name}: {int((arr < 0).sum())} rows never consumed")
        used_positions = np.unique(arr)
        if len(used_positions) != plan.packed_sequences:
            raise ValueError(
                f"{plan.name}: {len(used_positions)} distinct read positions for "
                f"{plan.packed_sequences} packed sequences"
            )
        total_packed += len(used_positions)
        tokens_consumed[plan.name] = int(store_index.doc_tokens.sum())
    if check_total and total_packed != EXPECTED_TOTAL_PACKED:
        raise ValueError(f"Total packed sequences {total_packed} != {EXPECTED_TOTAL_PACKED}")
    return tokens_consumed


def build_selection_index(
    *,
    manifest_path: str,
    mix_path: str,
    replay_json_path: str,
    limit_sources: int | None = None,
    reader: StoreReader | None = None,
    validate: bool = True,
) -> tuple[dict[str, np.ndarray], dict[str, StoreIndex]]:
    """Build the stage-2 selection index for the 2026.10.05 mix.

    Returns (positions, store_indexes): per-source per-row read positions and
    the store facts needed to emit rows.
    """
    reader = reader or StoreReader.for_path(manifest_path)
    stores = reader.read_json(manifest_path)
    plan = reader.read_json(mix_path)
    if str(replay_json_path).startswith("gs://"):
        replay = reader.read_json(replay_json_path)
    else:
        replay = json.loads(Path(replay_json_path).read_text())

    allocations = {name: int(tokens) for name, tokens in plan["allocations_tokens"].items()}
    if limit_sources:
        smallest = sorted(allocations, key=lambda n: int(stores[n]["packed_sequences"]))[:limit_sources]
        allocations = {name: allocations[name] for name in smallest}
    sft_fraction = float(plan["sft_fraction"])
    block_size = int(plan.get("mixture_block_size", MIXTURE_BLOCK_SIZE))

    sft_plans, component_order, weights = build_component_plan(
        allocations, stores, sft_fraction=sft_fraction, block_size=block_size, replay=replay
    )
    if not limit_sources:
        n_sft = sum(1 for c in component_order if c.startswith(SFT_COMPONENT_PREFIX))
        if n_sft != EXPECTED_SFT_SOURCE_COMPONENTS:
            raise ValueError(f"Expected {EXPECTED_SFT_SOURCE_COMPONENTS} SFT source components, got {n_sft}")
        n_pooled = sum(1 for p in sft_plans if p.pooled)
        if n_pooled != EXPECTED_POOLED_SOURCES:
            raise ValueError(f"Expected {EXPECTED_POOLED_SOURCES} pooled sources, got {n_pooled}")
        if len(component_order) != EXPECTED_TOTAL_COMPONENTS:
            raise ValueError(f"Expected {EXPECTED_TOTAL_COMPONENTS} components, got {len(component_order)}")

    sft_counts: dict[str, int] = {}
    for splan in sft_plans:
        if not splan.pooled:
            sft_counts[SFT_COMPONENT_PREFIX + splan.name] = splan.allocated_tokens // CONTEXT
    if pooled := [p for p in sft_plans if p.pooled]:
        sft_counts[SFT_POOLED_COMPONENT] = sum(p.allocated_tokens // CONTEXT for p in pooled)
    replay_weights = {k: v for k, v in weights.items() if k.startswith(PRETRAIN_COMPONENT_PREFIX)}
    # A smoke run (limit_sources) replays the same 19-block schedule shape with
    # the SFT counts it actually has: the launcher constraint "each component
    # needs >= 1 example per block" must hold for the reduced mix too, which
    # requires shrinking the epoch to the selected sources' pack totals.
    run_sequences = RUN_SEQUENCES
    if limit_sources:
        sft_packs = sum(sft_counts.values())
        replay_packs = RUN_SEQUENCES - EXPECTED_TOTAL_PACKED
        # Round down to whole mixture blocks, keeping >=1 SFT example per block.
        run_sequences = (sft_packs + replay_packs) // block_size * block_size
    block_counts = one_epoch_schedule(sft_counts, replay_weights, block_size=block_size, run_sequences=run_sequences)

    store_indexes: dict[str, StoreIndex] = {}
    for splan in sft_plans:
        store_indexes[splan.name] = load_store_index(reader, splan.cache_path)
        logger.info("loaded %s: %d rows", splan.name, store_indexes[splan.name].total_rows)

    positions = replay_sampler(sft_plans, component_order, block_counts, store_indexes=store_indexes)
    if validate:
        validate_positions(positions, store_indexes, sft_plans, check_total=not limit_sources)
    return positions, store_indexes


def write_output(
    positions: dict[str, np.ndarray],
    store_indexes: dict[str, StoreIndex],
    output_path: str,
    part_rows: int = 1_000_000,
) -> None:
    """Write the selection index as parquet, streamed in parts (compute-free I/O)."""

    def flush(records: list[dict], part: int) -> None:
        table = pa.table(
            {
                "source_key": pa.array([r["source_key"] for r in records], pa.string()),
                "cache_row": pa.array([r["cache_row"] for r in records], pa.int64()),
                "normalized_id": pa.array([r["normalized_id"] for r in records], pa.string()),
                "replay_order": pa.array([r["replay_order"] for r in records], pa.int64()),
                "token_count": pa.array([r["token_count"] for r in records], pa.int64()),
            }
        )
        dest = output_path if part == 0 else f"{output_path.removesuffix('.parquet')}-part{part:03d}.parquet"
        if dest.startswith("gs://"):
            fs = fsspec.filesystem("gs")
            with fs.open(dest, "wb") as f:
                pq.write_table(table, f)
        else:
            pq.write_table(table, dest)

    records: list[dict] = []
    part = 0
    for name in sorted(positions):
        arr = positions[name]
        store_index = store_indexes[name]
        ids = store_index.row_ids
        doc_tokens = store_index.doc_tokens
        for row in range(store_index.total_rows):
            records.append(
                {
                    "source_key": name,
                    "cache_row": row,
                    "normalized_id": ids[row],
                    "replay_order": int(arr[row]),
                    "token_count": int(doc_tokens[row]),
                }
            )
            if len(records) >= part_rows:
                flush(records, part)
                part += 1
                records = []
    if records or part == 0:
        flush(records, part)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default=STORES_MANIFEST)
    parser.add_argument("--mix", default=MIX_PATH)
    parser.add_argument(
        "--replay-json", default=REPLAY_JSON_PATH, help="Path to replay_skew8.json at the launcher commit"
    )
    parser.add_argument("--output", default="selection_index.parquet", help="Output parquet path (local or gs://)")
    parser.add_argument("--limit-sources", type=int, default=None, help="Only replay N smallest sources (tiny fixture)")
    parser.add_argument("--no-validate", action="store_true", help="Skip the validation gate")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    positions, store_indexes = build_selection_index(
        manifest_path=args.manifest,
        mix_path=args.mix,
        replay_json_path=args.replay_json,
        limit_sources=args.limit_sources,
        validate=not args.no_validate,
    )
    total_rows = sum(len(arr) for arr in positions.values())
    logger.info("selection index: %d rows over %d sources", total_rows, len(positions))
    write_output(positions, store_indexes, args.output)


if __name__ == "__main__":
    main()
