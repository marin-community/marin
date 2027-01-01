# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

import dataclasses
import functools
import logging
import os
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Optional, Sequence

import equinox as eqx
import haliax as hax
import humanfriendly as hly
from rigging.filesystem.factory import open_url
import haliax.haxtyping as ht
import jax
import jax.numpy as jnp
import numpy as np
from haliax import NamedArray
from haliax.jax_utils import is_jax_array_like
from haliax.partitioning import current_thread_local_mapping, ResourceMapping
from jax.sharding import PartitionSpec

import levanter.tracker
from levanter.inference.jit_scheduler import (
    DecodeState,
    SeqDecodingParams,
    TokenQueue,
    _DecodeOutputs,
)
from levanter.inference.page_table import PageBatchInfo, PageTable
from levanter.inference.utils import INVALID, is_valid
from levanter.inference.window_page_map import WindowPageMap
from levanter.kernels.pallas.autotune_utils import named_sharding_of
from levanter.layers.attention import AttentionMask
from levanter.layers.kv_cache import ListCache, PageCache
from levanter.layers.sampler import LogprobMode, Sampler
from levanter.models.lm_model import LmHeadModel
from levanter.models.snowball import SnowballLMHeadModel
from levanter.utils.jax_utils import estimated_free_device_memory, sharded_tree_size

logger = logging.getLogger(__name__)

_release_finished_slots = jax.jit(DecodeState.free_pages_for_finished, donate_argnums=0)


@dataclass(frozen=True)
class InferenceEngineConfig:
    """Configuration for Engine memory/layout knobs.

    Exposes key buffer sizes and limits controlling prefill, decode queueing, and page table capacity.
    """

    max_seq_len: int
    """
    Maximum sequence length (including prompt). Used for validation and buffer sizing at init.
    """

    hbm_utilization: float = 0.9
    """Fraction of device HBM to reserve for the KV cache when :attr:`max_pages` is ``None``."""

    page_size: int = 128
    """Tokens per KV page."""

    max_rounds: int = 32
    """Maximum number of while-loop iterations per decode call. Higher values increase throughput but also latency."""

    # Stop-token capacity (used for validation and buffer sizing at init)
    max_stop_seqs: int = 4
    """Maximum number of stop sequences per active sequence. 0 disables stop tokens."""
    max_stop_tokens: int = 16
    """Maximum tokens per stop sequence (position axis length)."""

    # Default PRNG seed for building per-request keys (optional convenience)
    seed: int = 0

    # You probably don't need to tune the knobs below

    max_seqs: int = 256
    """Maximum concurrent sequences (local slots)."""

    max_pages: Optional[int] = None
    """Total number of KV pages available. If None, inferred from :attr:`hbm_utilization`."""

    window_cache_max_pages: int | None = None
    """Page capacity for Snowball sliding-window layers. Setting it uses separate layer buffers."""

    compute_dtype: jnp.dtype = jnp.bfloat16
    """KV cache dtype. Default bfloat16 for performance/accuracy balance."""

    logprob_mode: LogprobMode = LogprobMode.BEHAVIOR
    """Distribution used to score generated tokens."""

    max_queued_tokens: int = 512
    """Capacity of the token queue used between sampling and decode packing."""

    max_seqs_in_prefill: int = 16
    """Maximum number of sequences to batch in prefill before flushing."""

    # Prefill buffer sizing
    max_prefill_size: Optional[int] = None
    """Maximum number of tokens packed into the prefill buffer before a flush.

    If None, inferred at construction time from `tokenizer.model_max_length` when available; otherwise
    falls back to the page table's `max_len_per_seq` or 4096 as a final default.
    """

    # Decode loop knobs
    max_tokens_per_round: int | None = None
    """Pack size for each decode loop iteration. If None, set to max_seqs """

    prefill_bucket_sizes: tuple[int, ...] = ()
    """Additional compiled prompt token capacities below max_prefill_size."""

    decode_bucket_sizes: tuple[int, ...] = ()
    """Additional compiled token capacities below max_tokens_per_round."""

    max_retained_prompts: int = 0
    """Completed prompts whose full pages may be retained for Snowball prefix reuse."""

    window_cache_retained_spans: int = 1
    """Sliding-window spans to retain per cached prompt, in order of proximity to its end."""

    def __post_init__(self):
        if self.max_retained_prompts < 0 or self.window_cache_retained_spans < 1:
            raise ValueError("Prompt retention requires a nonnegative prompt limit and positive window span limit")
        prefill_limit = self.max_prefill_size or self.max_pages_per_seq * self.page_size
        _validate_bucket_sizes(self.prefill_bucket_sizes, prefill_limit, "prefill")
        _validate_bucket_sizes(self.decode_bucket_sizes, self.imputed_max_tokens_per_round, "decode")
        if self.max_rounds < 1:
            raise ValueError("max_rounds must be positive")

        # this one is only required because of clones. If we really care, we could relax this
        if self.max_queued_tokens < self.max_seqs:
            raise ValueError("max_queued_tokens must be >= max_seqs")

        if self.max_queued_tokens < self.imputed_max_tokens_per_round:
            raise ValueError("max_queued_tokens must be >= max_tokens_per_round")

        if self.max_queued_tokens < self.max_seqs_in_prefill:
            raise ValueError("max_queued_tokens must be >= max_seqs_in_prefill")

    @property
    def imputed_max_tokens_per_round(self) -> int:
        """Return explicit `max_tokens_per_round` or default to `max_seqs` when unset."""
        return self.max_tokens_per_round if self.max_tokens_per_round is not None else self.max_seqs

    @property
    def max_pages_per_seq(self) -> int:
        return (self.max_seq_len + self.page_size - 1) // self.page_size


def _validate_bucket_sizes(sizes: tuple[int, ...], limit: int, phase: str) -> None:
    if sizes != tuple(sorted(set(sizes))) or any(not 0 < size < limit for size in sizes):
        raise ValueError(f"{phase} bucket sizes must be positive, strictly increasing, and below {limit}")


def _token_bucket(needed: int, sizes: tuple[int, ...], limit: int) -> int:
    return next((size for size in sizes if size >= needed), limit)


def _tree_byte_size(tree, axis_resources: ResourceMapping | None = None) -> int:
    """Return the per-device number of bytes represented by ``tree``."""

    return sharded_tree_size(tree, mapping=axis_resources)


def _available_hbm_budget_bytes(hbm_utilization: float) -> int:
    """Estimate the per-device HBM budget available to the KV cache."""

    if not (0.0 < hbm_utilization <= 1.0):
        raise ValueError("hbm_utilization must be in the interval (0, 1].")

    devices = jax.devices()
    if not devices:
        raise RuntimeError("No JAX devices available for inference.")

    budgets: list[int] = []
    bytes_per_gib = 1024**3
    for device in devices:
        free_gib = estimated_free_device_memory(device)
        if free_gib is None:
            raise RuntimeError(f"Device {device} does not expose memory statistics.")
        free_bytes = max(int(free_gib * bytes_per_gib), 0)
        budgets.append(int(free_bytes * hbm_utilization))

    if not budgets:
        raise RuntimeError("Unable to determine device HBM budget.")

    return min(budgets)


def _infer_max_pages_from_hbm(
    model: LmHeadModel,
    config: InferenceEngineConfig,
    axis_resources: ResourceMapping | None = None,
) -> int:
    """Infer a KV-page budget using HBM utilization targets."""

    max_pages_per_seq = config.max_pages_per_seq

    try:
        budget = _available_hbm_budget_bytes(config.hbm_utilization)
    except Exception as exc:  # pragma: no cover - depends on runtime environment
        logger.warning(
            "Falling back to max_seqs * max_pages_per_seq for KV cache sizing because HBM budget "
            "could not be determined: %s",
            exc,
        )
        return int(config.max_seqs * max_pages_per_seq)

    @functools.lru_cache(maxsize=None)
    def cache_bytes(num_pages: int) -> int:
        if num_pages <= 0:
            raise ValueError("num_pages must be positive when sizing the KV cache.")

        def initial_cache(pages: int) -> PageCache:
            table = PageTable.init(pages, config.max_seqs, config.page_size, max_pages_per_seq)
            if config.window_cache_max_pages is not None and isinstance(model, SnowballLMHeadModel):
                return model.initial_cache(
                    table.spec(), dtype=config.compute_dtype, window_cache_pages=config.window_cache_max_pages
                )
            return model.initial_cache(table.spec(), dtype=config.compute_dtype)

        cache_shape = eqx.filter_eval_shape(initial_cache, num_pages)

        return _tree_byte_size(cache_shape, axis_resources)

    bytes_one = cache_bytes(1)
    if bytes_one > budget:
        raise ValueError(
            "HBM budget insufficient to allocate even a single KV cache page. "
            "Provide `max_pages` explicitly or increase `hbm_utilization`."
        )

    # No engine state can use more than max_seqs fully populated sequences. Allocating pages beyond
    # this bound only consumes the HBM needed by compilation and transient execution buffers.
    page_capacity = max(int(config.max_seqs * max_pages_per_seq), 1)
    low = 1
    high = page_capacity
    high_bytes = cache_bytes(high)

    if high_bytes <= budget:
        low = page_capacity

    # Binary search between one known-good page and the capacity bound when the full cache is too large.
    while low + 1 < high:
        mid = (low + high) // 2
        mid_bytes = cache_bytes(mid)
        if mid_bytes <= budget:
            low = mid
        else:
            high = mid

    max_pages = low

    bytes_at_max = cache_bytes(max_pages)
    next_bytes = cache_bytes(high)
    per_page = bytes_at_max if max_pages == 1 else bytes_at_max - cache_bytes(max_pages - 1)
    base_bytes = max(bytes_at_max - per_page * max_pages, 0)

    logger.info(
        "Auto-computed KV cache budget: base=%s, per_page=%s, budget=%s, used=%s, next=%s -> max_pages=%d",
        hly.format_size(base_bytes),
        hly.format_size(per_page),
        hly.format_size(budget),
        hly.format_size(bytes_at_max),
        hly.format_size(next_bytes),
        max_pages,
    )

    return max_pages


@dataclass(frozen=True)
class _KvPageReservation:
    """Budget the KV pages a request can need before the scheduler admits it.

    The request reserves full prompt pages once while any choice is active. Each
    live choice budgets its own partial prompt page, if any, and its continuation
    pages through the decode limit. A finished choice gives back its private budget.
    """

    shared: int
    per_choice: int

    def total(self, choices: int) -> int:
        return self.shared + choices * self.per_choice


@dataclass(frozen=True)
class Request:
    """A request for generation of a single sequence."""

    prompt_tokens: list[int]
    request_id: int
    decode_params: SeqDecodingParams
    n_generations: int


@dataclasses.dataclass
class DecodeResult:
    """Holds per-(request, choice) decode outputs and status."""

    id: int
    choice: int
    token_list: list[int]
    # Count of newly appended tokens (includes prompt tokens as extracted)
    tokens_decoded: int = 0
    done: bool = False
    logprobs: list[float] = field(default_factory=list)


class GenState(eqx.Module):
    """Container for generation state used during decoding.

    Holds the KV cache and `DecodeState` (which itself owns the `PageTable`).
    Provides `clone_sequence` to efficiently support multi-sample generation by
    sharing fully used pages.
    """

    cache: PageCache
    decode_state: DecodeState
    window_pages: WindowPageMap | None = None

    def reset(self):
        return GenState(
            cache=self.cache.reset(),
            decode_state=self.decode_state.reset(),
            window_pages=None if self.window_pages is None else self.window_pages.reset(),
        )

    def decode_batch(
        self,
        model: LmHeadModel,
        decode_state: DecodeState,
        batch: PageBatchInfo,
        tokens: NamedArray,
        pos_ids: NamedArray,
        sample_indices: NamedArray | None,
    ) -> tuple["GenState", NamedArray]:
        """Map writes for the current batch before projecting its sampled rows."""
        window_pages = self.window_pages
        if window_pages is None:
            logits, cache = model.decode(tokens, self.cache, batch, pos_ids, logit_positions=sample_indices)
        else:
            assert isinstance(model, SnowballLMHeadModel)
            window_pages, window_batch = window_pages.remap(decode_state.sequences, batch)
            logits, cache = model.decode(
                tokens, self.cache, batch, pos_ids, logit_positions=sample_indices, window_batch=window_batch
            )
        if sample_indices is not None:
            logits = hax.shard(logits, {})
        return dataclasses.replace(self, cache=cache, window_pages=window_pages), logits

    def clone_sequence(
        self,
        parent_local_id: int | jax.Array,
        child_local_id: int | jax.Array | None = None,
        seq_params: SeqDecodingParams | None = None,
    ) -> tuple["GenState", int]:
        """Clone a sequence into a new local slot, sharing full pages and using a fresh page for the last partial page.

        DONATES self.

        Args:
            parent_local_id: Local slot id to clone from.
            child_local_id: Optional local slot id to clone into; allocated if None.
            seq_params: Per-sequence decoding parameters for the clone.

        Returns:
            updated GenState, child_local_id (which will be INVALID if allocation failed).
        """
        if isinstance(parent_local_id, int):
            parent_local_id = jnp.asarray(parent_local_id, dtype=jnp.int32)
        if child_local_id is not None and isinstance(child_local_id, int):
            child_local_id = jnp.asarray(child_local_id, dtype=jnp.int32)

        new_state, child_local_id = _clone_sequence(
            self,
            parent_local_id,
            child_local_id,
            seq_params=seq_params,
        )

        return new_state, child_local_id  # type: ignore


def _copy_clone_cache(cache: PageCache, decode_state: DecodeState, source, target, length) -> PageCache:
    page_size = decode_state.page_table.page_size

    def copy_partial_page(cache):
        last_page = length // page_size
        source_page = decode_state.sequences.page_indices["seq", source, "page", last_page].scalar()
        target_page = decode_state.sequences.page_indices["seq", target, "page", last_page].scalar()
        return cache.copy_page(source_page, target_page)

    cache = jax.lax.cond(length % page_size != 0, copy_partial_page, lambda cache: cache, cache)
    return cache.copy_sequence(source, target)


@functools.partial(jax.jit, donate_argnums=0)
def _clone_sequence(
    state,
    parent_local_id: jnp.ndarray,
    child_local_id: jnp.ndarray | None = None,
    *,
    seq_params: SeqDecodingParams | None = None,
) -> tuple["GenState", int]:
    decode_state = state.decode_state
    if child_local_id is None:
        decode_state, new_child = decode_state.reserve_slot()
        child_local_id = eqx.error_if(
            new_child, ~is_valid(new_child), "No free local slots available to clone sequence."
        )
    else:
        decode_state, assigned_id = decode_state.reserve_slot(child_local_id)
        child_local_id = eqx.error_if(
            child_local_id, assigned_id != child_local_id, "Requested clone slot already in use."
        )

    # Assign child sequence state (copies tokens up to prefix and kv_pages row)
    parent_kv_pages = decode_state.kv_pages["seq", parent_local_id]
    parent_page_indices = decode_state.sequences.page_indices["seq", parent_local_id]
    decode_state = decode_state.assign_seq(
        local_slot_id=child_local_id,
        tokens=decode_state.tokens["seq", parent_local_id],
        seq_len=decode_state.seq_lens["seq", parent_local_id],
        kv_pages=parent_kv_pages,
        page_indices=parent_page_indices,
        seq_params=seq_params,
    )
    # Record clone mapping on the child slot
    new_sequences = decode_state.sequences.set_clone_source(child_local_id, parent_local_id)
    decode_state = dataclasses.replace(decode_state, sequences=new_sequences)

    decode_state = decode_state.clone_pages_from(parent_local_id, child_local_id)

    src_len = decode_state.seq_lens["seq", parent_local_id].scalar()
    cache = _copy_clone_cache(state.cache, decode_state, parent_local_id, child_local_id, src_len)

    new_state = dataclasses.replace(state, decode_state=decode_state, cache=cache)
    return new_state, child_local_id


class PrefillWork(eqx.Module):
    """Plain data container describing host-side work required for a prefill flush."""

    queue: TokenQueue
    new_num_seqs: jnp.ndarray
    new_slot_ids: ht.i32[NamedArray, "seq"]  # type: ignore[name-defined]
    clone_targets: ht.i32[NamedArray, "seq"]  # type: ignore[name-defined]
    prompt_tokens: ht.i32[NamedArray, "seq position"]  # type: ignore[name-defined]
    prompt_lengths: ht.i32[NamedArray, "seq"]  # type: ignore[name-defined]
    seq_params: SeqDecodingParams
    has_clones: jax.Array
    cached_pages: NamedArray | None = None


def _compute_sample_indices(pos_ids, slot_ids, seq_lens, max_sample_indices):
    """
    Compute positions of last tokens per sequence inside a packed slice.

    Boundary when absolute pos_id equals the post-allocation seq_len - 1 for that sequence.
    """
    seq_lens_per_seq = seq_lens["seq", slot_ids]
    boundary_mask = pos_ids == (seq_lens_per_seq - 1)
    # jax.debug.print("pos_ids={pos} seq_lens={lens} boundary={b}", pos=pos_ids.array, lens=seq_lens_per_seq.array, b=boundary_mask.array)
    sample_indices = hax.where(
        boundary_mask,
        fill_value=INVALID,
        new_axis=pos_ids.resolve_axis("position").resize(max_sample_indices),
    )[0]
    return sample_indices


def _sample_sharded_positions(
    sampler: Sampler,
    logits: NamedArray,
    temperatures: NamedArray,
    top_ps: NamedArray,
    num_samples: jax.Array,
    keys: jax.Array,
) -> tuple[NamedArray, NamedArray]:
    sharding = named_sharding_of(logits.array)
    if sharding is None or sharding.mesh.empty or not sharding.spec or sharding.spec[0] is None:
        return sampler.sample_positions(logits, temperatures, top_ps=top_ps, num_samples=num_samples, key=keys)

    row_spec = PartitionSpec(sharding.spec[0])
    logits_spec = PartitionSpec(sharding.spec[0], None)
    positions = hax.arange(logits.resolve_axis("position"))
    top_ps = hax.where(positions < num_samples, top_ps, 1.0)

    def local_sample(local_logits, local_temps, local_top_ps, local_keys):
        rows = hax.Axis("position", local_logits.shape[0])
        tokens, scores = sampler.sample_positions(
            hax.named(local_logits, (rows, sampler.Vocab)),
            hax.named(local_temps, rows),
            top_ps=hax.named(local_top_ps, rows),
            num_samples=jnp.int32(rows.size),
            key=local_keys,
        )
        return tokens.array, scores.array

    sample = jax.shard_map(
        local_sample,
        mesh=sharding.mesh,
        in_specs=(logits_spec, row_spec, row_spec, row_spec),
        out_specs=(row_spec, row_spec),
        check_vma=False,
    )
    row_sharding = sharding.update(spec=row_spec)
    tokens, scores = sample(
        jax.reshard(logits.array, sharding.update(spec=logits_spec)),
        jax.reshard(temperatures.array, row_sharding),
        jax.reshard(top_ps.array, row_sharding),
        jax.reshard(keys, row_sharding),
    )
    gathered = sharding.update(spec=PartitionSpec())
    return hax.named(jax.reshard(tokens, gathered), "position"), hax.named(jax.reshard(scores, gathered), "position")


def _prefill_kernel(
    gen_state: GenState,
    model: LmHeadModel,
    sampler: Sampler,
    queue: TokenQueue,
    batch_info: PageBatchInfo,
    max_seqs_in_prefill: int,  # static
    *,
    has_clones: jax.Array,
) -> tuple[GenState, _DecodeOutputs]:
    """Run prefill using a fresh, local token queue. Newly sampled tokens are enqueued to the main decode queue via update_tokens."""

    tokens = queue.queued_tokens
    pos_ids = queue.queued_pos_ids
    slot_ids = queue.queued_slot_ids

    decode_state = gen_state.decode_state

    seq_lens = decode_state.seq_lens

    sample_indices = _compute_sample_indices(pos_ids, slot_ids, seq_lens, max_seqs_in_prefill)

    # jax.debug.print(
    #     "[_run_prefill] tokens={tokens} slots={slots} pos={pos} seq_lens={lens}",
    #     tokens=tokens.array,
    #     slots=slot_ids.array,
    #     pos=pos_ids.array,
    #     lens=decode_state.seq_lens.array,
    # )
    gen_state, logits_at_samples = gen_state.decode_batch(
        model, decode_state, batch_info, tokens, pos_ids, sample_indices
    )

    num_new_tokens = hax.sum(sample_indices != INVALID).scalar().astype(jnp.int32)
    # jax.debug.print(
    #     "[prefill] sample_count={num} queued_before={queued}",
    #     num=num_new_tokens,
    #     queued=gen_state.decode_state.num_queued_tokens,
    # )
    new_slot_ids = slot_ids["position", sample_indices]
    new_pos_ids = pos_ids["position", sample_indices]
    prng_keys = gen_state.decode_state.prng_keys_for(new_slot_ids, new_pos_ids)
    # jax.debug.print(
    #     "[_run_prefill] sample_indices={} new_slots={} new_pos={} prng_keys={}",
    #     sample_indices.array,
    #     new_slot_ids.array,
    #     new_pos_ids.array,
    #     prng_keys,
    # )

    temps = decode_state.temperature["seq", new_slot_ids]
    top_ps = decode_state.top_p["seq", new_slot_ids]

    new_tokens, log_probs = sampler.sample_positions(
        logits_at_samples, temps, top_ps=top_ps, num_samples=num_new_tokens, key=prng_keys
    )

    # Update decode_state (also enqueues into the main decode queue)
    decode_state = decode_state.update_tokens(new_tokens, new_slot_ids, log_probs, num_new_tokens)

    # Initialize outputs buffer and append prefill-sampled tokens
    outputs = _DecodeOutputs.init(
        max_tokens=decode_state.max_seqs * 2,
        max_seqs=decode_state.max_seqs,
        with_logprobs=True,
    )
    outputs = outputs.append(new_tokens, new_slot_ids, log_probs, num_new_tokens, decode_state.finished)
    gen_state = dataclasses.replace(gen_state, decode_state=decode_state)

    def sample_clones(state_and_outputs):
        state, prefill_outputs = state_and_outputs
        return _handle_clones(
            state,
            logits_at_samples,
            new_slot_ids,
            new_pos_ids,
            sampler,
            prefill_outputs,
        )

    gen_state, outputs = jax.lax.cond(has_clones, sample_clones, lambda result: result, (gen_state, outputs))

    # Device-side release of finished sequences (jit-safe)
    # jax.debug.print("[_run_prefill] output_tokens={} output_slots={}", outputs.tokens, outputs.slot_ids)

    # jax.debug.print(
    #     "[prefill] outputs_size={size} queued_after={queued}",
    #     size=outputs.num_tokens,
    #     queued=gen_state.decode_state.num_queued_tokens,
    # )
    return gen_state, outputs


def _seq_params_from_work(work: PrefillWork, idx: int) -> SeqDecodingParams:
    def select(x):
        if isinstance(x, NamedArray):
            return x["seq", idx]
        elif is_jax_array_like(x):
            return x[idx]
        else:
            raise TypeError(f"Unexpected type in seq_params: {type(x)}")

    return hax.tree_util.tree_map(select, work.seq_params)


def _apply_prefill_work(gen_state: GenState, work: PrefillWork) -> tuple[GenState, PageBatchInfo]:
    num_new = work.new_num_seqs.astype(jnp.int32)

    def primary(i: int, state: GenState) -> GenState:
        slot = work.new_slot_ids.array[i]

        def assign(gs: GenState) -> GenState:
            decode_state, _ = gs.decode_state.reserve_slot(slot)
            pages = None
            if work.cached_pages is not None:
                pages = work.cached_pages["seq", i]
                table = decode_state.page_table
                refs = table.page_ref_counts.at["page", pages].add(1, mode="drop")
                decode_state = dataclasses.replace(
                    decode_state, page_table=dataclasses.replace(table, page_ref_counts=refs)
                )
            decode_state = decode_state.assign_seq(
                local_slot_id=slot,
                tokens=work.prompt_tokens["seq", i],
                seq_len=work.prompt_lengths.array[i].astype(jnp.int32),
                kv_pages=pages,
                page_indices=pages,
                seq_params=_seq_params_from_work(work, i),
            )
            return dataclasses.replace(gs, decode_state=decode_state)

        is_primary = is_valid(slot) & ~is_valid(work.clone_targets.array[i])
        return jax.lax.cond(is_primary, assign, lambda gs: gs, state)

    def clone(i: int, state: GenState) -> GenState:
        slot = work.new_slot_ids.array[i]
        parent = work.clone_targets.array[i]

        def assign(gs: GenState) -> GenState:
            cloned, _ = gs.clone_sequence(parent, child_local_id=slot, seq_params=_seq_params_from_work(work, i))
            return cloned

        is_clone = is_valid(slot) & is_valid(parent)
        return jax.lax.cond(is_clone, assign, lambda gs: gs, state)

    gen_state = jax.lax.fori_loop(0, num_new, primary, gen_state)
    # Full prefix pages must exist before cloning, so parent prefill fills the shared pages.
    decode_state, batch_info = gen_state.decode_state.allocate_for_seq(
        token_slot_ids=work.queue.queued_slot_ids, token_pos_ids=work.queue.queued_pos_ids
    )
    gen_state = dataclasses.replace(gen_state, decode_state=decode_state)
    clone_scan_end = jnp.where(work.has_clones, num_new, 0)
    gen_state = jax.lax.fori_loop(0, clone_scan_end, clone, gen_state)
    return gen_state, batch_info


@functools.partial(jax.jit, donate_argnums=0, static_argnames=("max_seqs_in_prefill",))
def _run_prefill(
    gen_state: GenState,
    model: LmHeadModel,
    sampler: Sampler,
    work: PrefillWork,
    max_seqs_in_prefill: int,
) -> tuple[GenState, _DecodeOutputs]:
    gen_state, batch_info = _apply_prefill_work(gen_state, work)
    return _prefill_kernel(
        gen_state, model, sampler, work.queue, batch_info, max_seqs_in_prefill, has_clones=work.has_clones
    )


def _handle_clones(
    gen_state: GenState,
    logits: ht.Float[NamedArray, " position vocab"],  # type: ignore
    slot_ids: ht.Int[NamedArray, " position"],  # type: ignore
    pos_ids: ht.Int[NamedArray, " position"],  # type: ignore
    sampler: Sampler,
    outputs: _DecodeOutputs,
) -> tuple[GenState, _DecodeOutputs]:  # type: ignore
    """
    Sample alternative tokens for the given logits, slot_ids, pos_ids, and clone_targets.
    This is used for the `n>1` case of `n_generations` in the `Request` class.

    Uses ``gen_state.decode_state.clone_sources`` as a mapping from target local ids to source local ids.

    It's assumed that:
      1. gen_state already has the appropriate page table and decode state.
      2. logits/slot_ids/pos_ids are already sliced

    Returns the updated gen_state and a boolean array indicating which ids from `clone_targets` were sampled.
    """
    # Resolve axes
    CloneSeq = gen_state.decode_state.clone_sources.resolve_axis("seq")

    # For each clone source, find its index in the provided slot_ids (within this packed/sliced batch).
    # If not present, mark as INVALID.
    def find_src(i):
        src = gen_state.decode_state.clone_sources["seq", i].scalar()

        def do(src):
            # match positions where slot_ids == src; take first
            eq = (slot_ids == src).array
            idx = jnp.nonzero(eq, size=1, fill_value=INVALID)[0][0]
            return idx

        return jax.lax.cond(is_valid(src), do, lambda x: x, src)

    # source_indices tells us, for each sequence that is a clone target, the index in the
    # logits/slot_ids/pos_ids arrays of its source sequence.
    # INVALID if either no source or source not in this batch.
    source_indices = hax.named(hax.vmap(find_src, "seq")(jnp.arange(CloneSeq.size)), axis="seq")

    # Determine which clone targets can be sampled this step:
    # need a valid source index and a valid target id
    can_sample = source_indices != INVALID

    # Build a compact position index list of clones to process this time
    selected = hax.where(can_sample, fill_value=INVALID, new_axis=CloneSeq)[0]
    selected = selected.rename({"seq": "position"})

    num_new = hax.sum(selected != INVALID).scalar().astype(jnp.int32)
    # jax.debug.print("[prefill clones] clone_count={num}", num=num_new)

    # Gather per-clone data
    # Use a masked/guarded gather to keep shapes static. First entries are valid clones.
    selected_safe = hax.where(selected != INVALID, selected, 0)
    tgt_ids = selected_safe
    src_pos = source_indices["seq", selected_safe]
    src_ids = slot_ids["position", src_pos]
    logits_this_time = logits["position", src_pos]
    pos_ids_this_time = pos_ids["position", src_pos]

    # Sample clones from the same boundary logits as their sources
    temps = gen_state.decode_state.temperature["seq", tgt_ids]
    top_ps = gen_state.decode_state.top_p["seq", tgt_ids]
    prng_keys = gen_state.decode_state.prng_keys_for(tgt_ids, pos_ids_this_time)

    new_tokens, log_probs = sampler.sample_positions(
        logits_this_time, temps, top_ps=top_ps, num_samples=num_new, key=prng_keys
    )

    # update page table and cache for the clone targets
    decode_state = gen_state.decode_state
    cache = gen_state.cache

    def copy_prefilled_cache(i, cache):
        source = src_ids["position", i].scalar()
        target = tgt_ids["position", i].scalar()
        length = decode_state.seq_lens["seq", target].scalar()
        return _copy_clone_cache(cache, decode_state, source, target, length)

    cache = jax.lax.fori_loop(0, num_new, copy_prefilled_cache, cache)

    # Enqueue/update tokens for the clone targets (only the first num_new entries will be used)
    decode_state = decode_state.update_tokens(new_tokens, tgt_ids, log_probs, num_new)
    # Discharge processed clones so they are not reprocessed in subsequent flushes
    decode_state = decode_state.discharge_clone(tgt_ids, num_new)
    gen_state = dataclasses.replace(gen_state, decode_state=decode_state, cache=cache)

    # Append clone outputs
    outputs = outputs.append(new_tokens, tgt_ids, log_probs, num_new, gen_state.decode_state.finished)

    # Device-side release of finished sequences (jit-safe)
    return gen_state, outputs


@functools.partial(jax.jit, static_argnums=(3, 4), donate_argnames=("gen_state",))
def _run_generation_loop(
    gen_state: GenState,
    model: LmHeadModel,
    sampler: Sampler,
    max_tokens_per_round: int,
    max_rounds: int,
) -> tuple[GenState, _DecodeOutputs]:
    """Run autoregressive generation until all sequences finish or `max_rounds` reached."""

    def cond(state: tuple[GenState, _DecodeOutputs, jax.Array]):
        _gen_state, _outputs, step = state
        return (
            (step < max_rounds)
            & (_gen_state.decode_state.num_queued_tokens > 0)
            & (~hax.all(_gen_state.decode_state.finished)).scalar()
        )

    def body(state: tuple[GenState, _DecodeOutputs, jax.Array]) -> tuple[GenState, _DecodeOutputs, jax.Array]:
        gen_state, outputs, step = state

        # Pack the next chunk from the queue via DecodeState
        decode_state, packed_seq = gen_state.decode_state.pack_next_sequence(max_tokens_per_round)

        tokens = packed_seq.tokens
        pos_ids = packed_seq.pos_ids
        slot_ids = packed_seq.slot_ids

        # jax.debug.print(
        #     "[_run_gen_loop] tokens={tokens} slots={slots} pos={pos} seq_lens={lens}",
        #     tokens=tokens.array,
        #     slots=slot_ids.array,
        #     pos=pos_ids.array,
        #     lens=gen_state.decode_state.seq_lens.array,
        # )

        decode_state, binfo = decode_state.allocate_for_seq(token_slot_ids=slot_ids, token_pos_ids=pos_ids)

        # Decode rows are already in queue order, one predictor per active slot.
        # Keep that layout through the vocabulary projection when sampling on expert shards.
        max_sample_indices = min(decode_state.page_table.max_seqs, max_tokens_per_round)
        sample_locally = (
            isinstance(model, SnowballLMHeadModel)
            and model.has_expert_sharded_kv
            and decode_state.max_seqs > 1
            and max_sample_indices == max_tokens_per_round
        )
        sample_indices = None
        if not sample_locally:
            sample_indices = _compute_sample_indices(pos_ids, slot_ids, decode_state.seq_lens, max_sample_indices)

        # Decode logits and sample new tokens
        binfo = dataclasses.replace(binfo, is_decode=True)
        gen_state, logits_at_samples = gen_state.decode_batch(
            model, decode_state, binfo, tokens, pos_ids, sample_indices
        )

        if sample_indices is None:
            num_new_tokens = binfo.num_new_tokens
            new_slot_ids, new_pos_ids = slot_ids, pos_ids
        else:
            num_new_tokens = hax.sum(sample_indices != INVALID).scalar().astype(jnp.int32)
            new_slot_ids = slot_ids["position", sample_indices]
            new_pos_ids = pos_ids["position", sample_indices]
        prng_keys = decode_state.prng_keys_for(new_slot_ids, new_pos_ids)

        temps = decode_state.temperature["seq", new_slot_ids]
        top_ps = decode_state.top_p["seq", new_slot_ids]

        if sample_locally:
            new_tokens, log_probs = _sample_sharded_positions(
                sampler, logits_at_samples, temps, top_ps, num_new_tokens, prng_keys
            )
        else:
            new_tokens, log_probs = sampler.sample_positions(
                logits_at_samples, temps, top_ps=top_ps, num_samples=num_new_tokens, key=prng_keys
            )

        # Update decode state with the freshly sampled tokens (also enqueues them)
        decode_state = decode_state.update_tokens(new_tokens, new_slot_ids, log_probs, num_new_tokens)

        # Update the gen_state with all the new components
        new_gen_state = dataclasses.replace(gen_state, decode_state=decode_state)
        # Append non-stateful outputs for host-side extraction
        outputs = outputs.append(new_tokens, new_slot_ids, log_probs, num_new_tokens, decode_state.finished)

        # jax.debug.print(
        #     "[gen] step={step} outputs_size={size} queued_after={queued}",
        #     step=step,
        #     size=outputs.num_tokens,
        #     queued=new_gen_state.decode_state.num_queued_tokens,
        # )
        return new_gen_state, outputs, step + 1

    # Allocate an outputs buffer sized for this run
    outputs_buf = _DecodeOutputs.init(
        max_tokens=max(max_tokens_per_round * max_rounds, 1),
        max_seqs=gen_state.decode_state.max_seqs,
        with_logprobs=True,
    )
    init_state = (gen_state, outputs_buf, jnp.array(0, dtype=jnp.int32))
    final_gen_state, final_outputs, _ = jax.lax.while_loop(cond, body, init_state)
    # jax.debug.print("[gen] final outputs_size={size}", size=final_outputs.num_tokens)
    return final_gen_state, final_outputs


@dataclass
class GenerationResult:
    tokens: list[list[int]]
    logprobs: list[list[float]] | None
    total_generated: int


FIRST_TOKEN_LOGPROB = 0.0


@dataclass(frozen=True)
class TokenSequenceLogprobs:
    """Causal logprobs aligned with an input token sequence.

    The first token has no preceding context, so its logprob is the synthetic
    ``FIRST_TOKEN_LOGPROB`` sentinel and its top-token map contains only itself.
    """

    token_logprobs: list[float]
    top_token_logprobs: list[dict[int, float]]


def score_token_sequence_logprobs(
    model: LmHeadModel,
    token_ids: Sequence[int],
    top_k: int,
) -> TokenSequenceLogprobs:
    """Score a token sequence with a causal full forward pass."""
    if top_k < 1:
        raise ValueError("top_k must be at least 1")

    token_id_list = [int(token_id) for token_id in token_ids]
    if not token_id_list:
        return TokenSequenceLogprobs(token_logprobs=[], top_token_logprobs=[])

    token_logprobs = [FIRST_TOKEN_LOGPROB]
    top_token_logprobs = [{token_id_list[0]: FIRST_TOKEN_LOGPROB}]
    if len(token_id_list) == 1:
        return TokenSequenceLogprobs(token_logprobs=token_logprobs, top_token_logprobs=top_token_logprobs)

    Pos = hax.Axis("position", len(token_id_list))
    input_ids = hax.named(jnp.array(token_id_list, dtype=jnp.int32), Pos)
    pos_ids = hax.named(jnp.arange(len(token_id_list), dtype=jnp.int32), Pos)
    logits = model(input_ids=input_ids, attn_mask=AttentionMask.causal(), pos_ids=pos_ids, key=None)

    logits_array = logits.astype(jnp.float32).rearrange((Pos, model.Vocab)).array
    next_token_logprobs = jax.nn.log_softmax(logits_array[:-1], axis=-1)
    target_ids = jnp.array(token_id_list[1:], dtype=jnp.int32)
    scored_logprobs = next_token_logprobs[jnp.arange(len(target_ids)), target_ids]
    token_logprobs.extend(float(logprob) for logprob in jax.device_get(scored_logprobs))

    vocab_top_k = min(top_k, next_token_logprobs.shape[-1])
    top_values, top_indices = jax.lax.top_k(next_token_logprobs, vocab_top_k)
    top_values = np.asarray(jax.device_get(top_values))
    top_indices = np.asarray(jax.device_get(top_indices))
    for values, indices in zip(top_values, top_indices, strict=True):
        top_token_logprobs.append(
            {int(token_id): float(logprob) for token_id, logprob in zip(indices, values, strict=True)}
        )

    return TokenSequenceLogprobs(token_logprobs=token_logprobs, top_token_logprobs=top_token_logprobs)


@dataclass(frozen=True)
class _CachedPrompt:
    tokens: np.ndarray
    pages: np.ndarray


@dataclass(frozen=True)
class _PageReservation:
    private_pages: int
    shared_pages: np.ndarray


@dataclass
class _PageBudget:
    """Free pages after private reservations and one charge per distinct shared page."""

    remaining: int
    shared: np.ndarray

    def try_reserve(self, reservation: _PageReservation) -> bool:
        pages = reservation.shared_pages
        needed = reservation.private_pages + int(np.count_nonzero(~self.shared[pages]))
        if needed > self.remaining:
            return False
        self.shared[pages] = True
        self.remaining -= needed
        return True


def _window_working_set_pages(
    config: InferenceEngineConfig, table: PageTable, window: int, sequence_count: int
) -> int:
    # Budget every live tail and all new pages in the largest packed prefill.
    prefill_capacity = config.max_prefill_size or table.max_len_per_seq
    return (
        sequence_count * ((window + table.page_size - 1) // table.page_size + 1)
        + (prefill_capacity + table.page_size - 1) // table.page_size
        + config.max_seqs_in_prefill
    )


class InferenceEngine:
    """Encapsulates batch inference: prefill + decode + output extraction.

    Typical usage:

        svc = Engine.from_model(model, tokenizer, Vocab, max_seqs, max_pages, page_size, max_pages_per_seq, compute_dtype)
        texts = svc.generate(requests)
    """

    def __init__(
        self,
        *,
        model: LmHeadModel,
        tokenizer,
        cache: PageCache,
        decode_state: DecodeState,
        sampler: Sampler,
        config: InferenceEngineConfig,
        window_pages: WindowPageMap | None = None,
    ) -> None:
        """
        Args:
            model: Language model with :meth:`decode` and :meth:`initial_cache`.
            tokenizer: Tokenizer with `encode` and `decode` methods.
            cache: Pre-allocated KV cache matching the model and page table. **DONATED**
            decode_state: Initial decode state matching the cache's page table. **DONATED**
            sampler: Sampler instance for decoding.
            config: Engine configuration with sizing and decode parameters.
        """
        self.model = model
        self.tokenizer = tokenizer
        self.sampler = sampler
        self.gen_state: GenState = GenState(cache=cache, decode_state=decode_state, window_pages=window_pages)
        self._initial_decode_state = decode_state
        # Impute max_prefill_size if not set
        if config.max_prefill_size is None:
            config = dataclasses.replace(config, max_prefill_size=decode_state.page_table.max_len_per_seq)
        if config.max_retained_prompts and not isinstance(model, SnowballLMHeadModel):
            raise ValueError("Prompt prefix retention requires Snowball")
        self._cached_prompts: list[_CachedPrompt] = []
        self._page_reservations: dict[int, _PageReservation] = {}
        self.config = config
        # Track free local sequence slots as explicit ids (smallest id first to match allocator expectations).
        # Respect any pre-populated allocations in the provided PageTable.
        sequences = decode_state.sequences
        used_mask = np.asarray(jax.device_get(sequences.used_mask.array))
        free_slot_ids = [idx for idx, used in enumerate(used_mask) if not bool(used)]
        # Maintain free slots in ascending order to mirror PageTable's allocation policy.
        self.free_slots: list[int] = free_slot_ids
        # Mapping structures for active sequences
        # local_map: local slot id -> (request id, child id)
        # sequences: request id -> {child id -> local slot id}
        self.local_map: dict[int, tuple[int, int]] = {}
        self.sequences: dict[int, dict[int, int]] = {}
        # Results by request id -> choice -> DecodeResult
        self.results: dict[int, dict[int, DecodeResult]] = {}

    @classmethod
    def from_model_with_config(
        cls,
        model: LmHeadModel,
        tokenizer,
        config: InferenceEngineConfig,
        axis_resources: ResourceMapping | None = None,
    ) -> "InferenceEngine":
        """Build an engine using an EngineConfig for sizing knobs."""
        if isinstance(model, SnowballLMHeadModel):
            shards = model.inference_token_shards()
            prefill = config.max_prefill_size or config.max_pages_per_seq * config.page_size
            if prefill % shards or config.imputed_max_tokens_per_round % shards:
                raise ValueError(f"Snowball prefill and decode capacities must be divisible by {shards} token shards")
            # A small final batch must still supply whole rows to every shard.
            config = dataclasses.replace(
                config,
                prefill_bucket_sizes=tuple(size for size in config.prefill_bucket_sizes if size % shards == 0),
                decode_bucket_sizes=tuple(size for size in config.decode_bucket_sizes if size % shards == 0),
            )
        cache_resources = model.inference_cache_axis_resources
        if cache_resources:
            base_resources = current_thread_local_mapping() if axis_resources is None else axis_resources
            axis_resources = {**(base_resources or {}), **cache_resources}
        if config.max_pages is None:
            inferred_pages = _infer_max_pages_from_hbm(model, config, axis_resources)
            config = dataclasses.replace(config, max_pages=int(inferred_pages))

        max_pages_per_seq = config.max_pages_per_seq

        assert config.max_pages is not None

        table = PageTable.init(config.max_pages, config.max_seqs, config.page_size, max_pages_per_seq)
        window_pages = None
        window_capacity = config.window_cache_max_pages
        if window_capacity is not None:
            if not isinstance(model, SnowballLMHeadModel):
                raise ValueError("A compact window cache requires a Snowball model")
            window = model.config.sliding_window
            min_pages = _window_working_set_pages(config, table, window, config.max_seqs)
            if not min_pages <= window_capacity < table.num_pages:
                raise ValueError(f"Compact window cache capacity must be in [{min_pages}, {table.num_pages})")
            window_pages = WindowPageMap.init(table.num_pages, window_capacity, window)
            # Allocate one layer at a time and keep the KV head placement specified by Snowball.
            initialize_layer = eqx.filter_jit(model.initial_layer_cache)
            specs = model.layer_cache_specs(table.spec(), window_capacity)
            cache = ListCache(tuple(initialize_layer(spec, dtype=config.compute_dtype) for spec in specs))
        else:
            cache = hax.named_jit(model.initial_cache, axis_resources=axis_resources)(
                table.spec(), dtype=config.compute_dtype
            )
        decode_state = DecodeState.init(
            table,
            max_stop_seqs=config.max_stop_seqs,
            max_stop_tokens=config.max_stop_tokens,
            max_queued_tokens=config.max_queued_tokens,
        )
        vocab_axis = model.Vocab
        sampler = Sampler(vocab_axis, logprob_mode=config.logprob_mode)
        return cls(
            model=model,
            tokenizer=tokenizer,
            cache=cache,
            decode_state=decode_state,
            sampler=sampler,
            config=config,
            window_pages=window_pages,
        )

    def reset(self) -> None:
        """Free all local sequence slots and reset to the initial `DecodeState`.

        Keeps the KV cache memory allocated. Reuses current `PageTable` object with pages freed.
        """
        self.gen_state = eqx.filter_jit(self.gen_state.reset, donate="all")()
        self.free_slots = list(range(int(self.gen_state.decode_state.max_seqs)))
        self.local_map.clear()
        self.sequences.clear()
        self.results = {}
        self._cached_prompts.clear()
        self._page_reservations.clear()

    def score_token_logprobs(self, token_ids: Sequence[int], top_k: int) -> TokenSequenceLogprobs:
        """Score a token sequence under this engine's model."""
        return score_token_sequence_logprobs(self.model, token_ids, top_k)

    def _retained_page_refs(self, table: PageTable) -> np.ndarray:
        refs = np.zeros(table.num_pages, dtype=np.int32)
        for cached in self._cached_prompts:
            np.add.at(refs, cached.pages, 1)
        return refs

    def _page_budget(self, table: PageTable) -> _PageBudget:
        shared = np.zeros(table.num_pages, dtype=bool)
        private = 0
        for reservation in self._page_reservations.values():
            private += reservation.private_pages
            shared[reservation.shared_pages] = True
        return _PageBudget(table.num_pages - private - int(np.count_nonzero(shared)), shared)

    def _retain_batch_prompts(
        self,
        requests: Sequence[Request],
    ) -> None:
        state = self.gen_state.decode_state
        before = self._retained_page_refs(state.page_table)
        page_indices = jax.device_get(state.sequences.page_indices.array)
        for request in requests:
            rid = request.request_id
            page_count = len(request.prompt_tokens) // self.config.page_size
            if not page_count:
                continue
            pages = page_indices[self.sequences[rid][0], :page_count].copy()
            reservation = self._page_reservations[rid]
            private_pages = reservation.private_pages + len(reservation.shared_pages) - len(pages)
            self._page_reservations[rid] = _PageReservation(private_pages, pages)
            self._cached_prompts.append(_CachedPrompt(np.asarray(request.prompt_tokens, dtype=np.int32), pages))
        self._trim_retained_prompts(before)

    def _trim_retained_prompts(self, before: np.ndarray) -> None:
        state = self.gen_state.decode_state
        table = state.page_table
        after = self._retained_page_refs(table)
        budget = self._page_budget(table)
        available, shared = budget.remaining, budget.shared
        retained = np.count_nonzero((after > 0) & ~shared)
        while retained > available or len(self._cached_prompts) > self.config.max_retained_prompts:
            evict = 0
            if retained > available:
                evict = next(i for i, cached in enumerate(self._cached_prompts) if not np.all(shared[cached.pages]))
            pages = self._cached_prompts.pop(evict).pages
            np.add.at(after, pages, -1)
            retained -= np.count_nonzero((after[pages] == 0) & ~shared[pages])
        self._refresh_window_prompt_tails()
        change = after - before
        if np.any(change):
            delta = jax.device_put(change, table.page_ref_counts.array.sharding)
            table = dataclasses.replace(table, page_ref_counts=table.page_ref_counts + hax.named(delta, "page"))
            self.gen_state = dataclasses.replace(
                self.gen_state, decode_state=dataclasses.replace(state, page_table=table)
            )

    def _refresh_window_prompt_tails(self) -> None:
        window_pages = self.gen_state.window_pages
        if window_pages is None:
            return

        page_size = self.config.page_size
        retained_tail = (window_pages.window + page_size - 1) // page_size + 1
        mask = np.zeros(window_pages.logical_to_window.size, dtype=np.bool_)
        # Admission refreshes pins with all newly reserved slots before launching prefill.
        working_set = _window_working_set_pages(
            self.config, self.gen_state.decode_state.page_table, window_pages.window, len(self.local_map)
        )
        free = window_pages.window_to_logical.size - working_set
        # Give recent prompts their terminal window before retaining earlier spans.
        for distance in range(0, self.config.window_cache_retained_spans * retained_tail, retained_tail):
            start = -(distance + retained_tail)
            stop = -distance if distance else None
            for prompt in reversed(self._cached_prompts):
                if distance and not np.all(mask[prompt.pages[-retained_tail:]]):
                    break
                span = prompt.pages[start:stop]
                cost = int(np.count_nonzero(~mask[span]))
                if cost > free:
                    break
                mask[span] = True
                free -= cost
        pins = jax.device_put(mask, window_pages.terminal_pins.sharding)
        window_pages = dataclasses.replace(window_pages, terminal_pins=pins)
        self.gen_state = dataclasses.replace(self.gen_state, window_pages=window_pages)

    def _matching_prompt_pages(self, tokens: np.ndarray, window_residency: np.ndarray | None) -> np.ndarray:
        pages = np.empty(0, dtype=np.int32)
        window_pages = self.gen_state.window_pages
        page_size = self.config.page_size
        tail_pages = 0 if window_pages is None else (window_pages.window + page_size - 1) // page_size
        for cached in reversed(self._cached_prompts):
            # Leave one query so prefill can compute next-token logits.
            limit = min(len(tokens) - 1, len(cached.tokens))
            if limit // page_size <= len(pages):
                continue
            mismatches = tokens[:limit] != cached.tokens[:limit]
            first = int(np.argmax(mismatches))
            count = (first if mismatches[first] else limit) // page_size
            if window_residency is not None and count > len(pages):
                # A textual match can resume only where the previous window is resident.
                resident = window_residency[cached.pages[:count]] != INVALID
                if not resident[-tail_pages:].all():
                    boundaries = np.arange(1, count + 1)
                    unavailable = np.pad(np.cumsum(~resident, dtype=np.int32), (1, 0))
                    valid = unavailable[boundaries] == unavailable[np.maximum(boundaries - tail_pages, 0)]
                    eligible = boundaries[valid]
                    count = int(eligible[-1]) if eligible.size else 0
            if count > len(pages):
                pages = cached.pages[:count]
        return pages

    def _prefill_batch(
        self, batch: Sequence[Request], page_requirements: dict[int, _KvPageReservation]
    ) -> _DecodeOutputs | None:
        """Prefill the leading requests that fit the token, slot, and page budgets.

        `page_requirements` maps each active or queued request ID to its shared and
        per-choice KV reservation.

        Returns the prefill decode outputs, or None when no request fits.
        """
        # Build a single PrefillWork description and run prefill exactly once
        prefill_work = self._prefill_prompts(batch, page_requirements)
        if prefill_work is None:
            return None
        new_state = _run_prefill(
            self.gen_state, self.model, self.sampler, prefill_work, self.config.max_seqs_in_prefill
        )

        # _run_prefill returns (GenState, _DecodeOutputs)
        self.gen_state, outputs = new_state
        if self.config.max_retained_prompts:
            self._retain_batch_prompts([request for request in batch if request.request_id in self.sequences])
        return outputs

    def _kv_page_reservation(self, request: Request) -> _KvPageReservation:
        page_size = self.config.page_size
        shared_pages = len(request.prompt_tokens) // page_size
        # The final sampled token is returned without being written to the KV cache.
        max_tokens = min(int(request.decode_params.max_num_tokens), self.config.max_seq_len)
        kv_token_count = max(len(request.prompt_tokens), max_tokens - 1)
        pages_per_choice = (kv_token_count + page_size - 1) // page_size
        return _KvPageReservation(shared_pages, pages_per_choice - shared_pages)

    def _prefill_prompts(
        self, requests: Sequence[Request], page_requirements: dict[int, _KvPageReservation]
    ) -> PrefillWork | None:
        decode_state = self.gen_state.decode_state
        max_seqs_in_prefill = self.config.max_seqs_in_prefill
        max_prefill_size = self.config.max_prefill_size or self.model.Pos.size
        max_seq_len = decode_state.tokens.axis_size("position")
        max_slots = decode_state.max_seqs
        # Compact KV admits one choice per prompt, so a prefill needs no extra clone rows.
        if self.gen_state.window_pages is not None:
            max_slots = min(max_slots, max_seqs_in_prefill)
        active_choices = Counter(request_id for request_id, _ in self.local_map.values())
        reserved_pages = sum(page_requirements[rid].total(choices) for rid, choices in active_choices.items())
        available_pages = decode_state.page_table.num_pages - reserved_pages

        queue_tokens = np.full((max_prefill_size,), INVALID, dtype=jnp.int32)
        queue_slot_ids = np.full((max_prefill_size,), INVALID, dtype=jnp.int32)
        queue_pos_ids = np.full((max_prefill_size,), INVALID, dtype=jnp.int32)

        work_slot_ids = np.full((max_slots,), INVALID, dtype=np.int32)
        clone_targets = np.full((max_slots,), INVALID, dtype=np.int32)
        prompt_tokens = np.full((max_slots, max_seq_len), INVALID, dtype=np.int32)
        prompt_lengths = np.zeros((max_slots,), dtype=np.int32)

        prefix_pages = None
        table = decode_state.page_table
        if self.config.max_retained_prompts:
            prefix_pages = np.full((max_slots, table.pages_per_seq), INVALID, dtype=np.int32)
            budget = self._page_budget(table)
        window_pages = self.gen_state.window_pages
        residency = (
            None
            if window_pages is None or not self._cached_prompts
            else np.asarray(jax.device_get(window_pages.logical_to_window))
        )

        stop_tokens_template = decode_state.stop_tokens
        max_num_tokens = np.zeros((max_slots,), dtype=np.int32)
        temperatures = np.zeros((max_slots,), dtype=np.float32)
        top_ps = np.ones((max_slots,), dtype=np.float32)
        prng_keys = np.zeros((max_slots, 2), dtype=np.uint32)
        if stop_tokens_template is not None:
            stop_tokens = np.full(
                (
                    max_slots,
                    stop_tokens_template.axis_size("stop_seq"),
                    stop_tokens_template.axis_size("position"),
                ),
                INVALID,
                dtype=np.int32,
            )
        else:
            stop_tokens = None

        offset = 0
        num_primary = 0
        total_new = 0

        for request in requests:
            seq_tokens = request.prompt_tokens
            seq_params = request.decode_params

            if num_primary >= max_seqs_in_prefill or len(self.free_slots) < request.n_generations:
                break

            this_tokens = np.asarray(seq_tokens, dtype=np.int32)
            pages = self._matching_prompt_pages(this_tokens, residency) if prefix_pages is not None else None
            reused = len(pages) * self.config.page_size if pages is not None else 0
            end = offset + len(seq_tokens) - reused
            if end > max_prefill_size:
                break

            required_pages = page_requirements[request.request_id].total(request.n_generations)
            if pages is not None and prefix_pages is not None:
                reservation = _PageReservation(required_pages - len(pages), pages)
                if not budget.try_reserve(reservation):
                    break
                self._page_reservations[request.request_id] = reservation
                prefix_pages[total_new, : len(pages)] = pages
            elif required_pages > available_pages:
                break
            else:
                available_pages -= required_pages

            slot_id = int(self.free_slots.pop())
            queue_tokens[offset:end] = this_tokens[reused:]
            queue_slot_ids[offset:end] = slot_id
            queue_pos_ids[offset:end] = np.arange(reused, len(seq_tokens), dtype=np.int32)

            prefill_idx = total_new
            if prefill_idx >= max_slots:
                raise RuntimeError("Exceeded maximum slot instructions while building prefill work.")

            work_slot_ids[prefill_idx] = slot_id
            clone_targets[prefill_idx] = INVALID
            prompt_lengths[prefill_idx] = len(seq_tokens)
            prompt_tokens[prefill_idx, : len(seq_tokens)] = this_tokens

            max_num_tokens[prefill_idx] = min(int(seq_params.max_num_tokens), self.config.max_seq_len)
            temperatures[prefill_idx] = np.asarray(seq_params.temperature, dtype=np.float32).item()
            top_ps[prefill_idx] = np.asarray(seq_params.top_p, dtype=np.float32).item()
            prng_keys[prefill_idx] = np.asarray(seq_params.key, dtype=np.uint32)
            if stop_tokens is not None:
                if seq_params.stop_tokens is None:
                    stop_tokens[prefill_idx].fill(INVALID)
                else:
                    row = stop_tokens[prefill_idx]
                    row.fill(INVALID)
                    seq_stop = np.asarray(seq_params.stop_tokens.array)
                    seq_num_stops, seq_stop_len = seq_stop.shape
                    row[:seq_num_stops, -seq_stop_len:] = seq_stop

            rid = int(request.request_id)
            self.local_map[slot_id] = (rid, 0)
            self.sequences.setdefault(rid, {})[0] = slot_id

            offset = end
            num_primary += 1
            total_new += 1

            if request.n_generations > 1:
                parent_length = len(seq_tokens)
                for k in range(1, request.n_generations):
                    if not self.free_slots:
                        raise RuntimeError("Clone requested but no free local slots remained.")

                    requested_child_slot = self.free_slots.pop()
                    child_slot_id = int(requested_child_slot)
                    clone_idx = total_new
                    if clone_idx >= max_slots:
                        raise RuntimeError("Exceeded maximum slot instructions while adding clones.")

                    child_params = dataclasses.replace(seq_params, key=jax.random.fold_in(seq_params.key, k))

                    work_slot_ids[clone_idx] = child_slot_id
                    clone_targets[clone_idx] = slot_id
                    prompt_lengths[clone_idx] = parent_length
                    # Clones reuse prompt tokens from their parent; no need to copy here.
                    max_num_tokens[clone_idx] = max_num_tokens[prefill_idx]
                    temperatures[clone_idx] = np.asarray(child_params.temperature, dtype=np.float32).item()
                    top_ps[clone_idx] = np.asarray(child_params.top_p, dtype=np.float32).item()
                    prng_keys[clone_idx] = np.asarray(child_params.key, dtype=np.uint32)
                    if stop_tokens is not None:
                        stop_tokens[clone_idx] = stop_tokens[prefill_idx]

                    self.local_map[child_slot_id] = (rid, k)
                    self.sequences.setdefault(rid, {})[k] = child_slot_id

                    total_new += 1

        if offset == 0:
            return None

        if self._cached_prompts:
            self._trim_retained_prompts(self._retained_page_refs(table))
        capacity = _token_bucket(offset, self.config.prefill_bucket_sizes, max_prefill_size)
        prefill_queue = TokenQueue(
            queued_tokens=hax.named(jnp.asarray(queue_tokens[:capacity], dtype=jnp.int32), axis="position"),
            queued_slot_ids=hax.named(jnp.asarray(queue_slot_ids[:capacity], dtype=jnp.int32), axis="position"),
            queued_pos_ids=hax.named(jnp.asarray(queue_pos_ids[:capacity], dtype=jnp.int32), axis="position"),
            num_queued_tokens=jnp.array(offset, dtype=jnp.int32),
        )

        return PrefillWork(
            queue=prefill_queue,
            new_num_seqs=jnp.array(total_new, dtype=jnp.int32),
            has_clones=jnp.asarray(total_new > num_primary),
            new_slot_ids=hax.named(jnp.asarray(work_slot_ids, dtype=jnp.int32), axis="seq"),
            clone_targets=hax.named(jnp.asarray(clone_targets, dtype=jnp.int32), axis="seq"),
            prompt_tokens=hax.named(jnp.asarray(prompt_tokens, dtype=jnp.int32), axis=("seq", "position")),
            prompt_lengths=hax.named(jnp.asarray(prompt_lengths, dtype=jnp.int32), axis="seq"),
            cached_pages=None if prefix_pages is None else hax.named(jnp.asarray(prefix_pages), ("seq", "page")),
            seq_params=SeqDecodingParams(
                max_num_tokens=jnp.asarray(max_num_tokens, dtype=jnp.int32),
                stop_tokens=(
                    None
                    if stop_tokens is None
                    else hax.named(jnp.asarray(stop_tokens, dtype=jnp.int32), axis=("seq", "stop_seq", "position"))
                ),
                temperature=jnp.asarray(temperatures, dtype=jnp.float32),
                top_p=jnp.asarray(top_ps, dtype=jnp.float32),
                key=jnp.asarray(prng_keys, dtype=jnp.uint32),
            ),
        )

    def _validate_generation_requests(self, requests: Sequence[Request]) -> None:
        if len({request.request_id for request in requests}) != len(requests):
            raise ValueError("Request IDs must be unique within a generation batch")
        max_prefill = self.config.max_prefill_size or self.model.Pos.size
        if any(not 0 < len(request.prompt_tokens) <= max_prefill for request in requests):
            raise ValueError("Prompts must be nonempty and fit within max_prefill_size")
        if any(len(request.prompt_tokens) >= self.config.max_seq_len for request in requests):
            raise ValueError("Prompts must leave room for generation within max_seq_len")
        if any(request.n_generations < 1 for request in requests):
            raise ValueError("Every request must ask for at least one generation")

        page_table = self.gen_state.decode_state.page_table
        max_needed = max(int(r.n_generations) for r in requests)
        if self.gen_state.window_pages is not None and max_needed != 1:
            raise ValueError("A compact window cache requires one generation per request")
        if max_needed > page_table.max_seqs:
            raise ValueError(
                f"A request asks for {max_needed} generations, exceeding max_seqs ({page_table.max_seqs})."
            )

    def generate(self, requests: Sequence[Request], step_callback=None) -> GenerationResult:
        """Generate tokens for a batch of Requests.

        Each Request provides prompt_tokens, decode_params, and n_generations (clones).
        Returns a GenerationResult with choices in request order.

        Args:
            requests: Sequence of generation requests
            step_callback: Optional callback function called at each decode iteration with iteration number
        """
        if not requests:
            return GenerationResult(tokens=[], logprobs=[], total_generated=0)
        self._validate_generation_requests(requests)
        page_requirements = {request.request_id: self._kv_page_reservation(request) for request in requests}
        num_pages = self.gen_state.decode_state.page_table.num_pages
        if any(page_requirements[req.request_id].total(req.n_generations) > num_pages for req in requests):
            raise ValueError("A request and its choices must fit within the KV page table")

        # Only a completed batch may be reused. An interrupted batch needs a full reset.
        if not self.config.max_retained_prompts or self.local_map:
            self.reset()
        else:
            self.sequences.clear()
            self.results.clear()

        # Track outputs and finished flags using self.results for only this call's requests
        call_rids = [int(r.request_id) for r in requests]
        expected_children: dict[int, int] = {rid: int(r.n_generations) for rid, r in zip(call_rids, requests)}
        # Initialize fresh result buckets for this call
        for rid in call_rids:
            self.results[rid] = {
                k: DecodeResult(id=rid, choice=k, token_list=[]) for k in range(expected_children[rid])
            }

        # Validate requested stop-token shapes against configured capacity; do not resize dynamically
        ds = self.gen_state.decode_state
        cur_stop_seqs = 0 if ds.stop_tokens is None else ds.stop_tokens.axis_size("stop_seq")
        cur_stop_len = 0 if ds.stop_tokens is None else ds.stop_tokens.axis_size("position")
        req_stop_seqs = 0
        req_stop_len = 0
        for req in requests:
            st = req.decode_params.stop_tokens
            if st is None:
                continue
            req_stop_seqs = max(req_stop_seqs, int(st.axis_size("stop_seq")))
            req_stop_len = max(req_stop_len, int(st.axis_size("position")))
        if req_stop_seqs > 0 or req_stop_len > 0:
            if ds.stop_tokens is None:
                raise ValueError(
                    f"Requested stop tokens (seqs={req_stop_seqs}, len={req_stop_len}) but service was initialized "
                    f"without stop-token capacity. Recreate service with nonzero max_stop_seqs/max_stop_tokens."
                )
            if req_stop_seqs > cur_stop_seqs or req_stop_len > cur_stop_len:
                raise ValueError(
                    "Requested stop-token configuration exceeds service capacity: "
                    f"required (seqs={req_stop_seqs}, len={req_stop_len}) > "
                    f"configured (seqs={cur_stop_seqs}, len={cur_stop_len}). "
                    "Increase max_stop_seqs/max_stop_tokens when constructing the service."
                )

        time_in = time.time()

        def _all_done() -> bool:
            for rid, n_kids in expected_children.items():
                kid_map = self.results.get(rid, {})
                for cid in range(n_kids):
                    dr = kid_map.get(cid)
                    if dr is None or not dr.done:
                        return False
            return True

        pending = list(requests)
        decode_iteration = 0
        while not _all_done():
            if pending and self.free_slots:
                prefill_outputs = self._prefill_batch(pending, page_requirements)
                if prefill_outputs is not None:
                    self._extract_outputs(prefill_outputs)
                    pending = [request for request in pending if request.request_id not in self.sequences]
                    continue

            # Call step callback if provided
            if step_callback is not None:
                step_callback(decode_iteration)

            iter_start = time.time()

            future_state, decode_outputs = _run_generation_loop(
                self.gen_state,
                self.model,
                self.sampler,
                _token_bucket(
                    len(self.local_map), self.config.decode_bucket_sizes, self.config.imputed_max_tokens_per_round
                ),
                self.config.max_rounds,
            )
            submit_done = time.time()
            # Time spent with device executing (and the host thread waiting)
            self.gen_state = future_state
            device_time = time.time() - submit_done

            extract_start = time.time()
            new_tokens = self._extract_outputs(decode_outputs)
            extract_time = time.time() - extract_start

            iter_end = time.time()
            iter_time = iter_end - iter_start
            # Host time is everything except the device execution wait
            host_time = max(iter_time - device_time, 0.0)
            submit_time = submit_done - iter_start
            if iter_time > 0:
                tps_total = new_tokens / iter_time
                logger.info(
                    f"Decode iter: total {iter_time:.3f}s (device {device_time:.3f}s, host {host_time:.3f}s, "
                    f"submit {submit_time:.3f}s), "
                    f"{tps_total:.2f} tok/s, {new_tokens} new"
                    f" (extract {extract_time:.3f}s)"
                )

            decode_iteration += 1

            if new_tokens == 0:
                raise RuntimeError("Inference made no progress with unfinished requests")

        # Assemble outputs in the order of the requests for this call
        outputs_list: list[list[int]] = []
        logprobs_list: list[list[float]] = []
        total_prompt_tokens = 0
        for r in requests:
            rid = int(r.request_id)
            total_prompt_tokens += len(r.prompt_tokens) * int(r.n_generations)
            # Initialize result buckets for this rid if not present
            kid_map = self.results.get(rid, {})
            for k in range(int(r.n_generations)):
                dr = kid_map.get(k)
                if dr is None:
                    # Ensure a placeholder exists to avoid KeyErrors
                    kid_map[k] = DecodeResult(id=rid, choice=k, token_list=[])
                    dr = kid_map[k]
                outputs_list.append(dr.token_list)
                logprobs_list.append(dr.logprobs if dr.logprobs is not None else [])
            self.results[rid] = kid_map
        total_generated = sum(len(seq_outputs) for seq_outputs in outputs_list)
        total_time = time.time() - time_in
        tps_overall = (total_generated / total_time) if total_time > 0 else 0.0
        logger.debug(f"Batch generated in {total_time:.2f}s, {total_generated} tokens, {tps_overall:.2f} tok/s")
        # Clear results for these requests now that we've assembled outputs
        for rid in call_rids:
            if rid in self.results:
                self.results.pop(rid, None)
        return GenerationResult(tokens=outputs_list, logprobs=logprobs_list, total_generated=total_generated)

    def write_kernel_jaxprs(self, path, log_artifacts: bool = True):
        """
        Write out jaxpr and hlo for the generation loop to the given path.
        """
        traced = _run_generation_loop.trace(
            self.gen_state,
            self.model,
            self.sampler,
            # TODO: tune max_tokens_per_round
            self.config.imputed_max_tokens_per_round,
            self.config.max_rounds,
        )
        with open_url(os.path.join(path, "gen_loop.jaxpr.txt.gz"), "w", compression="infer") as f:
            f.write(str(traced.jaxpr))
        with open_url(os.path.join(path, "gen_loop.hlo.txt.gz"), "w", compression="infer") as f:
            f.write(traced.lower().as_text())

        def _create_dummy_work():
            max_slots = self.config.max_seqs_in_prefill
            max_len = self.config.max_prefill_size
            prefill_queue = TokenQueue(
                queued_tokens=hax.zeros({"position": max_len}, dtype=jnp.int32),
                queued_slot_ids=hax.zeros({"position": max_len}, dtype=jnp.int32),
                queued_pos_ids=hax.zeros({"position": max_len}, dtype=jnp.int32),
                num_queued_tokens=jnp.zeros((), dtype=jnp.int32),
            )

            return PrefillWork(
                queue=prefill_queue,
                new_num_seqs=jnp.array(0, dtype=jnp.int32),
                has_clones=jnp.asarray(False),
                new_slot_ids=hax.zeros({"seq": max_slots}, dtype=jnp.int32),
                clone_targets=hax.zeros({"seq": max_slots}, dtype=jnp.int32),
                prompt_tokens=hax.zeros({"seq": max_slots, "position": max_len}, dtype=jnp.int32),
                prompt_lengths=hax.zeros({"seq": max_slots}, dtype=jnp.int32),
                seq_params=SeqDecodingParams(
                    max_num_tokens=jnp.zeros(max_slots, dtype=jnp.int32),
                    stop_tokens=None,
                    temperature=jnp.zeros(max_slots, dtype=jnp.float32),
                    top_p=jnp.ones(max_slots, dtype=jnp.float32),
                    key=jnp.zeros((max_slots, 2), dtype=jnp.uint32),
                ),
            )

        prefill_traced = _run_prefill.trace(
            self.gen_state,
            self.model,
            self.sampler,
            eqx.filter_eval_shape(_create_dummy_work),
            self.config.max_seqs_in_prefill,
        )
        with open_url(os.path.join(path, "run_prefill.jaxpr.txt.gz"), "w", compression="infer") as f:
            f.write(str(prefill_traced.jaxpr))
        with open_url(os.path.join(path, "run_prefill.hlo.txt.gz"), "w", compression="infer") as f:
            f.write(prefill_traced.lower().as_text())

        if log_artifacts:
            levanter.tracker.current_tracker().log_artifact(path, name="generation_kernels")
            logger.info(f"Written trace info to {path} and logged artifacts")
        else:
            logger.info(f"Written trace info to {path}")

    def _extract_outputs(self, pending_outputs: _DecodeOutputs | None) -> int:
        """Append newly available tokens into outputs per (request_id, child_id).

        Returns number of new tokens appended.
        """
        if pending_outputs is None:
            return 0

        # Pull the entire buffer in one host op
        pending_outputs = jax.device_get(pending_outputs)
        n = int(pending_outputs.num_tokens)
        fins = pending_outputs.finished.array
        toks_arr = pending_outputs.tokens.array
        sids_arr = pending_outputs.slot_ids.array

        appended = 0
        unmapped = 0
        for i in range(n):
            local_slot = int(sids_arr[i])
            tok = int(toks_arr[i])
            info = self.local_map.get(local_slot)
            if info is None:
                unmapped += 1
                continue
            rid, cid = info
            dr = self.results.setdefault(rid, {}).setdefault(cid, DecodeResult(id=rid, choice=cid, token_list=[]))
            dr.token_list.append(tok)
            if pending_outputs.logprobs is not None:
                dr.logprobs.append(float(pending_outputs.logprobs.array[i]))
            dr.tokens_decoded += 1
            appended += 1

        # Finish outputs before releasing slots, so a new request can reuse them.
        released_slots = []
        for local_slot, is_done in enumerate(fins):
            if not bool(is_done):
                continue
            info = self.local_map.get(local_slot)
            if info is None:
                continue
            rid, cid = info
            dr = self.results.setdefault(rid, {}).setdefault(cid, DecodeResult(id=rid, choice=cid, token_list=[]))
            dr.done = True
            del self.local_map[local_slot]
            if self._page_reservations and all(choice.done for choice in self.results[rid].values()):
                self._page_reservations.pop(rid)
            released_slots.append(local_slot)

            if logger.isEnabledFor(logging.DEBUG):
                try:
                    full_text = self.tokenizer.decode(dr.token_list, skip_special_tokens=False)
                    logger.debug(f"[Request {rid}, Choice {cid}] FINAL ({dr.tokens_decoded} tokens): '{full_text}'")
                except Exception as e:
                    logger.error(
                        f"[Request {rid}, Choice {cid}] FINAL ({dr.tokens_decoded} tokens): <decode_error: {e}>"
                    )

        if released_slots:
            decode_state = _release_finished_slots(self.gen_state.decode_state, jnp.asarray(fins))
            self.gen_state = dataclasses.replace(self.gen_state, decode_state=decode_state)
            self.free_slots.extend(released_slots)
        logger.debug(
            "extract: appended=%d (drained=%d) unmapped=%d finished=%d", appended, n, unmapped, len(released_slots)
        )

        return appended
