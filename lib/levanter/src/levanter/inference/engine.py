# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

import dataclasses
import functools
import logging
import os
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import NamedTuple, Optional, Sequence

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
from levanter.compat.hf_generation_config import stop_token_ids
from levanter.inference.jit_scheduler import (
    DecodeState,
    FinishReason,
    _CapturedRoutes,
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
_abort_slots = jax.jit(DecodeState.abort_slots, donate_argnums=0)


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

    def __post_init__(self):
        if self.max_rounds < 1:
            raise ValueError("max_rounds must be positive")

        # this one is only required because of clones. If we really care, we could relax this
        if self.max_queued_tokens < self.max_seqs:
            raise ValueError("max_queued_tokens must be >= max_seqs")

        if self.max_queued_tokens < self.imputed_max_tokens_per_round:
            raise ValueError("max_queued_tokens must be >= max_tokens_per_round")

        if self.max_queued_tokens < self.max_seqs_in_prefill:
            raise ValueError("max_queued_tokens must be >= max_seqs_in_prefill")

    def prompt_length_error(self, length: int) -> str | None:
        """Return the admission error for a prompt before it joins a generation batch."""
        if length <= 0 or (self.max_prefill_size is not None and length > self.max_prefill_size):
            return "Prompts must be nonempty and fit within max_prefill_size"
        if length >= self.max_seq_len:
            return "Prompts must leave room for generation within max_seq_len"
        return None

    @property
    def imputed_max_tokens_per_round(self) -> int:
        """Return explicit `max_tokens_per_round` or default to `max_seqs` when unset."""
        return self.max_tokens_per_round if self.max_tokens_per_round is not None else self.max_seqs

    @property
    def max_pages_per_seq(self) -> int:
        return (self.max_seq_len + self.page_size - 1) // self.page_size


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
    finish_reason: FinishReason = FinishReason.RUNNING
    logprobs: list[float] = field(default_factory=list)

    @property
    def done(self) -> bool:
        return self.finish_reason != FinishReason.RUNNING


class _DecodedBatch(NamedTuple):
    state: "GenState"
    logits: NamedArray
    routes: _CapturedRoutes | None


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
        slot_ids: NamedArray,
        routes: _CapturedRoutes | None,
    ) -> _DecodedBatch:
        """Update KV state and optional expert routes, returning logits for sampled rows.

        With no indices, keep all decode rows sharded for local sampling.
        """
        window_pages = self.window_pages
        window_batch = None
        if window_pages is not None:
            window_pages, window_batch = window_pages.remap(decode_state.sequences, batch)

        if routes is not None:
            if not isinstance(model, SnowballLMHeadModel):
                raise ValueError("Expert route capture requires a Snowball model")
            result = model.decode_with_routes(
                tokens, self.cache, batch, pos_ids, sample_indices=sample_indices, window_batch=window_batch
            )
            logits, cache = result.logits, result.cache
            assert result.routes is not None
            routes = routes.append(result.routes, slot_ids, pos_ids, batch.num_new_tokens)
        elif window_batch is not None:
            assert isinstance(model, SnowballLMHeadModel)
            logits, cache = model.decode(
                tokens, self.cache, batch, pos_ids, logit_positions=sample_indices, window_batch=window_batch
            )
        else:
            logits, cache = model.decode(tokens, self.cache, batch, pos_ids, logit_positions=sample_indices)
        if sample_indices is not None:
            logits = hax.shard(logits, {})
        state = dataclasses.replace(self, cache=cache, window_pages=window_pages)
        return _DecodedBatch(state, logits, routes)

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


def _route_dtype(model: SnowballLMHeadModel) -> jnp.dtype:
    return jnp.dtype(jnp.uint8 if model.config.num_experts <= 256 else jnp.int32)


def _capture_buffer(model: LmHeadModel, capacity: int) -> _CapturedRoutes:
    if not isinstance(model, SnowballLMHeadModel):
        raise ValueError("Expert route capture requires a Snowball model")
    config = model.config
    return _CapturedRoutes.init(capacity, config.num_layers, config.num_experts_per_token, _route_dtype(model))


def _sample_sharded_positions(
    sampler: Sampler, logits: NamedArray, temperatures: NamedArray, top_ps: NamedArray, keys: jax.Array
) -> tuple[NamedArray, NamedArray]:
    sharding = named_sharding_of(logits.array)
    if sharding is None or sharding.mesh.empty or not sharding.spec or sharding.spec[0] is None:
        return hax.vmap(sampler, "position")(logits, temperatures, top_ps=top_ps, key=keys)

    row_spec = PartitionSpec(sharding.spec[0])
    logits_spec = PartitionSpec(sharding.spec[0], None)

    def local_sample(local_logits, local_temps, local_top_ps, local_keys):
        rows = hax.Axis("position", local_logits.shape[0])
        tokens, scores = hax.vmap(sampler, "position")(
            hax.named(local_logits, (rows, sampler.Vocab)),
            hax.named(local_temps, rows),
            top_ps=hax.named(local_top_ps, rows),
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
    capture_routes: bool = False,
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
    route_buffer = _capture_buffer(model, tokens.size) if capture_routes else None
    decoded = gen_state.decode_batch(
        model, decode_state, batch_info, tokens, pos_ids, sample_indices, slot_ids, route_buffer
    )
    gen_state = decoded.state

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
        decoded.logits, temps, top_ps=top_ps, num_samples=num_new_tokens, key=prng_keys
    )

    # Update decode_state (also enqueues into the main decode queue)
    decode_state = decode_state.update_tokens(new_tokens, new_slot_ids, log_probs, num_new_tokens)

    # Initialize outputs buffer and append prefill-sampled tokens
    outputs = _DecodeOutputs.init(
        max_tokens=decode_state.max_seqs * 2,
        max_seqs=decode_state.max_seqs,
        with_logprobs=True,
    )
    outputs = outputs.append(new_tokens, new_slot_ids, log_probs, num_new_tokens, decode_state.finish_reasons)
    gen_state = dataclasses.replace(gen_state, decode_state=decode_state)

    def sample_clones(state_and_outputs):
        state, prefill_outputs = state_and_outputs
        return _handle_clones(
            state,
            decoded.logits,
            new_slot_ids,
            new_pos_ids,
            sampler,
            prefill_outputs,
        )

    gen_state, outputs = jax.lax.cond(has_clones, sample_clones, lambda result: result, (gen_state, outputs))
    outputs = dataclasses.replace(outputs, routes=decoded.routes)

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
            decode_state = decode_state.assign_seq(
                local_slot_id=slot,
                tokens=work.prompt_tokens["seq", i],
                seq_len=work.prompt_lengths.array[i].astype(jnp.int32),
                kv_pages=None,
                page_indices=None,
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


@functools.partial(jax.jit, donate_argnums=0, static_argnames=("max_seqs_in_prefill", "capture_routes"))
def _run_prefill(
    gen_state: GenState,
    model: LmHeadModel,
    sampler: Sampler,
    work: PrefillWork,
    max_seqs_in_prefill: int,
    capture_routes: bool = False,
) -> tuple[GenState, _DecodeOutputs]:
    gen_state, batch_info = _apply_prefill_work(gen_state, work)
    return _prefill_kernel(
        gen_state,
        model,
        sampler,
        work.queue,
        batch_info,
        max_seqs_in_prefill,
        has_clones=work.has_clones,
        capture_routes=capture_routes,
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
    outputs = outputs.append(new_tokens, tgt_ids, log_probs, num_new, gen_state.decode_state.finish_reasons)

    # Device-side release of finished sequences (jit-safe)
    return gen_state, outputs


@functools.partial(jax.jit, static_argnums=(3, 4, 5), donate_argnames=("gen_state",))
def _run_generation_loop(
    gen_state: GenState,
    model: LmHeadModel,
    sampler: Sampler,
    max_tokens_per_round: int,
    max_rounds: int,
    capture_routes: bool = False,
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
        decoded = gen_state.decode_batch(
            model, decode_state, binfo, tokens, pos_ids, sample_indices, slot_ids, outputs.routes
        )
        gen_state = decoded.state
        outputs = dataclasses.replace(outputs, routes=decoded.routes)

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
            new_tokens, log_probs = _sample_sharded_positions(sampler, decoded.logits, temps, top_ps, prng_keys)
        else:
            new_tokens, log_probs = sampler.sample_positions(
                decoded.logits, temps, top_ps=top_ps, num_samples=num_new_tokens, key=prng_keys
            )

        # Update decode state with the freshly sampled tokens (also enqueues them)
        decode_state = decode_state.update_tokens(new_tokens, new_slot_ids, log_probs, num_new_tokens)

        # Update the gen_state with all the new components
        new_gen_state = dataclasses.replace(gen_state, decode_state=decode_state)
        # Append non-stateful outputs for host-side extraction
        outputs = outputs.append(new_tokens, new_slot_ids, log_probs, num_new_tokens, decode_state.finish_reasons)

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
    if capture_routes:
        outputs_buf = dataclasses.replace(outputs_buf, routes=_capture_buffer(model, outputs_buf.max_queued_tokens))
    init_state = (gen_state, outputs_buf, jnp.array(0, dtype=jnp.int32))
    final_gen_state, final_outputs, _ = jax.lax.while_loop(cond, body, init_state)
    # jax.debug.print("[gen] final outputs_size={size}", size=final_outputs.num_tokens)
    return final_gen_state, final_outputs


@dataclass(frozen=True)
class GeneratedExpertRoutes:
    expert_ids: np.ndarray  # [layer, position, expert_slot]
    valid: np.ndarray  # [position], terminal token may have no route yet


@dataclass
class GenerationResult:
    tokens: list[list[int]]
    logprobs: list[list[float]] | None
    total_generated: int
    finish_reasons: list[FinishReason]
    expert_routes: list[GeneratedExpertRoutes] | None = None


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
            page_size = table.page_size
            window = model.config.sliding_window
            prefill_size = config.max_prefill_size or table.max_len_per_seq
            # Pin one tail per active request and budget all writes during the largest prefill.
            tail_pages = (window + page_size - 1) // page_size + 1
            prefill_pages = (prefill_size + page_size - 1) // page_size + config.max_seqs_in_prefill
            min_pages = config.max_seqs * tail_pages + prefill_pages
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
            generation_stop_ids=(
                tuple(stop_token_ids(tokenizer, tokenizer.chat_template)) if tokenizer is not None else ()
            ),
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

    def score_token_logprobs(self, token_ids: Sequence[int], top_k: int) -> TokenSequenceLogprobs:
        """Score a token sequence under this engine's model."""
        return score_token_sequence_logprobs(self.model, token_ids, top_k)

    def _prefill_batch(
        self, batch: Sequence[Request], page_requirements: dict[int, _KvPageReservation], capture_routes: bool = False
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
            self.gen_state, self.model, self.sampler, prefill_work, self.config.max_seqs_in_prefill, capture_routes
        )

        # _run_prefill returns (GenState, _DecodeOutputs)
        self.gen_state, outputs = new_state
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

        stop_tokens_template = decode_state.stop_tokens
        max_num_tokens = np.zeros((max_slots,), dtype=np.int32)
        temperatures = np.zeros((max_slots,), dtype=np.float32)
        top_ps = np.ones((max_slots,), dtype=np.float32)
        ignore_eos = np.zeros((max_slots,), dtype=np.bool_)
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

            if len(seq_tokens) + offset > queue_tokens.shape[0] or num_primary >= max_seqs_in_prefill:
                break

            required_pages = page_requirements[request.request_id].total(request.n_generations)
            if len(self.free_slots) < request.n_generations or required_pages > available_pages:
                break
            available_pages -= required_pages

            requested_slot = self.free_slots.pop()
            slot_id = int(requested_slot)

            this_tokens = np.asarray(seq_tokens, dtype=np.int32)
            queue_tokens[offset : offset + len(seq_tokens)] = this_tokens
            queue_slot_ids[offset : offset + len(seq_tokens)] = slot_id
            queue_pos_ids[offset : offset + len(seq_tokens)] = np.arange(len(seq_tokens), dtype=np.int32)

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
            ignore_eos[prefill_idx] = np.asarray(seq_params.ignore_eos).item()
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

            offset += len(seq_tokens)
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
                    ignore_eos[clone_idx] = ignore_eos[prefill_idx]
                    prng_keys[clone_idx] = np.asarray(child_params.key, dtype=np.uint32)
                    if stop_tokens is not None:
                        stop_tokens[clone_idx] = stop_tokens[prefill_idx]

                    self.local_map[child_slot_id] = (rid, k)
                    self.sequences.setdefault(rid, {})[k] = child_slot_id

                    total_new += 1

        if offset == 0:
            return None

        prefill_queue = TokenQueue(
            queued_tokens=hax.named(jnp.asarray(queue_tokens, dtype=jnp.int32), axis="position"),
            queued_slot_ids=hax.named(jnp.asarray(queue_slot_ids, dtype=jnp.int32), axis="position"),
            queued_pos_ids=hax.named(jnp.asarray(queue_pos_ids, dtype=jnp.int32), axis="position"),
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
            seq_params=SeqDecodingParams(
                max_num_tokens=jnp.asarray(max_num_tokens, dtype=jnp.int32),
                stop_tokens=(
                    None
                    if stop_tokens is None
                    else hax.named(jnp.asarray(stop_tokens, dtype=jnp.int32), axis=("seq", "stop_seq", "position"))
                ),
                temperature=jnp.asarray(temperatures, dtype=jnp.float32),
                top_p=jnp.asarray(top_ps, dtype=jnp.float32),
                ignore_eos=jnp.asarray(ignore_eos),
                key=jnp.asarray(prng_keys, dtype=jnp.uint32),
            ),
        )

    @property
    def supports_route_capture(self) -> bool:
        """Whether generation can retain this model's selected expert IDs."""
        return isinstance(self.model, SnowballLMHeadModel)

    def _validate_generation_requests(self, requests: Sequence[Request], seen_ids: set[int]) -> None:
        ids = {request.request_id for request in requests}
        if len(ids) != len(requests) or not ids.isdisjoint(seen_ids):
            raise ValueError("Request IDs must be unique during continuous generation")
        for request in requests:
            if error := self.config.prompt_length_error(len(request.prompt_tokens)):
                raise ValueError(error)
            stops = request.decode_params.stop_tokens
            if stops is not None and (
                stops.axis_size("stop_seq") > self.config.max_stop_seqs
                or stops.axis_size("position") > self.config.max_stop_tokens
            ):
                raise ValueError("Requested stop-token configuration exceeds service capacity")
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

    def generate(
        self, requests: Sequence[Request], step_callback=None, *, capture_routes: bool = False
    ) -> GenerationResult:
        """Generate each request and return choices in input order."""
        results: dict[int, GenerationResult] = {}
        self.generate_continuously(
            requests,
            on_complete=results.__setitem__,
            step_callback=step_callback,
            capture_routes=capture_routes,
        )
        tokens = []
        logprobs = []
        finish_reasons: list[FinishReason] = []
        expert_routes = [] if capture_routes else None
        for request in requests:
            result = results[request.request_id]
            tokens.extend(result.tokens)
            assert result.logprobs is not None
            logprobs.extend(result.logprobs)
            finish_reasons.extend(result.finish_reasons)
            if expert_routes is not None:
                assert result.expert_routes is not None
                expert_routes.extend(result.expert_routes)
        return GenerationResult(tokens, logprobs, sum(map(len, tokens)), finish_reasons, expert_routes)

    def generate_continuously(
        self,
        requests: Sequence[Request],
        *,
        on_complete: Callable[[int, GenerationResult], None],
        poll_requests: Callable[[int], Sequence[Request]] | None = None,
        step_callback: Callable[[int], None] | None = None,
        should_abort: Callable[[int], bool] | None = None,
        capture_routes: bool = False,
    ) -> None:
        """Admit more requests between rounds and publish each response when it finishes.

        The nonblocking poll receives free sequence capacity. It returns requests
        with unique IDs and at most that many choices in total. When no work
        remains, the loop returns and the caller can wait for another request.
        At each scheduling boundary, should_abort can terminate one request
        and publish its partial choices while leaving peers in the decode queue.
        """
        if not requests:
            return
        if capture_routes and not self.supports_route_capture:
            raise ValueError("Expert route capture requires a Snowball model")

        seen_ids: set[int] = set()
        self._validate_generation_requests(requests, seen_ids)
        self.reset()
        route_chunks: dict[tuple[int, int], list[tuple[np.ndarray, np.ndarray]]] | None = (
            {} if capture_routes else None
        )
        page_requirements: dict[int, _KvPageReservation] = {}
        pending: list[Request] = []
        outstanding: dict[int, Request] = {}

        def admit(incoming: Sequence[Request]) -> None:
            for request in incoming:
                request_id = request.request_id
                reservation = self._kv_page_reservation(request)
                if reservation.total(request.n_generations) > self.gen_state.decode_state.page_table.num_pages:
                    raise ValueError("A request and its choices must fit within the KV page table")
                page_requirements[request_id] = reservation
                seen_ids.add(request_id)
                outstanding[request_id] = request
                pending.append(request)
                self.results[request_id] = {
                    choice: DecodeResult(id=request_id, choice=choice, token_list=[])
                    for choice in range(request.n_generations)
                }

        def publish_finished() -> None:
            finished = [
                request_id
                for request_id in outstanding
                if all(result.done for result in self.results[request_id].values())
            ]
            for request_id in finished:
                request = outstanding.pop(request_id)
                choices = self.results.pop(request_id)
                self.sequences.pop(request_id, None)
                del page_requirements[request_id]
                tokens = [choices[i].token_list for i in range(request.n_generations)]
                logprobs = [choices[i].logprobs or [] for i in range(request.n_generations)]
                routes = None
                if route_chunks is not None:
                    routes = [
                        self._assemble_routes(route_chunks, request, choice, len(choice_tokens))
                        for choice, choice_tokens in enumerate(tokens)
                    ]
                    for choice in range(request.n_generations):
                        route_chunks.pop((request_id, choice), None)
                finish_reasons = [choices[i].finish_reason for i in range(request.n_generations)]
                on_complete(
                    request_id, GenerationResult(tokens, logprobs, sum(map(len, tokens)), finish_reasons, routes)
                )

        def apply_cancellations() -> bool:
            if should_abort is None:
                return False
            cancelled = {request_id for request_id in outstanding if should_abort(request_id)}
            if not cancelled:
                return False

            pending[:] = [request for request in pending if request.request_id not in cancelled]
            self._abort_requests(cancelled)
            publish_finished()
            return True

        admit(requests)
        decode_iteration = 0
        while outstanding:
            if not pending and self.free_slots and poll_requests is not None:
                available = len(self.free_slots)
                incoming = poll_requests(available)
                if incoming:
                    self._validate_generation_requests(incoming, seen_ids)
                    if sum(request.n_generations for request in incoming) > available:
                        raise ValueError("The request poll returned more choices than available slots")
                    admit(incoming)
            apply_cancellations()
            if not outstanding:
                break
            prefill_outputs = None
            if pending and self.free_slots:
                prefill_outputs = self._prefill_batch(pending, page_requirements, capture_routes)
                if prefill_outputs is not None:
                    self._extract_outputs(prefill_outputs, route_chunks)
                    pending = [request for request in pending if request.request_id not in self.sequences]
                    publish_finished()
                    if poll_requests is None or not self.local_map:
                        continue

            if step_callback is not None:
                step_callback(decode_iteration)
            if (prefill_outputs is not None or step_callback is not None) and apply_cancellations():
                continue
            started = time.monotonic()
            self.gen_state, outputs = _run_generation_loop(
                self.gen_state,
                self.model,
                self.sampler,
                self.config.imputed_max_tokens_per_round,
                self.config.max_rounds,
                capture_routes,
            )
            generated = self._extract_outputs(outputs, route_chunks)
            publish_finished()
            logger.debug("Decode iteration generated %d tokens in %.3fs", generated, time.monotonic() - started)
            decode_iteration += 1
            if generated == 0 and outstanding:
                raise RuntimeError("Inference made no progress with unfinished requests")

    def _abort_requests(self, cancelled: set[int]) -> None:
        slots = [slot for slot, (request_id, _) in self.local_map.items() if request_id in cancelled]
        if slots:
            mask = np.zeros(self.gen_state.decode_state.max_seqs, dtype=bool)
            mask[slots] = True
            decode_state = _abort_slots(self.gen_state.decode_state, jnp.asarray(mask))
            self.gen_state = dataclasses.replace(self.gen_state, decode_state=decode_state)
            for slot in slots:
                del self.local_map[slot]
            self.free_slots.extend(slots)

        for request_id in cancelled:
            for choice in self.results[request_id].values():
                if not choice.done:
                    choice.finish_reason = FinishReason.ABORT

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
                    ignore_eos=jnp.zeros(max_slots, dtype=jnp.bool_),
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

    def _assemble_routes(
        self,
        chunks: dict[tuple[int, int], list[tuple[np.ndarray, np.ndarray]]],
        request: Request,
        choice: int,
        generated: int,
    ) -> GeneratedExpertRoutes:
        assert isinstance(self.model, SnowballLMHeadModel)
        config = self.model.config
        prompt_length = len(request.prompt_tokens)
        length = prompt_length + generated
        dtype = _route_dtype(self.model)
        experts = np.zeros((length, config.num_layers, config.num_experts_per_token), dtype=dtype)
        valid = np.zeros(length, dtype=bool)
        for positions, ids in chunks.get((request.request_id, 0), ()):
            prompt = positions < prompt_length
            experts[positions[prompt]] = ids[prompt]
            valid[positions[prompt]] = True
        for positions, ids in chunks.get((request.request_id, choice), ()):
            experts[positions] = ids
            valid[positions] = True
        return GeneratedExpertRoutes(experts.transpose(1, 0, 2), valid)

    def _extract_outputs(
        self,
        pending_outputs: _DecodeOutputs | None,
        route_chunks: dict[tuple[int, int], list[tuple[np.ndarray, np.ndarray]]] | None = None,
    ) -> int:
        """Append newly available tokens into outputs per (request_id, child_id).

        Returns number of new tokens appended.
        """
        if pending_outputs is None:
            return 0

        # Pull the entire buffer in one host op
        pending_outputs = jax.device_get(pending_outputs)
        if pending_outputs.routes is not None and route_chunks is not None:
            routes = pending_outputs.routes
            count = int(routes.count)
            slots = routes.slots.array[:count]
            for slot in np.unique(slots):
                request = self.local_map[int(slot)]
                take = slots == slot
                chunk = (routes.positions.array[:count][take], routes.experts.array[:count][take])
                route_chunks.setdefault(request, []).append(chunk)
        n = int(pending_outputs.num_tokens)
        reasons = pending_outputs.finish_reasons.array
        finished_slots = reasons != FinishReason.RUNNING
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
        for local_slot, is_done in enumerate(finished_slots):
            if not bool(is_done):
                continue
            info = self.local_map.get(local_slot)
            if info is None:
                continue
            rid, cid = info
            dr = self.results.setdefault(rid, {}).setdefault(cid, DecodeResult(id=rid, choice=cid, token_list=[]))
            dr.finish_reason = FinishReason(int(reasons[local_slot]))
            del self.local_map[local_slot]
            released_slots.append(local_slot)

            if self.tokenizer is not None and logger.isEnabledFor(logging.DEBUG):
                try:
                    full_text = self.tokenizer.decode(dr.token_list, skip_special_tokens=False)
                    logger.debug(f"[Request {rid}, Choice {cid}] FINAL ({dr.tokens_decoded} tokens): '{full_text}'")
                except Exception as e:
                    logger.error(
                        f"[Request {rid}, Choice {cid}] FINAL ({dr.tokens_decoded} tokens): <decode_error: {e}>"
                    )

        if released_slots:
            decode_state = _release_finished_slots(self.gen_state.decode_state, jnp.asarray(finished_slots))
            self.gen_state = dataclasses.replace(self.gen_state, decode_state=decode_state)
            self.free_slots.extend(released_slots)
        logger.debug(
            "extract: appended=%d (drained=%d) unmapped=%d finished=%d", appended, n, unmapped, len(released_slots)
        )

        return appended
