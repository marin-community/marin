# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

"""Array-first attention over Levanter's interleaved paged KV cache."""

from contextlib import nullcontext
from functools import partial
from types import MappingProxyType
from typing import Literal, NamedTuple

import jax
import jax.numpy as jnp
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P
from jax.sharding import reshard

from levanter.inference.page_table import PageBatchInfo
from levanter.kernels.pallas.autotune_utils import named_sharding_of
from levanter.kernels.pallas.paged_attention import tpu_paged_attention, tpu_paged_attention_available
from levanter.kernels.pallas.ragged_paged_attention_v3 import ragged_paged_attention as tpu_ragged_paged_attention_v3
from levanter.layers.kv_cache import append_kv_pages

PagedAttentionImplementation = Literal["reference", "tpu", "tpu_rpa_v3"]
_TPU_QUERIES_PER_BLOCK = 128
_TPU_KV_PAGES_PER_BLOCK = 8
_RPA_V3_VMEM_LIMIT_BYTES = MappingProxyType(
    {
        pltpu.ChipVersion.TPU_V5P: 50_000 * 1024,
        pltpu.ChipVersion.TPU_V6E: 98_304 * 1024,
    }
)
_RPA_V3_WIDE_DECODE_TILES = (4096, 2048)
_WIDE_DECODE_MAX_TOKENS = 32
_FUSED_KV_PREFILL_LIMITS = MappingProxyType(
    {
        pltpu.ChipVersion.TPU_V5P: 65_536,
        pltpu.ChipVersion.TPU_V6E: 8_192,
    }
)
_RPA_V3_ALIGNMENT = 128


def ragged_paged_attention_append(
    q: jax.Array,
    kv_pages: jax.Array,
    batch_info: PageBatchInfo,
    *,
    k: jax.Array | None = None,
    v: jax.Array | None = None,
    sm_scale: float | jax.Array,
    sliding_window: int | None = None,
    soft_cap: float | None = None,
    implementation: PagedAttentionImplementation | None = None,
    max_fused_append_tokens: int | None = 0,
) -> tuple[jax.Array, jax.Array]:
    """Write new KV entries and attend to the cached sequence, returning output and cache.

    Args:
        q: Grouped queries [tokens, kv_heads, query_heads_per_group, head_dim].
        kv_pages: Interleaved K/V cache [pages, slots, 2 * kv_heads, head_dim].
        batch_info: Page indices, lengths, query offsets, and write destinations.
        k: New keys [tokens, kv_heads, head_dim]. Omit both k and v for read-only attention.
        v: New values with the same shape as k.
        sm_scale: Query/key logit multiplier.
        sliding_window: Visible tokens per query, including the query itself.
        soft_cap: Optional tanh logit cap applied before masking.
        implementation: Reference, upstream TPU, or TPU RPA revision 3.
            The default uses RPA v3 on compatible BF16 layouts on TPU v5p and v6e,
            upstream TPU attention for FP32 on supported TPUs, and reference otherwise.
        max_fused_append_tokens: Query width limit for fused RPA v3 writes, capped
            by the device limit. Zero disables fusion. None uses the device limit.
            Enable fusion only if each sequence writes a contiguous suffix of its
            page table into private pages, matching its explicit write destinations.
            Prefix pages can be shared.

    Query positions start at the cached length minus the query count. Padding
    queries produce zero. Only the KV-head axis may be sharded.
    """
    if implementation not in (None, "tpu", "reference", "tpu_rpa_v3"):
        raise ValueError(f"Unknown paged attention implementation: {implementation}")
    if sliding_window is not None and sliding_window <= 0:
        raise ValueError("sliding_window must be positive")
    if soft_cap is not None and soft_cap <= 0:
        raise ValueError("soft_cap must be positive")
    if q.ndim != 4 or kv_pages.ndim != 4 or kv_pages.shape[2:] != (2 * q.shape[1], q.shape[3]):
        raise ValueError("Expected grouped queries and interleaved KV pages with matching heads and head_dim")
    if (k is None) != (v is None):
        raise ValueError("Supply both keys and values to append")
    if k is not None and v is not None:
        if k.shape != v.shape or k.shape != (q.shape[0], q.shape[1], q.shape[3]):
            raise ValueError("Expected keys and values with matching token, KV head, and head dimensions")

    metadata = (
        batch_info.seq_lens.array,
        batch_info.page_indices.array,
        batch_info.cu_q_lens.array,
        batch_info.num_seqs,
    )
    supports_v3_layout = (
        q.dtype == kv_pages.dtype == jnp.bfloat16
        and q.shape[-1] == kv_pages.shape[1] == _RPA_V3_ALIGNMENT
        and isinstance(sm_scale, (float, int))
    )
    wants_v3 = implementation == "tpu_rpa_v3" or (implementation is None and supports_v3_layout)
    use_v3 = wants_v3 and _tpu_v3_available()
    if implementation == "tpu_rpa_v3" and not use_v3:
        raise ValueError("tpu_rpa_v3 paged attention requires TPU v5p or v6e")

    backend = _reference_attention
    if use_v3:
        device_limit = _FUSED_KV_PREFILL_LIMITS[pltpu.get_tpu_info().chip_version]
        if (
            supports_v3_layout
            and k is not None
            and v is not None
            and batch_info.page_size == kv_pages.shape[1]
            and q.shape[0] <= device_limit
            and (max_fused_append_tokens is None or q.shape[0] <= max_fused_append_tokens)
        ):
            return _fused_append(
                q, k, v, kv_pages, *metadata, sm_scale=sm_scale, sliding_window=sliding_window, soft_cap=soft_cap
            )
        if supports_v3_layout:
            backend = _tpu_v3_attention
        else:
            backend = partial(_tpu_attention, compute_dtype=jnp.float32)
    elif implementation == "tpu" or (implementation is None and q.dtype == kv_pages.dtype == jnp.float32):
        if tpu_paged_attention_available():
            backend = _tpu_attention
        elif implementation == "tpu":
            raise ValueError("The upstream paged attention kernel requires a supported TPU")

    if k is not None and v is not None:
        kv_pages = append_kv_pages(kv_pages, batch_info, k, v)

    attend = partial(backend, sm_scale=sm_scale, sliding_window=sliding_window, soft_cap=soft_cap)
    attend, read_pages = _partition_heads(attend, q, kv_pages)
    return attend(q, read_pages, *metadata), kv_pages


def _tpu_v3_available() -> bool:
    return jax.default_backend() == "tpu" and pltpu.get_tpu_info().chip_version in _RPA_V3_VMEM_LIMIT_BYTES


def _attention_sharding(q: jax.Array) -> NamedSharding | None:
    q_sharding = named_sharding_of(q)
    if q_sharding is None or q_sharding.mesh.empty:
        return None
    q_spec = tuple(q_sharding.spec) + (None,) * (q.ndim - len(q_sharding.spec))
    if any(q_spec[axis] is not None for axis in (0, 2, 3)):
        raise ValueError("Paged attention supports sharding only the KV-head axis of q")
    return q_sharding


def _partition_heads(fn, q: jax.Array, kv_pages: jax.Array):
    q_sharding = _attention_sharding(q)
    if q_sharding is None:
        return fn, kv_pages
    heads = q_sharding.spec[1] if len(q_sharding.spec) > 1 else None
    # Cache updates can erase a size-one head-axis annotation.
    kv_spec = P(None, None, heads, None)
    kv_pages = reshard(kv_pages, NamedSharding(q_sharding.mesh, kv_spec))
    fn = jax.shard_map(
        fn,
        mesh=q_sharding.mesh,
        in_specs=(P(None, heads, None, None), kv_spec, P(), P(), P(), P()),
        out_specs=P(None, heads, None, None),
        check_vma=False,
    )
    return fn, kv_pages


def _tpu_v3_attention(q, kv_pages, kv_lens, page_indices, cu_q_lens, num_seqs, *, sm_scale, sliding_window, soft_cap):
    output, _ = _tpu_v3(
        q,
        kv_pages,
        kv_lens,
        page_indices,
        cu_q_lens,
        num_seqs,
        sm_scale=sm_scale,
        sliding_window=sliding_window,
        soft_cap=soft_cap,
    )
    return output


def _fused_append(
    q, k, v, kv_pages, kv_lens, page_indices, cu_q_lens, num_seqs, *, sm_scale, sliding_window, soft_cap
):
    def attend(q, k, v, pages, lengths, indices, offsets, num_seqs):
        return _tpu_v3(
            q,
            pages,
            lengths,
            indices,
            offsets,
            num_seqs,
            k=k,
            v=v,
            sm_scale=sm_scale,
            sliding_window=sliding_window,
            soft_cap=soft_cap,
        )

    sharding = _attention_sharding(q)
    if sharding is not None:
        heads = sharding.spec[1] if len(sharding.spec) > 1 else None
        q_spec, update_spec, page_spec = P(None, heads, None, None), P(None, heads, None), P(None, None, heads, None)
        kv_pages = reshard(kv_pages, NamedSharding(sharding.mesh, page_spec))
        attend = jax.shard_map(
            attend,
            mesh=sharding.mesh,
            in_specs=(q_spec, update_spec, update_spec, page_spec, P(), P(), P(), P()),
            out_specs=(q_spec, page_spec),
            check_vma=False,
        )
    return attend(q, k.astype(q.dtype), v.astype(q.dtype), kv_pages, kv_lens, page_indices, cu_q_lens, num_seqs)


def _tpu_v3(
    q, kv_pages, kv_lens, page_indices, cu_q_lens, num_seqs, *, sm_scale, sliding_window, soft_cap, k=None, v=None
):
    append = k is not None
    dummy_kv = jnp.zeros((q.shape[0], q.shape[1], q.shape[-1]), dtype=q.dtype)
    active = jnp.arange(kv_lens.shape[0]) < num_seqs
    decode = jnp.where(jnp.all((jnp.diff(cu_q_lens) == 1) | ~active), num_seqs, 0)
    pages = jnp.where((page_indices >= 0) & (page_indices < kv_pages.shape[0]), page_indices, 0)
    chip = pltpu.get_tpu_info().chip_version
    decode_block = 1024 if append else 2048
    if sliding_window is not None and (append or q.shape[0] <= _TPU_QUERIES_PER_BLOCK):
        decode_block = 512
    decode_compute_block = 512
    decode_cores = 1
    if append and sliding_window is None and q.shape[0] <= _WIDE_DECODE_MAX_TOKENS and q.shape[2] == 4:
        if chip == pltpu.ChipVersion.TPU_V6E and q.shape[1] == 1:
            decode_block, decode_compute_block = _RPA_V3_WIDE_DECODE_TILES
        elif chip == pltpu.ChipVersion.TPU_V5P and q.shape[1] == 2:
            decode_cores = 2
            decode_block, decode_compute_block = _RPA_V3_WIDE_DECODE_TILES
    output, updated = tpu_ragged_paged_attention_v3(
        q.reshape(q.shape[0], -1, q.shape[-1]),
        dummy_kv if k is None else k,
        dummy_kv if v is None else v,
        kv_pages.reshape(*kv_pages.shape[:2], q.shape[1], 2, q.shape[-1]),
        jnp.maximum(kv_lens, 0),
        pages.reshape(-1),
        cu_q_lens,
        jnp.stack((decode, decode, num_seqs)),
        update_kv_cache=append,
        sm_scale=sm_scale,
        soft_cap=soft_cap,
        sliding_window=sliding_window,
        out_dtype=jnp.float32,
        decode_cores=decode_cores,
        d_block_sizes=(1, decode_block, 1, decode_compute_block),
        m_block_sizes=(min(q.shape[0], 128), 1024, min(q.shape[0], 64), 512),
        vmem_limit_bytes=_RPA_V3_VMEM_LIMIT_BYTES[chip],
    )
    valid = jnp.arange(q.shape[0]) < cu_q_lens[num_seqs]
    return jnp.where(valid[:, None, None, None], output.reshape(q.shape), 0), updated.reshape(kv_pages.shape)


class _QueryMetadata(NamedTuple):
    sequence: jax.Array
    position: jax.Array
    valid: jax.Array


def _query_metadata(q, kv_lens, cu_q_lens, num_seqs) -> _QueryMetadata:
    token = jnp.arange(q.shape[0])
    active = jnp.arange(kv_lens.shape[0]) < num_seqs.reshape(())
    belongs = active[:, None] & (token >= cu_q_lens[:-1, None]) & (token < cu_q_lens[1:, None])
    seq = jnp.argmax(belongs, axis=0)
    valid = jnp.any(belongs, axis=0)
    position = kv_lens[seq] - (cu_q_lens[seq + 1] - cu_q_lens[seq]) + token - cu_q_lens[seq]
    return _QueryMetadata(seq, position, valid)


class _ReferenceState(NamedTuple):
    output: jax.Array
    denominator: jax.Array
    maximum: jax.Array


def _reference_attention(
    q, kv_pages, kv_lens, page_indices, cu_q_lens, num_seqs, *, sm_scale, sliding_window, soft_cap
):
    # Stream pages so decode memory does not scale as tokens * maximum context * head_dim.
    metadata = _query_metadata(q, kv_lens, cu_q_lens, num_seqs)
    seq, position, valid = metadata.sequence, metadata.position, metadata.valid
    page_size = kv_pages.shape[1]
    initial = _ReferenceState(
        jnp.zeros(q.shape, jnp.float32),
        jnp.zeros(q.shape[:-1], jnp.float32),
        jnp.full(q.shape[:-1], -jnp.inf, jnp.float32),
    )

    def attend_page(page, state):
        output, denominator, maximum = state
        physical = page_indices[seq, page]
        cached = kv_pages[jnp.maximum(physical, 0)].astype(jnp.float32)
        k, v = cached[:, :, 0::2], cached[:, :, 1::2]
        key_position = page * page_size + jnp.arange(page_size)
        allowed = valid[:, None] & (physical[:, None] >= 0) & (key_position <= position[:, None])
        allowed &= key_position < kv_lens[seq, None]
        if sliding_window is not None:
            allowed &= key_position > position[:, None] - sliding_window
        scores = jnp.einsum("thgd,tshd->thgs", q.astype(jnp.float32), k, precision=jax.lax.Precision.HIGHEST)
        scores = scores * sm_scale
        if soft_cap is not None:
            scores = soft_cap * jax.lax.tanh(scores / soft_cap, accuracy=jax.lax.AccuracyMode.HIGHEST)
        scores = jnp.where(allowed[:, None, None, :], scores, -jnp.inf)
        next_maximum = jnp.maximum(maximum, jnp.max(scores, axis=-1))
        safe_maximum = jnp.where(jnp.isfinite(next_maximum), next_maximum, 0)
        correction = jax.lax.exp(maximum - safe_maximum, accuracy=jax.lax.AccuracyMode.HIGHEST)
        weights = jax.lax.exp(scores - safe_maximum[..., None], accuracy=jax.lax.AccuracyMode.HIGHEST)
        # Unallocated slots can contain NaNs; masked values must not leak through 0 * NaN.
        v = jnp.where(allowed[:, :, None, None], v, 0)
        output = output * correction[..., None] + jnp.einsum(
            "thgs,tshd->thgd", weights, v, precision=jax.lax.Precision.HIGHEST
        )
        denominator = denominator * correction + jnp.sum(weights, axis=-1)
        return _ReferenceState(output, denominator, next_maximum)

    output, denominator, _ = jax.lax.fori_loop(0, page_indices.shape[1], attend_page, initial)
    return (output / jnp.where(denominator > 0, denominator, 1)[..., None]).astype(q.dtype)


def _tpu_attention(
    q, kv_pages, kv_lens, page_indices, cu_q_lens, num_seqs, *, sm_scale, sliding_window, soft_cap, compute_dtype=None
):
    kernel_uses_fp32 = (compute_dtype if compute_dtype is not None else kv_pages.dtype) == jnp.float32
    kv_pages_per_block = min(_TPU_KV_PAGES_PER_BLOCK, page_indices.shape[1]) if kernel_uses_fp32 else None
    if sliding_window is not None and kv_pages_per_block is not None:
        # Drop whole tiles only so the surviving softmax accumulation order stays fixed.
        page_size = kv_pages.shape[1]
        block_tokens = page_size * kv_pages_per_block
        window_pages = (sliding_window + q.shape[0] + block_tokens + page_size - 3) // page_size
        if window_pages < page_indices.shape[1] and window_pages * kv_lens.shape[0] < kv_pages.shape[0]:
            query_lengths = jnp.maximum(jnp.diff(cu_q_lens), 0)
            first_keys = jnp.maximum(kv_lens - query_lengths - sliding_window + 1, 0)
            first_pages = first_keys // block_tokens * kv_pages_per_block
            page_offsets = first_pages[:, None] + jnp.arange(window_pages)
            physical_pages = jnp.take_along_axis(page_indices, page_offsets, axis=1, mode="clip")
            kv_pages = kv_pages[jnp.maximum(physical_pages, 0).reshape(-1)]
            page_indices = jnp.arange(physical_pages.size, dtype=jnp.int32).reshape(physical_pages.shape)
            kv_lens = kv_lens - first_pages * page_size

    kernel_q = q
    if compute_dtype is not None:
        kernel_q = q.astype(compute_dtype)
        kv_pages = kv_pages.astype(compute_dtype)
    # Bound FP32 VMEM use and leave the upstream BF16 dot precision in place.
    precision = jax.default_matmul_precision("highest") if kernel_uses_fp32 else nullcontext()
    with precision:
        output = tpu_paged_attention(
            kernel_q,
            kv_pages,
            kv_lens,
            page_indices,
            cu_q_lens,
            num_seqs,
            sm_scale=sm_scale,
            sliding_window=sliding_window,
            soft_cap=soft_cap,
            num_queries_per_block=min(_TPU_QUERIES_PER_BLOCK, q.shape[0]) if kernel_uses_fp32 else None,
            num_kv_pages_per_block=kv_pages_per_block,
        )
    valid = _query_metadata(q, kv_lens, cu_q_lens, num_seqs).valid
    return jnp.where(valid[:, None, None, None], output.astype(q.dtype), 0)
