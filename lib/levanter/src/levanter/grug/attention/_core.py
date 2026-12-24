# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0
import functools
import math
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Literal

import equinox as eqx
import jax
from jax import numpy as jnp
from jax import shard_map
from jax.experimental.pallas.ops.tpu.splash_attention import splash_attention_kernel
from jax.sharding import NamedSharding, PartitionSpec, auto_axes, get_abstract_mesh, reshard
from jaxtyping import Array, Bool, Float, Int

from levanter.grug.sharding import _current_mesh
from levanter.kernels.pallas.autotune_utils import named_sharding_of
from levanter.kernels.pallas.splash_attention import (
    DEFAULT_SPLASH_BLOCK_SIZE,
    SplashAttentionMaskSpec,
    lower_splash_attention_mask,
    lower_splash_segment_ids,
    splash_attention_block_sizes,
    splash_partition_spec_shard_factor,
)
from levanter.sharding import partition_spec_of
from levanter.utils.profiling import named_call

GrugAttentionImplementation = Literal[
    "reference",
    "xla_flash",  # Levanter's pure-JAX flash attention; runs on any backend.
    "tpu_splash",
    "gpu_fa4_cute",
    "gpu_fa4_cute_sm100",  # Native forward, one-block backward; opt-in SM100 D128 GQA.
    "gpu_fa4_cute_sm100_deterministic",  # Order the SM100 backward accumulations.
    "torch_order",  # Torch eager's order: FP32 scores and softmax, normalized weights cast to BF16; materializes S x S.
    "gpu_pallas_triton_flash",  # Pallas-Triton flash kernel with block skipping; for AMD (ROCm) GPUs.
    "gpu_aiter_flash",  # AMD AITER flash attention via the optional jax_aiter package; gfx950 only.
    "gpu_triton_flash",  # Triton flash kernel with block skipping, through jax_triton; for AMD (ROCm) GPUs.
]

ContextAttentionLayout = Literal["zigzag", "contiguous"]
"""How the FA4 backends assign query rows to context shards.

"zigzag" swaps the late half of each shard's queries with its mirror shard so every shard does equal
causal work; "contiguous" runs each shard's own rows. Other implementations ignore it.
"""
DEFAULT_CONTEXT_ATTENTION_LAYOUT: ContextAttentionLayout = "zigzag"


@dataclass(frozen=True)
class RotaryConfig:
    """Lightweight rotary embedding configuration."""

    theta: float = 10000.0
    scaling_factor: float | None = None


def _replicate_metadata(x: jax.Array) -> jax.Array:
    mesh = get_abstract_mesh()
    if mesh is None or mesh.empty:
        return x
    return reshard(x, PartitionSpec(None, None))


def reshard_sequence_axis(x: Float[Array, "B S ..."], axis: str | None) -> jax.Array:
    """Move ``x``'s sequence axis onto ``axis`` (None replicates it), keeping its other axes."""
    spec = partition_spec_of(x)
    if spec is None:
        return x
    return reshard(x, PartitionSpec(spec[0] if spec else None, axis, *spec[2:]))


def _replicate_sequence_axis(x: jax.Array) -> jax.Array:
    """Replicate a ``[B, S]`` metadata array over sequence, preserving batch sharding."""
    if x.ndim != 2:
        raise ValueError(f"Expected [batch, sequence] metadata, got {x.shape}")
    # A singleton batch cannot be physically partitioned. Remove its unit-mesh
    # labels before slicing: JAX drops them on [1, 1] slices but retains them on
    # [1, S] slices, otherwise making adjacent-position concatenation ill-typed.
    if x.shape[0] == 1:
        return _replicate_metadata(x)
    spec = partition_spec_of(x)
    if spec is None or len(spec) < 2 or spec[1] is None:
        return x
    return reshard(x, PartitionSpec(spec[0], None))


def _prepend_kv_halo(x: jax.Array, axis: str, *, shards: int, length: int) -> jax.Array:
    """Prepend preceding shards' suffixes. The transpose returns each suffix's gradient to its owner."""
    local_len = x.shape[1]
    pieces = []
    for distance in range(math.ceil(length / local_len), 0, -1):
        width = min(local_len, length - (distance - 1) * local_len)
        # As in short_conv, no wraparound. The first ranks receive zeros
        # before the beginning of the sequence, excluded by the lower bounds.
        shift = [(src, src + distance) for src in range(shards - distance)]
        pieces.append(jax.lax.ppermute(x[:, -width:], axis, shift))
    return jnp.concatenate([*pieces, x], axis=1)


class ContextHalo(eqx.Module):
    """Limit how much K/V history context shards exchange for packed causal attention.

    A shard already owns its local keys and values. It only needs earlier rows
    from other shards back to the start of a document or the sliding window.
    All ranks must choose the same collective, so check the entire batch once
    before the layer scan. Global layers can use ``length`` when every document
    fits. Sliding layers can use their window even for longer documents.
    If the batch is unordered or a halo would cost as much as gathering all
    remote K/V rows, use the full sequence.
    """

    length: int = eqx.field(static=True)
    # True when the batch is ordered and every document has at most length
    # tokens, so global attention can safely use the configured history.
    fits: jax.Array
    # True when each row has at most one contiguous span of valid tokens and
    # IDs never decrease within it. This allows padding on either end and
    # ensures a document cannot reappear after a gap or another document.
    ordered: jax.Array
    window: int | None = eqx.field(default=None, static=True)
    use_window: jax.Array | None = None

    @classmethod
    def from_segments(cls, ids: jax.Array, *, length: int) -> "ContextHalo":
        if length <= 0:
            raise ValueError("A packed document length must be positive")
        ids = _replicate_sequence_axis(jnp.atleast_2d(ids))
        valid = ids >= 0
        runs = valid[:, 0].astype(jnp.int32) + jnp.sum(valid[:, 1:] & ~valid[:, :-1], axis=1)
        monotone = ~valid[:, 1:] | ~valid[:, :-1] | (ids[:, 1:] >= ids[:, :-1])
        ordered = jnp.all(runs <= 1) & jnp.all(monotone)
        # In an ordered row a document exceeds the bound exactly when two
        # valid positions ``length`` apart still share the same segment ID.
        too_long = valid[:, length:] & (ids[:, length:] == ids[:, :-length])
        return cls(length, ordered & ~jnp.any(too_long), ordered)

    def with_window(self, window: int | None, *, use_global: jax.Array | None = None) -> "ContextHalo":
        """Match the exchange to a static window or a scanned layer's window choice."""
        if window is None:
            return replace(self, window=None, use_window=None)
        use_window = self.ordered if use_global is None else self.ordered & jnp.logical_not(use_global)
        return replace(self, window=window, use_window=use_window)

    def attend(
        self,
        k: jax.Array,
        v: jax.Array,
        *,
        axis: str,
        shards: int,
        full: Callable[[jax.Array, jax.Array], jax.Array],
        bounded: Callable[[jax.Array, jax.Array, int], jax.Array],
    ) -> jax.Array:
        """Run attention with full K/V or a bounded history inside shard_map.

        The bounded callback receives the number of positions prepended to
        local K/V. Both callbacks must return the same output shape and dtype.
        """

        def gather():
            keys = jax.lax.all_gather(k, axis, axis=1, tiled=True)
            values = jax.lax.all_gather(v, axis, axis=1, tiled=True)
            return full(keys, values)

        def exchange(history: int):
            keys = _prepend_kv_halo(k, axis, shards=shards, length=history)
            values = _prepend_kv_halo(v, axis, shards=shards, length=history)
            return bounded(keys, values, history)

        remote = (shards - 1) * k.shape[1]

        def packed_or_full():
            if self.length >= remote:
                return gather()
            return jax.lax.cond(self.fits, lambda: exchange(self.length), gather)

        window = self.window
        if window is not None and window < remote:
            assert self.use_window is not None
            return jax.lax.cond(self.use_window, lambda: exchange(window), packed_or_full)
        return packed_or_full()


class AttentionMask(eqx.Module):
    """Grug attention mask spec.

    This is deliberately simpler than `levanter.layers.attention.AttentionMask`:
    - Stores raw JAX arrays (no NamedArray fields).
    - Supports causal masking, sliding windows, and segment IDs.
    """

    is_causal: bool = eqx.field(default=False, static=True)
    segment_ids: tuple[jax.Array, jax.Array] | None = None
    sliding_window: int | None = eqx.field(default=None, static=True)
    # Optional precomputed FA4/CuTe per-token metadata (lower_bounds, valid), both [B, S] int32/bool.
    # When set, ``gpu_fa4_cute_attention`` and the AMD Triton flash kernels use these directly instead of
    # rebuilding from ``segment_ids``/``sliding_window``, and ``materialize_mask`` (reference attention) also keeps
    # only keys at or after each query's lower bound. This lets a caller compute the metadata once outside a
    # ``lax.scan`` and select a per-layer sliding window (a static field the scan body cannot vary).
    # Build them with ``fa4_cute_segment_bounds`` from segment IDs that each form one contiguous run: the AMD
    # kernels need nondecreasing bounds at most each token's position (invalid tokens counting as their own
    # position) and do not check it.
    fa4_bounds: tuple[jax.Array, jax.Array] | None = None
    context_halo: ContextHalo | None = None

    @classmethod
    def causal(
        cls,
        *,
        sliding_window: int | None = None,
    ) -> "AttentionMask":
        return cls(
            is_causal=True,
            sliding_window=sliding_window,
        )

    def with_segment_ids(
        self,
        q_segment_ids: Int[Array, "..."],
        kv_segment_ids: Int[Array, "..."] | None = None,
    ) -> "AttentionMask":
        kv_ids = q_segment_ids if kv_segment_ids is None else kv_segment_ids
        mask = AttentionMask(
            is_causal=self.is_causal,
            segment_ids=(q_segment_ids, kv_ids),
            sliding_window=self.sliding_window,
        )
        if self.context_halo is None:
            return mask
        return mask.with_context_halo(self.context_halo.length)

    def with_context_halo(self, length: int) -> "AttentionMask":
        """Opt into bounded K/V exchange for packed causal self-attention."""
        if not self.is_causal or self.segment_ids is None:
            raise ValueError("A context halo needs a causal mask with segment IDs")
        halo = ContextHalo.from_segments(self.segment_ids[0], length=length)
        if self.fa4_bounds is None:
            halo = halo.with_window(self.sliding_window)
        return replace(self, context_halo=halo)

    def with_sliding_window(self, sliding_window: int | None) -> "AttentionMask":
        halo = self.context_halo.with_window(sliding_window) if self.context_halo is not None else None
        return replace(self, sliding_window=sliding_window, fa4_bounds=None, context_halo=halo)

    def with_fa4_bounds(self, lower_bounds: jax.Array, valid: jax.Array) -> "AttentionMask":
        """Attach precomputed FA4/CuTe per-token metadata (see ``fa4_bounds``)."""
        # Arbitrary replacement bounds may reach farther back than the previous window.
        halo = self.context_halo.with_window(None) if self.context_halo is not None else None
        return replace(self, fa4_bounds=(lower_bounds, valid), context_halo=halo)

    def for_layer(
        self,
        global_bounds: jax.Array,
        window_bounds: jax.Array,
        valid: jax.Array,
        *,
        window: int | None,
        use_global: jax.Array,
    ) -> "AttentionMask":
        """Select matching visibility and K/V history for one step of a layer scan."""
        lower = jnp.where(use_global, global_bounds, window_bounds)
        halo = self.context_halo
        if halo is not None:
            halo = halo.with_window(window, use_global=use_global)
        return replace(self, sliding_window=None, fa4_bounds=(lower, valid), context_halo=halo)

    def materialize_mask(self, q_len: int, k_len: int) -> Bool[Array, "..."] | None:
        """Return a boolean mask (True = allowed) or None.

        Shapes:
          - If `segment_ids` is unset, returns `(q_len, k_len)` (broadcastable across batch).
          - If `segment_ids` is set with per-batch IDs, or `fa4_bounds` is set, returns `(batch, q_len, k_len)`.
        """
        mask = None

        if self.is_causal:
            q_idx = jnp.arange(q_len)[:, None]
            k_idx = jnp.arange(k_len)[None, :]
            allowed = k_idx <= q_idx
            mask = allowed

        if self.sliding_window is not None:
            if self.sliding_window <= 0:
                raise ValueError(f"sliding_window must be positive, got {self.sliding_window}")
            q_idx = jnp.arange(q_len)[:, None]
            k_idx = jnp.arange(k_len)[None, :]
            # Standard sliding-window semantics: `sliding_window=W` means "keep the last W tokens,
            # including self". Without causality, this is "don't look too far back":
            #   k >= q - (W - 1)
            allowed = k_idx >= q_idx - (self.sliding_window - 1)
            mask = allowed if mask is None else jnp.logical_and(mask, allowed)

        if self.segment_ids is not None:
            q_seg, k_seg = self.segment_ids
            if q_seg.ndim != k_seg.ndim:
                raise ValueError(f"segment_ids ndim mismatch: q={q_seg.ndim}, k={k_seg.ndim}")
            if q_seg.ndim == 1:
                allowed = q_seg[:, None] == k_seg[None, :]
            elif q_seg.ndim == 2:
                if q_seg.shape[0] != k_seg.shape[0]:
                    raise ValueError(f"segment_ids batch mismatch: q={q_seg.shape[0]}, k={k_seg.shape[0]}")
                allowed = q_seg[:, :, None] == k_seg[:, None, :]
            else:
                raise ValueError(f"segment_ids must be 1D or 2D, got ndim={q_seg.ndim}")
            mask = allowed if mask is None else jnp.logical_and(mask, allowed)

        if self.fa4_bounds is not None:
            # Inclusive per-query key lower bounds; they carry a per-layer window and document starts.
            # Padding queries hold a kernel tile-skip hint (up to a ``seq_len`` sentinel) rather than a
            # bound, which would mask the whole row, so they keep only the other mask terms.
            lower_bounds, valid = self.fa4_bounds
            lower_bounds = jnp.where(valid, lower_bounds, 0)
            allowed = jnp.arange(k_len)[None, None, :] >= lower_bounds[:, :, None]
            mask = allowed if mask is None else jnp.logical_and(mask, allowed)

        return mask


def token_validity_from_attention_mask(
    mask: AttentionMask | jax.Array | None,
    *,
    batch_size: int,
    sequence_length: int,
) -> Bool[Array, "B S"]:
    """Return positions that represent tokens rather than sequence padding.

    Negative query segment IDs encode padding for structured masks. Boolean
    dense masks treat a query row with no allowed keys as padding. Additive
    masks do not encode query validity unambiguously and therefore remain
    all-valid.
    """
    if isinstance(mask, AttentionMask):
        if mask.fa4_bounds is not None:
            valid = mask.fa4_bounds[1]
        elif mask.segment_ids is not None:
            valid = mask.segment_ids[0] >= 0
        else:
            return jnp.ones((batch_size, sequence_length), dtype=jnp.bool_)
    elif mask is not None and mask.dtype == jnp.bool_:
        valid = jnp.any(mask, axis=-1)
    else:
        return jnp.ones((batch_size, sequence_length), dtype=jnp.bool_)

    if valid.ndim == 1:
        if valid.shape[0] != sequence_length:
            raise ValueError(f"token-validity sequence dimension must be {sequence_length}, got shape={valid.shape}")
        return jnp.broadcast_to(valid[None, :], (batch_size, sequence_length))
    if valid.ndim != 2 or valid.shape[0] not in (1, batch_size) or valid.shape[1] != sequence_length:
        raise ValueError(
            f"token validity must have shape [1|{batch_size}, {sequence_length}], got shape={valid.shape}"
        )
    return jnp.broadcast_to(valid, (batch_size, sequence_length))


def _rotary_cache(
    seq_len: int, head_dim: int, rope: RotaryConfig, position_ids: jax.Array | None = None
) -> tuple[jax.Array, jax.Array]:
    half_dim = head_dim // 2
    inv_freq = 1.0 / (rope.theta ** (jnp.arange(0, half_dim, dtype=jnp.float32) / half_dim))
    positions = jnp.arange(seq_len, dtype=jnp.float32) if position_ids is None else position_ids.astype(jnp.float32)
    angles = positions[..., None] * inv_freq
    cos = jnp.cos(angles)
    sin = jnp.sin(angles)
    return cos, sin


@named_call
def apply_rotary_embedding(
    q: Float[Array, "B S H D"],
    k: Float[Array, "B S H D"],
    *,
    seq_len: int,
    head_dim: int,
    rope: RotaryConfig,
    position_ids: jax.Array | None = None,
) -> tuple[Float[Array, "B S H D"], Float[Array, "B S H D"]]:
    """Apply RoPE at consecutive or explicit absolute positions [S] / [B, S]."""
    cos, sin = _rotary_cache(seq_len, head_dim, rope, position_ids)
    if cos.ndim == 2:
        cos, sin = cos[None, ...], sin[None, ...]
    cos = cos[:, :, None, :]
    sin = sin[:, :, None, :]

    def _apply(x: Float[Array, "B S H D"]) -> Float[Array, "B S H D"]:
        dtype = x.dtype
        x1, x2 = jnp.split(x, 2, axis=-1)
        return jnp.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1).astype(dtype)

    return _apply(q), _apply(k)


def align_kv_heads(x: Float[Array, "B K Hkv D"], *, num_q_heads: int) -> Float[Array, "B K Hq D"]:
    """Expand grouped-query KV heads to match query-head layout."""
    num_kv_heads = x.shape[2]
    if num_q_heads == num_kv_heads:
        return x
    if num_q_heads % num_kv_heads != 0:
        raise ValueError(f"num_heads ({num_q_heads}) must be divisible by num_kv_heads ({num_kv_heads})")
    repeat = num_q_heads // num_kv_heads
    # Use reshape + broadcast instead of jnp.repeat to avoid sharding issues.
    expanded = jnp.expand_dims(x, axis=3)
    tiled = jnp.broadcast_to(expanded, (*x.shape[:3], repeat, x.shape[3]))
    return tiled.reshape(*x.shape[:2], num_q_heads, x.shape[3])


def _explicit_mask(
    mask: AttentionMask | Bool[Array, "B Q K"] | Float[Array, "B Q K"] | None,
    scores: Float[Array, "B ... Q K"],
    batch: int,
) -> Bool[Array, "B 1 Q K"] | Float[Array, "B 1 Q K"] | None:
    """The mask as a dense [B or 1, 1, Q, K] array broadcast across heads (bool = allowed, float = additive bias)."""
    if mask is None:
        return None
    if isinstance(mask, AttentionMask):
        explicit = mask.materialize_mask(scores.shape[-2], scores.shape[-1])
    else:
        explicit = mask
    if explicit is None:
        return None
    # Standardize dense masks to [B, Q, K] (bool = allowed, float = additive bias).
    if explicit.ndim == 2:
        explicit = explicit[None, :, :]
    if explicit.ndim != 3:
        raise ValueError(f"explicit mask must have shape [batch, q, k], got shape={explicit.shape}")
    if explicit.shape[0] not in (1, batch):
        raise ValueError(f"explicit mask batch dim must be 1 or {batch}, got {explicit.shape[0]}")
    if explicit.shape[1] != scores.shape[-2] or explicit.shape[2] != scores.shape[-1]:
        raise ValueError(
            "explicit mask must match attention shapes: "
            f"got mask={explicit.shape}, expected [batch,{scores.shape[-2]},{scores.shape[-1]}]"
        )
    return explicit[:, None, :, :]  # -> [B, 1, Q, K], broadcast across heads.


def _apply_mask(scores: jax.Array, explicit: jax.Array | None) -> jax.Array:
    if explicit is None:
        return scores
    if explicit.dtype == jnp.bool_:
        return jnp.where(explicit, scores, jnp.array(-1e9, dtype=scores.dtype))
    return scores + explicit


def _reference_attention_math(
    q: Float[Array, "B Q Hq D"],
    k: Float[Array, "B K Hkv D"],
    v: Float[Array, "B K Hkv D"],
    mask: AttentionMask | Bool[Array, "B Q K"] | Float[Array, "B Q K"] | None,
    *,
    logits_dtype: jnp.dtype | None,
) -> Float[Array, "B Q Hq D"]:
    head_dim = q.shape[-1]
    num_q_heads = q.shape[2]
    num_kv_heads = k.shape[2]
    if num_q_heads % num_kv_heads != 0 or v.shape[2] != num_kv_heads:
        raise ValueError("Query heads must form complete groups over matching key/value heads")
    groups = num_q_heads // num_kv_heads
    # Keep query groups in the contraction so KV gradients sum before BF16 rounding.
    q = q.reshape(*q.shape[:2], num_kv_heads, groups, head_dim)
    scaled_q = q * (1.0 / math.sqrt(head_dim))
    scores = jnp.einsum("bqhgd,bkhd->bhgqk", scaled_q, k)

    explicit = _explicit_mask(mask, scores, q.shape[0])
    if explicit is not None:
        explicit = explicit[:, :, None, :, :]  # Broadcast across KV heads and query groups.
    scores = _apply_mask(scores, explicit)
    if logits_dtype is not None:
        scores = scores.astype(logits_dtype)
    weights = jax.nn.softmax(scores, axis=-1).astype(v.dtype)
    ctx = jnp.einsum("bhgqk,bkhd->bqhgd", weights, v)
    return ctx.reshape(*q.shape[:2], num_q_heads, v.shape[-1]).astype(v.dtype)


def reference_attention(
    q: Float[Array, "B Q Hq D"],
    k: Float[Array, "B K Hkv D"],
    v: Float[Array, "B K Hkv D"],
    mask: AttentionMask | Bool[Array, "B Q K"] | Float[Array, "B Q K"] | None,
    *,
    logits_dtype: jnp.dtype | None,
) -> Float[Array, "B Q Hq D"]:
    """Scale Q in its dtype, optionally cast scores before softmax, and preserve Q sharding."""
    out_sharding = named_sharding_of(q)
    if out_sharding is None:
        return _reference_attention_math(q, k, v, mask, logits_dtype=logits_dtype)
    # Explicit axes cannot infer every score contraction layout when heads or
    # head dimensions are sharded. Run under Auto axes and pin the output layout.
    # pyrefly: ignore[bad-assignment]  # auto_axes's decorator overload erases the wrapped signature
    wrapped: Callable[..., Float[Array, "B Q Hq D"]] = auto_axes(_reference_attention_math, out_sharding=out_sharding)
    return wrapped(q, k, v, mask, logits_dtype=logits_dtype)


def _torch_order_attention_math(
    q: Float[Array, "B Q Hq D"],
    k: Float[Array, "B K Hkv D"],
    v: Float[Array, "B K Hkv D"],
    mask: AttentionMask | Bool[Array, "B Q K"] | Float[Array, "B Q K"] | None,
) -> Float[Array, "B Q Hq D"]:
    """Torch eager's order (GrugMoE ``_eager_attention``): FP32 scores from the upcast q and k with 1/sqrt(d) applied to
    q in FP32, a -1e9 fill at masked positions, FP32 softmax, the normalized weights cast to v's dtype, then the PV
    einsum in that dtype. The FP32 score matmul runs at full FP32 precision (no TF32)."""
    num_q_heads = q.shape[2]
    k = align_kv_heads(k, num_q_heads=num_q_heads)
    v = align_kv_heads(v, num_q_heads=num_q_heads)
    scores = jnp.einsum(
        "bqhd,bkhd->bhqk",
        q.astype(jnp.float32) / math.sqrt(q.shape[-1]),
        k.astype(jnp.float32),
        precision=jax.lax.Precision.HIGHEST,
    )
    scores = _apply_mask(scores, _explicit_mask(mask, scores, q.shape[0]))
    weights = jax.nn.softmax(scores, axis=-1).astype(v.dtype)
    return jnp.einsum("bhqk,bkhd->bqhd", weights, v)


def torch_order_attention(
    q: Float[Array, "B Q Hq D"],
    k: Float[Array, "B K Hkv D"],
    v: Float[Array, "B K Hkv D"],
    mask: AttentionMask | Bool[Array, "B Q K"] | Float[Array, "B Q K"] | None,
) -> Float[Array, "B Q Hq D"]:
    """Torch-order attention whose output sharding follows ``q`` (see ``reference_attention``)."""
    out_sharding = named_sharding_of(q)
    if out_sharding is None:
        return _torch_order_attention_math(q, k, v, mask)
    # pyrefly: ignore[bad-assignment]  # auto_axes's decorator overload erases the wrapped signature
    wrapped: Callable[..., Float[Array, "B Q Hq D"]] = auto_axes(
        _torch_order_attention_math, out_sharding=out_sharding
    )
    return wrapped(q, k, v, mask)


def _tpu_splash_attention(
    q: Float[Array, "B Q Hq D"],
    k: Float[Array, "B K Hkv D"],
    v: Float[Array, "B K Hkv D"],
    mask: AttentionMask | jax.Array | None,
) -> Float[Array, "B Q Hq D"]:
    if isinstance(mask, AttentionMask) and mask.fa4_bounds is not None:
        raise NotImplementedError(
            "TPU Splash attention does not support fa4_bounds; select a static sliding_window mask."
        )

    # On TPU, keep Splash's backward query scale from folding into the BF16 RoPE multiply.
    # Changing the rounding order gave ~0.34% relative L2 query gradient error on v4-16.
    # See https://github.com/dlwh/marin/pull/67 for the paired comparison.
    q = jax.lax.optimization_barrier(q)
    # Splash attention expects BHSD.
    q_ = jnp.transpose(q, (0, 2, 1, 3))
    k_ = jnp.transpose(k, (0, 2, 1, 3))
    v_ = jnp.transpose(v, (0, 2, 1, 3))

    B, Hq, Sq, D = q_.shape
    _, _, Sk, _ = k_.shape

    if Sk % 128 != 0:
        raise NotImplementedError("Splash attention requires key/value sequence length to be a multiple of 128.")

    q_ = q_ * (1.0 / math.sqrt(D))

    mesh = _current_mesh()
    if mesh.empty:
        raise RuntimeError("TPU splash attention requires a JAX mesh context.")

    def _named_sharding_of(x: jax.Array, *, label: str) -> NamedSharding:
        """Extract NamedSharding from a JAX value or tracer.

        In JAX, `.sharding` is not available on tracers during staging; however the sharding
        is still available on the underlying abstract value in many cases.
        """
        sharding = None
        try:
            sharding = x.sharding  # type: ignore[attr-defined]
        except Exception:
            sharding = None
        if sharding is None:
            aval = getattr(x, "aval", None)
            sharding = getattr(aval, "sharding", None) if aval is not None else None
        if not isinstance(sharding, NamedSharding):
            raise TypeError(
                f"TPU splash attention expects NamedSharding on {label} under an explicit mesh; got {sharding!r}."
            )
        return sharding

    q_sharding = _named_sharding_of(q_, label="q")
    k_sharding = _named_sharding_of(k_, label="k")
    v_sharding = _named_sharding_of(v_, label="v")

    q_pspec = q_sharding.spec
    k_pspec = k_sharding.spec
    v_pspec = v_sharding.spec

    # KV sequence must not be sharded for splash attention.
    if k_pspec[2] is not None:
        raise NotImplementedError(
            "Splash attention does not support sharding the KV sequence dimension. "
            f"Got KV sequence spec: {k_pspec[2]}"
        )

    head_shards = splash_partition_spec_shard_factor(q_pspec[1], mesh)
    q_seq_shards = splash_partition_spec_shard_factor(q_pspec[2], mesh)
    kv_seq_shards = splash_partition_spec_shard_factor(k_pspec[2], mesh)

    block_sizes = splash_attention_block_sizes(
        q_seq_len=Sq,
        kv_seq_len=Sk,
        q_seq_shards=q_seq_shards,
        kv_seq_shards=kv_seq_shards,
        max_block_size=DEFAULT_SPLASH_BLOCK_SIZE,
    )

    if mask is None:
        mask_spec = None
        segment_id_lowering = lower_splash_segment_ids()
    elif isinstance(mask, AttentionMask):
        if mask.sliding_window is not None:
            if mask.sliding_window <= 0:
                raise ValueError(f"sliding_window must be positive, got {mask.sliding_window}")

        mask_spec = SplashAttentionMaskSpec(
            is_causal=mask.is_causal,
            sliding_window=mask.sliding_window,
        )

        if mask.segment_ids is not None:
            q_segment_ids, kv_segment_ids = mask.segment_ids
            # Each query shard needs its local document IDs; KV stays gathered with K/V.
            q_seg_axes = (
                PartitionSpec(q_pspec[0], q_pspec[2]) if q_segment_ids.ndim == 2 else PartitionSpec(q_pspec[2])
            )
            kv_seg_axes = (
                PartitionSpec(k_pspec[0], k_pspec[2]) if kv_segment_ids.ndim == 2 else PartitionSpec(k_pspec[2])
            )
            q_segment_ids = reshard(q_segment_ids, NamedSharding(mesh, q_seg_axes))
            kv_segment_ids = reshard(kv_segment_ids, NamedSharding(mesh, kv_seg_axes))
            q_seg_sharding = _named_sharding_of(q_segment_ids, label="segment_ids.q")
            kv_seg_sharding = _named_sharding_of(kv_segment_ids, label="segment_ids.kv")
            segment_id_lowering = lower_splash_segment_ids(
                q_segment_ids=q_segment_ids,
                kv_segment_ids=kv_segment_ids,
                q_segment_ids_axes=q_seg_sharding.spec,
                kv_segment_ids_axes=kv_seg_sharding.spec,
                q_segment_batch_axis=0 if q_segment_ids.ndim == 2 else None,
                kv_segment_batch_axis=0 if kv_segment_ids.ndim == 2 else None,
            )
        else:
            segment_id_lowering = lower_splash_segment_ids()
    else:
        raise NotImplementedError("Dense masks are not supported for splash attention.")

    mask_lowering = lower_splash_attention_mask(
        mask=mask_spec,
        q_seq_len=Sq,
        kv_seq_len=Sk,
        num_heads=Hq,
        q_seq_shards=q_seq_shards,
    )

    splash_kernel = splash_attention_kernel.make_splash_mha(
        mask=mask_lowering.kernel_mask,
        block_sizes=block_sizes,
        head_shards=head_shards,
        q_seq_shards=q_seq_shards,
    )
    # The kernel carries global mask metadata, including query positions; slice it with Q.
    kernel_sharding = NamedSharding(mesh, PartitionSpec(q_pspec[1], q_pspec[2]))
    kernel_specs = splash_kernel.manual_sharding_spec(kernel_sharding)
    splash_kernel = reshard(splash_kernel, kernel_specs)

    @functools.partial(
        shard_map,
        mesh=mesh,
        in_specs=(q_pspec, k_pspec, v_pspec, segment_id_lowering.segment_ids_axes, kernel_specs),
        out_specs=q_pspec,
        check_vma=False,
    )
    def wrap(q_bhsd, k_bhsd, v_bhsd, seg_ids, kernel):
        return jax.vmap(kernel, in_axes=(0, 0, 0, segment_id_lowering.segment_batch_axis))(
            q_bhsd,
            k_bhsd,
            v_bhsd,
            seg_ids,
        )

    # pyrefly: ignore[bad-specialization, bad-argument-count]  # jax.shard_map decorator erases wrap's real signature
    out = wrap(q_, k_, v_, segment_id_lowering.segment_ids, splash_kernel)
    return jnp.transpose(out, (0, 2, 1, 3)).astype(v.dtype)


def attention(
    q: Float[Array, "B Q Hq D"],
    k: Float[Array, "B K Hkv D"],
    v: Float[Array, "B K Hkv D"],
    mask: AttentionMask | Bool[Array, "B Q K"] | Float[Array, "B Q K"] | None,
    *,
    implementation: GrugAttentionImplementation | None = None,
    context_layout: ContextAttentionLayout = DEFAULT_CONTEXT_ATTENTION_LAYOUT,
    context_axis: str | None = None,
) -> Float[Array, "B Q Hq D"]:
    """Shard queries over context_axis when supplied and select the backend's K/V layout."""
    if context_axis is not None:
        use_halo = (
            isinstance(mask, AttentionMask)
            and mask.context_halo is not None
            and implementation in ("gpu_fa4_cute", "gpu_fa4_cute_sm100", "gpu_fa4_cute_sm100_deterministic")
        )
        kv_axis = context_axis if use_halo else None
        q = reshard_sequence_axis(q, context_axis)
        k = reshard_sequence_axis(k, kv_axis)
        v = reshard_sequence_axis(v, kv_axis)

    if implementation == "reference":
        return reference_attention(q, k, v, mask, logits_dtype=jnp.float32)
    if implementation == "torch_order":
        return torch_order_attention(q, k, v, mask)
    if implementation == "xla_flash":
        from levanter.grug.attention._xla_flash import xla_flash_attention  # noqa: PLC0415

        return xla_flash_attention(q, k, v, mask)
    if implementation == "gpu_fa4_cute":
        from levanter.grug.attention._fa4_cute import gpu_fa4_cute_attention  # noqa: PLC0415

        return gpu_fa4_cute_attention(q, k, v, mask, context_layout=context_layout)
    if implementation in ("gpu_fa4_cute_sm100", "gpu_fa4_cute_sm100_deterministic"):
        from levanter.grug.attention._fa4_cute import gpu_fa4_cute_sm100_attention  # noqa: PLC0415

        return gpu_fa4_cute_sm100_attention(
            q,
            k,
            v,
            mask,
            context_layout=context_layout,
            deterministic=implementation == "gpu_fa4_cute_sm100_deterministic",
        )
    if implementation == "gpu_pallas_triton_flash":
        from levanter.grug.attention._amd_pallas_triton_flash import pallas_triton_flash_attention  # noqa: PLC0415

        if not isinstance(mask, AttentionMask):
            raise NotImplementedError("gpu_pallas_triton_flash needs an AttentionMask, not a dense mask or None.")
        return pallas_triton_flash_attention(q, k, v, mask)
    if implementation == "gpu_aiter_flash":
        from levanter.grug.attention._amd_aiter_flash import aiter_flash_attention  # noqa: PLC0415

        if not isinstance(mask, AttentionMask):
            raise NotImplementedError("gpu_aiter_flash needs an AttentionMask, not a dense mask or None.")
        return aiter_flash_attention(q, k, v, mask)
    if implementation == "gpu_triton_flash":
        from levanter.grug.attention._triton_flash import triton_flash_attention  # noqa: PLC0415

        if not isinstance(mask, AttentionMask):
            raise NotImplementedError("gpu_triton_flash needs an AttentionMask, not a dense mask or None.")
        return triton_flash_attention(q, k, v, mask)
    if implementation == "tpu_splash":
        if isinstance(mask, jax.Array):
            raise NotImplementedError("Dense masks are not supported for splash attention.")
        return _tpu_splash_attention(q, k, v, mask)
    if implementation is not None:
        raise ValueError(f"Unknown Grug attention implementation: {implementation}")

    if jax.default_backend() == "tpu":
        if isinstance(mask, jax.Array):
            return reference_attention(q, k, v, mask, logits_dtype=jnp.float32)
        return _tpu_splash_attention(q, k, v, mask)
    return reference_attention(q, k, v, mask, logits_dtype=jnp.float32)


__all__ = [
    "AttentionMask",
    "ContextAttentionLayout",
    "DEFAULT_CONTEXT_ATTENTION_LAYOUT",
    "GrugAttentionImplementation",
    "RotaryConfig",
    "align_kv_heads",
    "apply_rotary_embedding",
    "attention",
    "reference_attention",
    "reshard_sequence_axis",
    "token_validity_from_attention_mask",
]
