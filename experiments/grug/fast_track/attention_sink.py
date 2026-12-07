# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Causal softmax attention that also returns its per-row log-sum-exp, for the MLA attention sink
(``mla_attn_sink``).

A sink logit ``s`` that joins a query's softmax with a zero value scales that head's output by
``exp(lse) / (exp(lse) + exp(s)) = sigmoid(lse - s)``, so the sink needs ``lse`` and its gradient. On GPU this pairs
the ``gpu_pallas_fa4`` forward, which already computes ``lse``, with the native SM90 FA4 backward, which takes the
``lse`` cotangent (H100, head dim 128). Off GPU the output is the reference attention and ``lse`` the reference
scores' log-sum-exp.
"""

import functools
import math

import jax
import jax.numpy as jnp
from jax import shard_map
from jax.sharding import NamedSharding, auto_axes, get_abstract_mesh, reshard
from jax.sharding import PartitionSpec as P
from jaxtyping import Array, Float
from levanter.grug.attention import AttentionMask, align_kv_heads, attention
from levanter.grug.attention._fa4_cute import _partitioned_dims, _segmented_kernel_config, _self_attention_lower_bounds
from levanter.grug.attention._fa4_cute_backend import segmented_flash_attention_backward
from levanter.grug.attention._fa4_cute_config import Flash4CuteKernelConfig
from levanter.grug.attention._inkling_relpos import dense_rel_bias, rel_extent_of_band
from levanter.grug.attention._pallas_fa4 import _forward as _pallas_forward
from levanter.kernels.pallas.autotune_utils import named_sharding_of
from levanter.sharding import partition_spec_of

GPU_PALLAS_FA4 = "gpu_pallas_fa4"
_MASKED_SCORE = -1e9


@functools.partial(jax.custom_vjp, nondiff_argnums=(6, 7, 8))
def _attention_with_lse(
    q, k, v, lower_bounds, valid, rel_bias, scale: float, kernel_config: Flash4CuteKernelConfig, plain_causal: bool
):
    return _pallas_forward(q, k, v, lower_bounds, valid, rel_bias, scale, plain_causal)


def _attention_with_lse_fwd(q, k, v, lower_bounds, valid, rel_bias, scale, kernel_config, plain_causal):
    out, lse = _pallas_forward(q, k, v, lower_bounds, valid, rel_bias, scale, plain_causal)
    return (out, lse), (q, k, v, out, lse, lower_bounds, valid, rel_bias)


def _attention_with_lse_bwd(scale, kernel_config, plain_causal, residuals, cotangents):
    q, k, v, out, lse, lower_bounds, valid, rel_bias = residuals
    dout, dlse = cotangents
    grads = segmented_flash_attention_backward(
        q,
        k,
        v,
        out,
        dout.astype(q.dtype),
        lse,
        lower_bounds,
        valid,
        rel_bias,
        softmax_scale=scale,
        kernel_config=kernel_config,
        q_offset=jnp.zeros((1,), dtype=jnp.int32),
        dlse=jnp.where(jnp.isfinite(lse), dlse.astype(jnp.float32), 0.0),
    )
    if rel_bias is None:
        dq, dk, dv = grads
        return dq, dk, dv, None, None, None
    dq, dk, dv, d_rel_bias = grads
    return dq, dk, dv, None, None, d_rel_bias.astype(rel_bias.dtype)


_attention_with_lse.defvjp(_attention_with_lse_fwd, _attention_with_lse_bwd)


def _gpu_pallas_fa4_with_lse(
    q: Float[Array, "B S H D"],
    k: Float[Array, "B S Hkv D"],
    v: Float[Array, "B S Hkv D"],
    mask: AttentionMask,
    rel_bias: Float[Array, "B H S W"] | None,
) -> tuple[Float[Array, "B S H D"], Float[Array, "B H S"]]:
    """``gpu_pallas_fa4_attention`` returning ``(out, lse)`` with a differentiable ``lse``."""
    if not mask.is_causal or q.shape[1] != k.shape[1]:
        raise NotImplementedError("mla_attn_sink supports causal self-attention masks only")
    if mask.fa4_bounds is not None:
        lower_bounds, valid = mask.fa4_bounds
    else:
        lower_bounds, valid = _self_attention_lower_bounds(q, k, mask, backend_name="mla_attn_sink")
    plain_causal = mask.segment_ids is None and mask.fa4_bounds is None and mask.sliding_window is None
    scale = 1.0 / math.sqrt(q.shape[-1])
    kernel_config = _segmented_kernel_config(q.shape[-1], None if rel_bias is None else rel_extent_of_band(rel_bias))

    def local(q, k, v, lower_bounds, valid, *bias):
        bias_arg = bias[0] if bias else None
        return _attention_with_lse(q, k, v, lower_bounds, valid, bias_arg, scale, kernel_config, plain_causal)

    bias_args = () if rel_bias is None else (rel_bias,)
    mesh = get_abstract_mesh()
    if mesh is None or mesh.empty:
        return local(q, k, v, lower_bounds, valid, *bias_args)
    q_dims = _partitioned_dims(q, mesh)
    if q_dims[1] or q_dims[3]:
        raise NotImplementedError(f"mla_attn_sink supports batch/head sharding only, got {partition_spec_of(q)}")
    q_spec = tuple(partition_spec_of(q))
    out_spec = P(*q_spec, *((None,) * (q.ndim - len(q_spec))))
    lse_spec = P(out_spec[0], out_spec[2], None)
    metadata = P(out_spec[0], None)
    lower_bounds, valid = reshard(lower_bounds, metadata), reshard(valid, metadata)
    bias_args = tuple(reshard(b, P(out_spec[0], out_spec[2], None, None)) for b in bias_args)
    return shard_map(local, mesh=mesh, out_specs=(out_spec, lse_spec), check_vma=False)(
        q, k, v, lower_bounds, valid, *bias_args
    )


def _reference_lse_math(
    q: Float[Array, "B S H D"],
    k: Float[Array, "B S Hkv D"],
    allowed: jax.Array | None,
    rel_bias_dense: Float[Array, "B H S S"] | None,
) -> Float[Array, "B H S"]:
    k = align_kv_heads(k, num_q_heads=q.shape[2])
    scale = 1.0 / math.sqrt(q.shape[-1])
    scores = jnp.einsum("bqhd,bkhd->bhqk", q.astype(jnp.float32) * scale, k.astype(jnp.float32))
    if rel_bias_dense is not None:
        scores = scores + rel_bias_dense.astype(jnp.float32)
    if allowed is not None:
        allowed = allowed[None] if allowed.ndim == 2 else allowed
        scores = jnp.where(allowed[:, None], scores, _MASKED_SCORE)
    return jax.nn.logsumexp(scores, axis=-1)


def _reference_with_lse(
    q: Float[Array, "B S H D"],
    k: Float[Array, "B S Hkv D"],
    v: Float[Array, "B S Hkv D"],
    mask: AttentionMask,
    rel_bias: Float[Array, "B H S W"] | None,
) -> tuple[Float[Array, "B S H D"], Float[Array, "B H S"]]:
    out = attention(q, k, v, mask, implementation=None, rel_bias=rel_bias)
    allowed = mask.materialize_mask(q.shape[1], k.shape[1])
    rel_bias_dense = None if rel_bias is None else dense_rel_bias(rel_bias, q.shape[1], k.shape[1])
    sharding = named_sharding_of(q)
    if sharding is None:
        return out, _reference_lse_math(q, k, allowed, rel_bias_dense)
    spec = (*sharding.spec, *((None,) * (q.ndim - len(sharding.spec))))
    lse_sharding = NamedSharding(sharding.mesh, P(spec[0], spec[2], None))
    # Like the reference attention, the contractions run under Auto axes with only the output pinned.
    lse = auto_axes(_reference_lse_math, out_sharding=lse_sharding)(q, k, allowed, rel_bias_dense)
    return out, lse


def attention_with_lse(
    q: Float[Array, "B S H D"],
    k: Float[Array, "B S Hkv D"],
    v: Float[Array, "B S Hkv D"],
    mask: AttentionMask,
    *,
    implementation: str | None,
    rel_bias: Float[Array, "B H S W"] | None,
) -> tuple[Float[Array, "B S H D"], Float[Array, "B H S"]]:
    """Causal attention ``(out, lse)``: ``lse[b, h, i]`` is the natural-log log-sum-exp of query ``i``'s scaled,
    biased logits over its allowed keys, differentiable. ``implementation`` is ``gpu_pallas_fa4`` on GPU, else None
    (the reference path)."""
    if implementation == GPU_PALLAS_FA4:
        return _gpu_pallas_fa4_with_lse(q, k, v, mask, rel_bias)
    if implementation is None:
        return _reference_with_lse(q, k, v, mask, rel_bias)
    raise ValueError(f"mla_attn_sink needs gpu_attention={GPU_PALLAS_FA4!r} on GPU, got {implementation!r}")
