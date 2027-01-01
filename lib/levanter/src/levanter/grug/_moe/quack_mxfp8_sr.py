# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

"""MXFP8 projections whose backward operands come from the forward codes.

The activations and weights change contraction axis under differentiation.
Stochastic reorientation targets the values used by the forward GEMMs, including
the grouped ReLU² epilogue. The output cotangent still uses nearest rounding.
"""

import functools
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax.sharding import PartitionSpec as P
from jax.sharding import reshard

from levanter.grug._moe import quack_mxfp8 as mx
from levanter.grug.mxfp8 import MX_BLOCK, mx_quantize_cols
from levanter.grug.mxfp8_sr import Operand, _validate_seed
from levanter.grug.mxfp8_sr_pallas import quantize_pair, reorient_local


class _LinearResiduals(NamedTuple):
    x: jax.Array
    w: jax.Array
    x_tokens: Operand
    weight: Operand
    # None when the pair kernel already produced the dX operand.
    reorient_seed: jax.Array | None


class _ExpertResiduals(NamedTuple):
    x_tokens: Operand
    post_tokens: Operand
    up: Operand
    pre: jax.Array
    down: Operand
    cu: jax.Array
    weight_seed: jax.Array


class _WeightGradientArgs(NamedTuple):
    x_tokens: Operand
    d_up_tokens: Operand
    act_tokens: Operand
    dy_tokens: Operand
    cu: jax.Array


@functools.partial(jax.custom_vjp, nondiff_argnums=(4,))
def mx_linear_sr(
    x: jax.Array,
    w: jax.Array,
    activation_seed: jax.Array,
    weight_seed: jax.Array,
    out_sharding: P | None = None,
) -> jax.Array:
    """BF16 linear layer with native MXFP8 forward, dX and dW GEMMs on SM100.

    Pass uint32 scalars that vary with the layer, projection and training step.
    Reserve one consecutive activation seed per token shard. Weight draws are
    shared across token shards. Rematerialization must reuse the same seeds.
    Local sequence lengths and both weight dimensions must be multiples of 32.
    """
    _validate_seed(activation_seed)
    _validate_seed(weight_seed)
    # Inference and a checkpointed primal need only the forward orientation.
    return mx.mx_linear(x, w, out_sharding)


def _forward(x, w, activation_seed, weight_seed, out_sharding):
    _validate_seed(activation_seed)
    _validate_seed(weight_seed)
    x_spec = mx._token_spec(jax.typeof(x).sharding.spec, x.ndim)
    axes = tuple(axis for entry in x_spec for axis in mx._axes(entry))
    k, n = w.shape
    replicated = P(None, None)

    def local(z, w_rows, seed):
        rank = jax.lax.axis_index(axes).astype(jnp.uint32) if axes else jnp.uint32(0)
        if z.shape[-2] % MX_BLOCK:
            raise ValueError(f"expected whole local token blocks, got {z.shape}")
        x_rows, (values, scales) = quantize_pair(z.reshape(-1, k), seed + rank)
        y = mx._matmul_from_rows(x_rows, *w_rows)
        scales = scales.reshape(*z.shape[:-2], z.shape[-2] // MX_BLOCK, k)
        return y.reshape(*z.shape[:-1], n), (values.reshape(z.shape), scales)

    if w.dtype == jnp.bfloat16 and all(entry is None for entry in jax.typeof(w).sharding.spec):

        def weight_pair(wl, seed):
            return quantize_pair(wl, seed, weight=True)

        forward_w, backward_w = jax.shard_map(
            weight_pair, in_specs=(replicated, P()), out_specs=replicated, check_vma=False
        )(w, weight_seed)
    else:
        # Preserve FP32 master weights during quantization. Gather sharded
        # weights once, since new blocks can span input shards.
        forward_w = mx._gathered_mx_weight(w, "k")
        backward_w = None
    y, x_cols = jax.shard_map(local, in_specs=(x_spec, replicated, P()), out_specs=x_spec, check_vma=False)(
        reshard(x, x_spec), forward_w, activation_seed
    )
    if out_sharding is not None:
        y = reshard(y, out_sharding)
    if backward_w is None:
        return y, _LinearResiduals(x, w, x_cols, forward_w, weight_seed)
    return y, _LinearResiduals(x, w, x_cols, backward_w, None)


def _backward(out_sharding, residuals, g):
    del out_sharding
    x, w = residuals.x, residuals.w
    original, x_spec, w_spec, axes, dw_spec = mx._linear_sharding(x, w)
    k, n = w.shape

    def local(x_t, grad, w_pair, key):
        gv, gt = quantize_pair(grad.reshape(-1, n), None)
        wt = w_pair if key is None else reorient_local(w_pair[0], w_pair[1], key, weight=True)
        dx = mx.mxfp8_matmul_dgrad(gv, *wt).reshape(x_t[0].shape)
        dw = mx._wgrad_from_cols((x_t[0].reshape(-1, k), x_t[1].reshape(-1, k)), gt)
        return dx, mx._reduce_partial_to_spec(dw, dw_spec, axes)

    dx, dw = jax.shard_map(
        local, in_specs=(x_spec, x_spec, P(None, None), P()), out_specs=(x_spec, dw_spec), check_vma=False
    )(residuals.x_tokens, reshard(g, x_spec), residuals.weight, residuals.reorient_seed)
    return reshard(dx, original).astype(x.dtype), reshard(dw, w_spec).astype(w.dtype), None, None


mx_linear_sr.defvjp(_forward, _backward, optimize_remat=True)


def _forward_weight(weight: Operand) -> Operand:
    values, scales = weight
    return values, mx.blocked_scales(scales.swapaxes(1, 2))


def _dgrad_weight(weight: Operand, seed: jax.Array) -> Operand:
    values, scales = reorient_local(*weight, seed, weight=True)
    return values, mx.blocked_scales(scales)


def relu2_expert_mlp_sr_fwd(x, w_up, w_down, cu, activation_seed, weight_seed):
    """Local grouped ReLU² forward. Save the actual operands for dX and dW.

    Accept BF16 activations or rows dispatched as packed MXFP8. Reserve two
    consecutive seeds per stream. The activation stream belongs to this local
    token batch and the weight stream to the bank, across tokens and replicas.
    """
    _validate_seed(activation_seed)
    _validate_seed(weight_seed)
    blocks = mx.token_scale_blocks(cu, x.shape[0])
    if x.dtype == jnp.uint8:
        values, scales = mx._dispatched_rows(x, w_up.shape[1])
        x_tokens = reorient_local(values, scales, activation_seed, blocks=blocks)
        grid = mx.padded_scale_rows(scales, cu)
    else:
        (values, grid), x_tokens = quantize_pair(x, activation_seed, blocks=blocks)
    up, down = mx_quantize_cols(w_up), mx_quantize_cols(w_down)
    pre, post, post_scales = mx.mxfp8_relu2_grouped_gemm(values, grid, *_forward_weight(up), cu, b_major="n")
    y = mx.mxfp8_grouped_gemm(post, post_scales, *_forward_weight(down), cu, b_major="n")
    post_tokens = reorient_local(post, post_scales, activation_seed + 1, blocks=blocks)
    return y, _ExpertResiduals(x_tokens, post_tokens, up, pre, down, cu, weight_seed)


def relu2_expert_mlp_sr_backward_parts(residuals, dy):
    """Return dX, the routing dot product and arguments for expert_mlp_mxfp8_token_wgrads."""
    x_tokens, post_tokens, up, pre, down, cu, weight_seed = residuals
    blocks = mx.token_scale_blocks(cu, dy.shape[0])
    (g, gs), dy_tokens = quantize_pair(dy, None, blocks=blocks)
    _, dpre, ds, output_dot = mx.mxfp8_drelu2_grouped_gemm(
        g, gs, *_dgrad_weight(down, weight_seed), pre, cu, store_post=False
    )
    dx = mx.mxfp8_grouped_gemm(dpre, ds, *_dgrad_weight(up, weight_seed + 1), cu, b_major="k")
    dpre_tokens = reorient_local(dpre, ds, None, blocks=blocks)
    return dx, output_dot, _WeightGradientArgs(x_tokens, dpre_tokens, post_tokens, dy_tokens, cu)
