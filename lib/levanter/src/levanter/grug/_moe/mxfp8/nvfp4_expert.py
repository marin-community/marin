# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

"""Routed SwiGLU with native NVFP4 forward GEMMs and stochastic MXFP8 backward operands."""

import dataclasses
from typing import NamedTuple

import jax
import jax.numpy as jnp

from levanter.grug._moe.ep_ragged_all_to_all import _RoutingWeightGradient
from levanter.grug._moe.mxfp8.adapter import mxfp8_fused_gemm, mxfp8_fused_wgrad, nvfp4_grouped_gemm
from levanter.grug._moe.mxfp8.expert_mlp import _check_feature_sizes
from levanter.grug._moe.mxfp8.layout import GROUP_PAD, PaddedDispatch, aligned_dispatch_layout, wgrad_block_perm
from levanter.grug._moe.mxfp8.nvfp4 import Nvfp4Operand, backward_mxfp8, quantize_nvfp4
from levanter.grug._moe.mxfp8.quantize import WeightMajor, build_sf_wgrad, build_sfb
from levanter.grug._moe.mxfp8.triton_quant import dual_quantize_padded


class _Residuals(NamedTuple):
    x: Nvfp4Operand
    h: Nvfp4Operand
    gate_up: jax.Array
    w13: Nvfp4Operand
    w2: Nvfp4Operand
    layout: PaddedDispatch
    weight_dtype13: jax.Array
    weight_dtype2: jax.Array


def _token_operand(operand, key, perm):
    q, scales = backward_mxfp8(operand, key)
    return q.T, build_sf_wgrad(scales.T, perm)


@dataclasses.dataclass(frozen=True)
class _Nvfp4ExpertMlp:
    receiver_alignment = GROUP_PAD
    routing_weight_gradient = _RoutingWeightGradient.EXACT

    def forward(self, tokens, w13, w2, physical, active):
        _check_feature_sizes(tokens.shape[1], w2.shape[1])
        layout = aligned_dispatch_layout(physical, active, rows=tokens.shape[0])
        valid = layout.source_valid[:, None]
        x = quantize_nvfp4(jnp.where(valid, tokens, 0), weights=False)
        up_weight = quantize_nvfp4(w13.swapaxes(-1, -2), weights=True)
        down_weight = quantize_nvfp4(w2.swapaxes(-1, -2), weights=True)
        gate_up = jnp.where(valid, nvfp4_grouped_gemm(x, up_weight, layout.group_ends), 0)
        gate, up = jnp.split(gate_up.astype(jnp.float32), 2, axis=-1)
        h = quantize_nvfp4(jax.nn.silu(gate) * up, weights=False)
        output = jnp.where(valid, nvfp4_grouped_gemm(h, down_weight, layout.group_ends), 0)
        return output, _Residuals(
            x, h, gate_up, up_weight, down_weight, layout, jnp.zeros((), w13.dtype), jnp.zeros((), w2.dtype)
        )

    def apply(self, *args):
        output, residuals = self.forward(*args)
        return output, residuals.h.packed

    def backward(self, res, cotangent, *, rounding_key=None):
        if rounding_key is None:
            raise ValueError("NVFP4 backward requires an explicit rounding_key for stochastic requantization")
        # Different random streams for each tensor. A replay of the same training step uses the same streams.
        k_w2, k_w13, k_h, k_x = jax.random.split(rounding_key, 4)
        layout = res.layout
        valid = layout.source_valid[:, None]
        rows, hidden = cotangent.shape
        intermediate = res.h.packed.shape[1] * 2
        hidden_perm = wgrad_block_perm(layout.padded_group_sizes, rows=hidden, total_tokens=rows)
        inter_perm = wgrad_block_perm(layout.padded_group_sizes, rows=intermediate, total_tokens=rows)
        gate_up_perm = wgrad_block_perm(layout.padded_group_sizes, rows=2 * intermediate, total_tokens=rows)

        g = dual_quantize_padded(cotangent, layout, hidden_perm)
        w2, s2 = backward_mxfp8(res.w2, k_w2)
        dh = jnp.where(
            valid, mxfp8_fused_gemm(g.q_rows, g.sfa, w2, build_sfb(s2), layout.group_ends, b_major=WeightMajor.K), 0
        )
        gate, up = jnp.split(res.gate_up.astype(jnp.float32), 2, axis=-1)
        sig = jax.nn.sigmoid(gate)
        dg = dh.astype(jnp.float32) * up * sig * (1 + gate * (1 - sig))
        du = dh.astype(jnp.float32) * gate * sig
        dc = dual_quantize_padded(jnp.concatenate((dg, du), axis=-1).astype(jnp.bfloat16), layout, gate_up_perm)
        w13, s13 = backward_mxfp8(res.w13, k_w13)
        dx = mxfp8_fused_gemm(dc.q_rows, dc.sfa, w13, build_sfb(s13), layout.group_ends, b_major=WeightMajor.K)

        x, sx = _token_operand(res.x, k_x, hidden_perm)
        h, sh = _token_operand(res.h, k_h, inter_perm)
        dw13 = mxfp8_fused_wgrad(x, sx, dc.q_tokens, dc.sf_wgrad, layout.group_ends)
        dw2 = mxfp8_fused_wgrad(h, sh, g.q_tokens, g.sf_wgrad, layout.group_ends)
        return (
            jnp.where(valid, dx, 0),
            dw13.astype(res.weight_dtype13.dtype),
            dw2.astype(res.weight_dtype2.dtype),
            None,
        )
