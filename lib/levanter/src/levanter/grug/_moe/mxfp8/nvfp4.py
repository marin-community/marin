# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

"""NVFP4 forward operands and their stochastic MXFP8 backward representations."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from levanter.grug._moe.mxfp8.quantize import E4M3_MAX, MXFP8_BLOCK_SIZE, _e8m0_scales, e8m0_to_f32

NVFP4_BLOCK_SIZE = 16


def _e4m3_spacing(magnitude: jax.Array) -> jax.Array:
    """Spacing to the next E4M3 number in this bin, including subnormals."""
    bits = jax.lax.bitcast_convert_type(magnitude, jnp.uint32)
    exponent = ((bits >> 23) & 255).astype(jnp.int32) - 127
    spacing_bits = (jnp.maximum(exponent - 3, -9) + 127).astype(jnp.uint32) << 23
    return jax.lax.bitcast_convert_type(spacing_bits, jnp.float32)


class Nvfp4Operand(NamedTuple):
    """Pairs of E2M1 values along K, E4M3 block scales, and FP32 outer scales."""

    packed: jax.Array
    scales: jax.Array
    outer: jax.Array

    def reconstruct(self) -> jax.Array:
        pairs = jax.lax.bitcast_convert_type(self.packed, jnp.float4_e2m1fn)
        blocks = pairs.astype(jnp.float32).reshape(*self.scales.shape, NVFP4_BLOCK_SIZE)
        values = blocks * self.scales.astype(jnp.float32)[..., None]
        return values.reshape(*self.packed.shape[:-1], self.packed.shape[-1] * 2) * self.outer


def quantize_nvfp4(x: jax.Array, *, weights: bool) -> Nvfp4Operand:
    """Quantize [tokens,K] activations or [experts,N,K] weights along the contraction axis."""
    if x.ndim != (3 if weights else 2) or x.shape[-1] % NVFP4_BLOCK_SIZE:
        raise ValueError(f"Expected NVFP4 {'weights' if weights else 'activations'} with aligned K, got {x.shape}")
    x = x.astype(jnp.float32)
    maximum = jnp.max(jnp.abs(x), axis=(-2, -1) if weights else -1, keepdims=True)
    # Four-over-six reserves headroom in the E4M3 block scale for the candidate that maps amax to 4.
    outer = maximum / (6.0 * (E4M3_MAX if weights else 256.0))
    outer = jnp.where(maximum == 0, 1.0, jnp.maximum(outer, jnp.finfo(jnp.float32).tiny))
    blocks = (x / outer).reshape(*x.shape[:-1], -1, NVFP4_BLOCK_SIZE)
    amax = jnp.max(jnp.abs(blocks), axis=-1)

    def encode(endpoint):
        # Score and encode the *stored* scales and nibbles. XLA's excess-precision
        # rewrite can eliminate a narrowing cast followed by widening inside a JIT.
        raw_scale = jnp.minimum(amax / endpoint, E4M3_MAX)
        scale_step = _e4m3_spacing(raw_scale)
        scale = jnp.rint(raw_scale / scale_step) * scale_step
        normalized = jnp.minimum(jnp.abs(blocks) / jnp.where(scale > 0, scale, 1.0)[..., None], 6.0)
        # E2M1 magnitudes are 0, 0.5, 1, 1.5, 2, 3, 4 and 6.
        step = jnp.where(normalized < 2.0, 0.5, jnp.where(normalized < 4.0, 1.0, 2.0))
        values = jnp.copysign(jnp.rint(normalized / step) * step, blocks)
        return values, scale

    values, scales = encode(6.0)
    if not weights:
        four, four_scales = encode(4.0)

        def error(q, scale):
            reconstructed = q * scale[..., None]
            return jnp.sum(jnp.square(reconstructed - blocks), axis=-1)

        use_four = error(four, four_scales) < error(values, scales)
        values = jnp.where(use_four[..., None], four, values)
        scales = jnp.where(use_four, four_scales, scales)

    pairs = values.astype(jnp.float4_e2m1fn).reshape(*x.shape[:-1], x.shape[-1] // 2, 2)
    return Nvfp4Operand(jax.lax.bitcast_convert_type(pairs, jnp.uint8), scales.astype(jnp.float8_e4m3fn), outer)


def backward_mxfp8(operand: Nvfp4Operand, key: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Reconstruct the forward values and stochastically quantize their transpose in blocks of 32."""
    transposed = operand.reconstruct().swapaxes(-1, -2)
    if transposed.shape[-1] % MXFP8_BLOCK_SIZE:
        raise ValueError("The MXFP8 backward contraction dimension must be a multiple of 32")
    blocks = transposed.reshape(*transposed.shape[:-1], -1, MXFP8_BLOCK_SIZE)
    scales = _e8m0_scales(jnp.max(jnp.abs(blocks), axis=-1))
    magnitude = jnp.abs(blocks) / e8m0_to_f32(scales)[..., None]
    # E4M3 has three fraction bits, with constant spacing 2^-9 in the subnormal
    # bin. Construct the two adjacent grid points in float32: a cast to E4M3
    # followed by widening can disappear under XLA's excess-precision rewrite.
    spacing = _e4m3_spacing(magnitude)
    units = magnitude / spacing
    floor = jnp.floor(units)
    round_up = jax.random.uniform(key, units.shape) < units - floor
    sampled = (floor + round_up.astype(jnp.float32)) * spacing
    q = jnp.copysign(sampled, blocks).astype(jnp.float8_e4m3fn)
    return q.reshape(transposed.shape), scales
