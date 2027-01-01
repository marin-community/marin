# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

"""Stochastic reorientation of a local MXFP8 operand for a second contraction.

For example, the forward pass of a linear layer reads X[T, K] in blocks along K.
Its weight gradient contracts along T. Reorienting the stored forward values keeps
the second rounding centered on the X that produced the forward pass.
"""

import warnings
from collections.abc import Sequence
from typing import Literal

import jax
import jax.numpy as jnp

from levanter.grug.mxfp8 import MX_BLOCK

_MIX_FIRST = 0x7FEB352D
_MIX_SECOND = 0x846CA68B
_STREAM_OFFSET = 0x9E3779B9
Implementation = Literal["jax", "triton"]
Operand = tuple[jax.Array, jax.Array]
RowBlocks = tuple[jax.Array, jax.Array]


def _mix(x: jax.Array) -> jax.Array:
    # Chris Wellons' lowbias32 permutation. Odd multipliers and xor shifts
    # permute all 32-bit indices. This does not imply independent draws.
    x = (x ^ (x >> 16)) * jnp.uint32(_MIX_FIRST)
    x = (x ^ (x >> 15)) * jnp.uint32(_MIX_SECOND)
    return x ^ (x >> 16)


def _words(index: jax.Array, seed: jax.Array) -> jax.Array:
    return _mix(_mix(index.astype(jnp.uint32) ^ seed) ^ (seed + jnp.uint32(_STREAM_OFFSET)))


def _round_block(raw: jax.Array, old: jax.Array, bits: jax.Array, axis: int) -> Operand:
    """Round one block of decoded forward values, including magnitudes outside float32."""
    # Magnitude = significand * 2**(exponent - 136). Normalize each nonzero
    # subnormal to four bits so an integer maximum selects the shared scale.
    q = (raw & 127).astype(jnp.int32)
    sig = jnp.where(q < 8, q, 8 + (q & 7))
    shift = jax.lax.clz(jnp.maximum(sig, 1)) - 28
    sig = sig << shift
    exponent = old.astype(jnp.int32) + jnp.maximum(q // 8 - 1, 0) - shift
    # The largest finite E4M3FN number has significand 14 and exponent 15.
    required = jnp.maximum(1, exponent - 14 + (sig > 14))
    scale = jnp.max(jnp.where(q == 0, 0, required), axis=axis, keepdims=True)
    scale = jnp.where(scale == 0, 127, scale)
    distance = scale - exponent
    # The normalized significand survives any exponent change until the
    # destination becomes subnormal. Only then is there a remainder.
    exact = sig - 8 * distance
    lower = sig >> jnp.clip(distance, 0, 4)
    # floor(frac(sig / 2**distance) * 2**32), including distances 33..35.
    left = sig.astype(jnp.uint32) << jnp.clip(32 - distance, 0, 31).astype(jnp.uint32)
    cutoff = left >> jnp.clip(distance - 32, 0, 4).astype(jnp.uint32)
    code = jnp.where(distance <= 0, exact, lower + (bits < cutoff))
    value = (raw & 128) | jnp.where(q == 0, 0, code).astype(jnp.uint8)
    return value, scale.astype(jnp.uint8)


def _reference(
    values: jax.Array, scales: jax.Array, seed: jax.Array, *, weight: bool, blocks: RowBlocks | None
) -> Operand:
    m, n = values.shape[-2:]
    raw = jax.lax.bitcast_convert_type(values, jnp.uint8)
    if weight:
        shape = (*values.shape[:-1], n // MX_BLOCK, MX_BLOCK)
        words = _words(jnp.arange(values.size, dtype=jnp.uint32).reshape(shape), seed)
        old = jnp.repeat(scales, MX_BLOCK, axis=-2).reshape(shape)
        out, e = _round_block(raw.reshape(shape), old, words, -1)
        return jax.lax.bitcast_convert_type(out.reshape(values.shape), values.dtype), e[..., 0]

    if blocks is None:
        rows = jnp.arange(m).reshape(-1, MX_BLOCK)
        valid = jnp.ones_like(rows, dtype=jnp.bool_)
    else:
        starts, counts = blocks
        rows = starts[:, None] + jnp.arange(MX_BLOCK)
        valid = jnp.arange(MX_BLOCK) < counts[:, None]
    index = rows[:, :, None] * n + jnp.arange(n)
    data = jnp.where(valid[:, :, None], raw[rows], 0)
    old = jnp.repeat(scales[rows], MX_BLOCK, axis=-1)
    out, e = _round_block(data, old, _words(index, seed), 1)
    if blocks is None:
        out = out.reshape(values.shape)
    else:
        out = jnp.zeros_like(raw).at[jnp.where(valid, rows, m)].set(out, mode="drop")
    return jax.lax.bitcast_convert_type(out, values.dtype), e[:, 0, :]


def _validate_blocks(blocks: RowBlocks) -> None:
    starts, counts = blocks
    if starts.ndim != 1 or starts.shape != counts.shape or starts.dtype != jnp.int32 or counts.dtype != jnp.int32:
        raise ValueError("expected equally sized int32 vectors of block starts and lengths")


def _validate_seed(seed: jax.Array) -> None:
    if seed.shape != () or seed.dtype != jnp.uint32:
        raise ValueError("seed must be a uint32 scalar")


def _validate_operand(values: jax.Array, scales: jax.Array, weight: bool, blocks: RowBlocks | None) -> None:
    if values.dtype != jnp.float8_e4m3fn or scales.dtype != jnp.uint8:
        raise TypeError("expected e4m3fn values and uint8 scale exponents")
    if values.ndim < 2 or (not weight and values.ndim != 2) or (weight and blocks is not None):
        raise ValueError("expected a matrix of activations or a dense weight matrix or bank")
    m, n = values.shape[-2:]
    if not values.size or n % MX_BLOCK or (blocks is None and m % MX_BLOCK) or values.size >= 2**31:
        raise ValueError(f"expected whole 32-element blocks and int32 local indices, got {values.shape}")
    expected = (*values.shape[:-2], m // MX_BLOCK, n) if weight else (m, n // MX_BLOCK)
    if scales.shape != expected:
        raise ValueError(f"expected scales of shape {expected}, got {scales.shape}")
    if blocks is not None:
        _validate_blocks(blocks)


def _supports_triton() -> bool:
    if jax.default_backend() != "gpu":
        return False
    capability = getattr(jax.devices()[0], "compute_capability", None)
    return capability is not None and float(capability) >= 10.0


def _select_implementation(implementation: Implementation | Sequence[Implementation] | None) -> Implementation:
    if implementation is None:
        return "triton" if _supports_triton() else "jax"
    choices = (implementation,) if isinstance(implementation, str) else tuple(implementation)
    if not choices or any(name not in ("jax", "triton") for name in choices):
        raise ValueError(f"expected one or more of 'jax' or 'triton', got {implementation!r}")
    for i, name in enumerate(choices):
        if name == "jax" or _supports_triton():
            return name
        if i + 1 < len(choices):
            warnings.warn(f"MXFP8 SR needs SM100 for Triton, trying {choices[i + 1]}", stacklevel=3)
    raise ValueError("MXFP8 SR Triton kernels require an SM100 or newer NVIDIA GPU")


def reorient(
    values: jax.Array,
    scales: jax.Array,
    seed: jax.Array,
    *,
    weight: bool = False,
    blocks: RowBlocks | None = None,
    implementation: Implementation | Sequence[Implementation] | None = None,
) -> Operand:
    """Re-block finite E4M3FN values without transposing their storage.

    For activations [T, K], uint8 scales [T, K/32] become [T/32, K].
    For weights [..., K, N], scales [..., K/32, N] become [..., K, N/32].
    Input exponents lie in [1, 254]. For ragged activations, pass disjoint
    (starts, lengths) in bounds, each length in [0, 32]. Exponents then
    have one row per block. Inactive payload rows are unspecified.

    The default uses Triton on SM100 and newer NVIDIA GPUs, JAX elsewhere.
    An explicit backend must be supported. A sequence tries backends in order
    and warns when falling back.

    Each logical row-major index gets a deterministic 32-bit word. Supply
    distinct seeds for different operand streams and reuse them on remat.
    For a uniform word the probability of rounding up a magnitude is
    floor(p * 2**32) / 2**32, where p is the fractional position between
    adjacent codes. The absolute bias in expectation is below one spacing
    divided by 2**32. This statement applies to the operand alone.
    """
    _validate_seed(seed)
    _validate_operand(values, scales, weight, blocks)
    backend = _select_implementation(implementation)
    if backend == "jax":
        return _reference(values, scales, seed, weight=weight, blocks=blocks)
    from levanter.grug.mxfp8_sr_pallas import reorient_local  # noqa: PLC0415

    return reorient_local(values, scales, seed, weight=weight, blocks=blocks)
