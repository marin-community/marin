# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0
"""Inkling (Thinking Machines) relative-position bias helpers for FA4/CuTe attention.

The bias is a per-head, content-dependent additive term on the pre-softmax logits:
``bias[b,h,i,j] = R[b,h,i,:] . proj[:, i-j]`` for ``0 <= i-j < rel_extent`` (else 0).

Attention consumes it in a *banded, key-aligned* layout ``[B, H, S, W]`` with
``W = rel_extent + REL_BIAS_BLOCK``: queries are grouped in blocks of ``REL_BIAS_BLOCK`` rows, and
row ``i`` (block start ``i0 = i // REL_BIAS_BLOCK * REL_BIAS_BLOCK``) stores the bias for keys
``j = i0 - rel_extent + x`` at column ``x``::

    bias[b,h,i,j] = band[b,h,i, j - i0 + rel_extent]   if 0 <= j - i0 + rel_extent < W, else 0

Every query row of a block shares the same key window, so a (query tile, key tile) pair reads a
dense, aligned sub-tile of ``band`` -- no per-element distance gather or band test in the kernels.
Distances outside ``[0, rel_extent)`` are stored as zeros by :func:`inkling_rel_bias`.

The compact form ``A[b,h,i,delta]`` (``delta = i - j``) is the distance-indexed view of the same band
(:func:`band_to_compact` / :func:`compact_to_band`). The backward kernels write the band gradient
in-kernel: the bias is additive in the logits, so ``dBand`` is dScore at the band positions read.
"""

import jax.numpy as jnp
from jax.sharding import PartitionSpec
from jaxtyping import Array, Bool, Float, Int

# Query-block granularity of the banded bias layout. Kernel query tiles must divide it, and kernel
# key tiles must divide both it and rel_extent, so every visited (query tile, key tile) pair maps to
# a whole aligned sub-tile of the band.
REL_BIAS_BLOCK = 128


def rel_bias_band_width(rel_extent: int) -> int:
    """Width ``W`` of the banded bias layout for a given ``rel_extent``."""
    return rel_extent + REL_BIAS_BLOCK


def rel_extent_of_band(band: Float[Array, "B H S W"]) -> int:
    """Inverse of :func:`rel_bias_band_width` for a banded bias tensor."""
    rel_extent = band.shape[-1] - REL_BIAS_BLOCK
    if rel_extent <= 0:
        raise ValueError(f"banded bias width {band.shape[-1]} must exceed REL_BIAS_BLOCK={REL_BIAS_BLOCK}")
    return rel_extent


def _band_distance(rel_extent: int) -> tuple[Int[Array, "T W"], Bool[Array, "T W"]]:
    """Distance ``delta = i - j`` at (row phase p = i - i0, band column x), and whether it is in band."""
    phase = jnp.arange(REL_BIAS_BLOCK)[:, None]
    column = jnp.arange(rel_bias_band_width(rel_extent))[None, :]
    delta = phase + rel_extent - column
    return delta, (delta >= 0) & (delta < rel_extent)


def _skewed_bank(proj: Float[Array, "R L"]) -> Float[Array, "R T W"]:
    """Per-phase bank ``bank[r, p, x] = proj[r, p + L - x]`` for in-band distances, else 0.

    Built with reverse/pad/reshape/slice only (row ``p`` is the reversed bank shifted right by
    ``p + 1``), so its transpose is also pure data movement -- a gather here would make the bank
    gradient a heavily contended scatter-add.
    """
    rank, rel_extent = proj.shape
    width = rel_bias_band_width(rel_extent)
    # Reversed bank, zero-padded to width W + 1: z[r, j] = proj[r, L - 1 - j] for j < L.
    z = jnp.pad(proj[:, ::-1], ((0, 0), (0, width + 1 - rel_extent)))
    # Row p of the flattened [T, W + 1] tiling, read with row stride W and a one-element lead-in, is z
    # shifted right by p + 1; the wrap-around reads land in z's zero padding.
    flat = jnp.broadcast_to(z[:, None, :], (rank, REL_BIAS_BLOCK, width + 1)).reshape(rank, -1)
    flat = jnp.pad(flat, ((0, 0), (1, 0)))[:, : REL_BIAS_BLOCK * width]
    return flat.reshape(rank, REL_BIAS_BLOCK, width)


def inkling_rel_bias(
    relative_states: Float[Array, "B H S R"],
    proj: Float[Array, "R L"],
    *,
    out_sharding: PartitionSpec | None = None,
) -> Float[Array, "B H S W"]:
    """Banded Inkling bias ``band[b,h,i,x] = R[b,h,i,:] . proj[:, i - j(x)]`` (0 outside the band).

    Computed directly in the banded layout by one batched contraction against a per-phase skewed
    copy of the (tiny) bank, so the ``[B,H,S,W]`` tensor is written exactly once.
    """
    b, h, s, r = relative_states.shape
    rel_extent = proj.shape[1]
    if s % REL_BIAS_BLOCK != 0:
        raise ValueError(f"sequence length {s} must be a multiple of REL_BIAS_BLOCK={REL_BIAS_BLOCK}")
    bank = _skewed_bank(proj)
    blocked = relative_states.reshape(b, h, s // REL_BIAS_BLOCK, REL_BIAS_BLOCK, r)
    out_sharding_5d = None if out_sharding is None else PartitionSpec(*out_sharding[:3], None, out_sharding[3])
    band = jnp.einsum("bhtpr,rpw->bhtpw", blocked, bank, out_sharding=out_sharding_5d)
    return band.reshape(b, h, s, rel_bias_band_width(rel_extent))


def dense_rel_bias(band: Float[Array, "B H Q W"], q_len: int, k_len: int) -> Float[Array, "B H Q K"]:
    """Expand a banded bias to the dense ``[B,H,Q,K]`` additive logit term (reference path).

    Pure data movement (pad/reshape/slice), so the transpose (the band gradient) is data movement too.
    The element-wise ``take_along_axis`` form (``_dense_rel_bias_gather``) lowered on TPU to a 2^28-element
    gather and, in the backward pass, a sorted scatter-add over the same indices: about 97% of device
    time and ~185 s per d512 step on v4 (planner q0175: profiles r2504, r2510, r2447).

    Row ``i`` of query block ``t`` (``i0 = 128 t``) puts band column ``x`` at key ``j = i0 - L + x``. Padding
    each block's ``[W]`` rows to ``R = K + L + 128`` and re-reading the flattened ``[T, R]`` with row length
    ``R - 128`` shifts row ``t`` right by ``128 t``; the wrap-around reads land in the previous row's zero
    padding (``R - 128 t >= W`` while ``128 t <= K``). Dropping the first ``L`` columns leaves keys ``0..K-1``.
    """
    b, h, s, w = band.shape
    if q_len != s or s % REL_BIAS_BLOCK or k_len < s:
        return _dense_rel_bias_gather(band, q_len, k_len)
    rel_extent = rel_extent_of_band(band)
    blocks = s // REL_BIAS_BLOCK
    row = k_len + rel_extent + REL_BIAS_BLOCK
    x = band.reshape(b, h, blocks, REL_BIAS_BLOCK, w).transpose(0, 1, 3, 2, 4)  # [B, H, phase, block, W]
    x = jnp.pad(x, ((0, 0), (0, 0), (0, 0), (0, 0), (0, row - w)))
    flat = x.reshape(b, h, REL_BIAS_BLOCK, blocks * row)[..., : blocks * (row - REL_BIAS_BLOCK)]
    skewed = flat.reshape(b, h, REL_BIAS_BLOCK, blocks, row - REL_BIAS_BLOCK)
    dense = skewed[..., rel_extent : rel_extent + k_len]  # [B, H, phase, block, K]
    return dense.transpose(0, 1, 3, 2, 4).reshape(b, h, s, k_len)


def _dense_rel_bias_gather(band: Float[Array, "B H Q W"], q_len: int, k_len: int) -> Float[Array, "B H Q K"]:
    """The element-wise gather form of :func:`dense_rel_bias` (any ``q_len``/``k_len``; slow on TPU)."""
    rel_extent = rel_extent_of_band(band)
    i_idx = jnp.arange(q_len)[:, None]
    j_idx = jnp.arange(k_len)[None, :]
    column = j_idx - (i_idx // REL_BIAS_BLOCK) * REL_BIAS_BLOCK + rel_extent  # [Q, K]
    valid = (column >= 0) & (column < band.shape[-1])
    gather_idx = jnp.broadcast_to(jnp.clip(column, 0, band.shape[-1] - 1), band.shape[:2] + (q_len, k_len))
    gathered = jnp.take_along_axis(band, gather_idx, axis=-1)
    return jnp.where(valid, gathered, jnp.zeros((), dtype=band.dtype))


def band_to_compact(band: Float[Array, "B H S W"]) -> Float[Array, "B H S L"]:
    """Compact distance-indexed ``A[b,h,i,delta]`` from a banded bias (in-band entries only)."""
    b, h, s, w = band.shape
    rel_extent = rel_extent_of_band(band)
    phase = jnp.arange(s)[:, None] % REL_BIAS_BLOCK
    column = phase + rel_extent - jnp.arange(rel_extent)[None, :]  # [S, L], always in [1, W)
    return jnp.take_along_axis(band, jnp.broadcast_to(column, (b, h, s, rel_extent)), axis=-1)


def compact_to_band(compact: Float[Array, "B H S L"]) -> Float[Array, "B H S W"]:
    """Banded layout from a compact ``A[b,h,i,delta]`` (zeros outside the band)."""
    b, h, s, rel_extent = compact.shape
    delta, in_band = _band_distance(rel_extent)
    phase = jnp.arange(s) % REL_BIAS_BLOCK
    idx = jnp.broadcast_to(jnp.clip(delta, 0, rel_extent - 1)[phase], (b, h, s, rel_bias_band_width(rel_extent)))
    gathered = jnp.take_along_axis(compact, idx, axis=-1)
    return jnp.where(in_band[phase], gathered, jnp.zeros((), dtype=compact.dtype))
