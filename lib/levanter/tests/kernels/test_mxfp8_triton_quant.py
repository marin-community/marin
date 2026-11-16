# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

"""Bitwise gate for the Triton MXFP8 dual-quantize producer.

The inputs are the aligned receiver buffer the MXFP8 expert MLP quantizes in place: each expert
starts on a GROUP_PAD-row boundary, and the rows in the gaps between experts and past the last
were not received and hold NaN and +inf. `dual_quantize_padded` must return the bytes of the
pure-JAX composition ``dual_quantize_activation`` of that buffer with every unreceived row zeroed,
both FP8 copies and both swizzled scale layouts, in every row before the last expert's end and in
those rows' scales; it leaves the rest unspecified. The received rows hold experts without rows and
32x32 blocks built to hit each corner of the scale and rounding rules, down to blocks whose scale
clips to the smallest E8M0 scale. The kernel runs only on a GPU with FP8 support, so these tests
skip elsewhere.
"""

import functools
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from levanter.grug._moe.ep_common import _aligned_receiver_rows, _receiver_group_spans
from levanter.grug._moe.mxfp8 import triton_quant
from levanter.grug._moe.mxfp8.layout import GROUP_PAD, aligned_dispatch_layout, wgrad_block_perm
from levanter.grug._moe.mxfp8.quantize import dual_quantize_activation
from levanter.grug._moe.mxfp8.triton_quant import dual_quantize_padded, quantize_rows_padded
from levanter.utils.jax_utils import nvidia_compute_capability

_OUTPUTS = ("q_rows", "sfa", "q_tokens", "sf_wgrad")
_BLOCK = 32
_BF16_MAX = 3.3895313892515355e38
# The receiver capacity and hidden size of one expert chunk of the 535B EP run on one GPU, with 3
# local experts: the largest buffer the quantizer is used on.
_LARGE_CAPACITY = 302_336
_LARGE_HIDDEN = 3072


def _requires_gpu():
    capability = nvidia_compute_capability()
    if capability is None or capability < 8.9:
        pytest.skip("requires an NVIDIA GPU with compute capability 8.9 or newer")
    pytest.importorskip("triton")
    pytest.importorskip("jax_triton")


@pytest.mark.parametrize(
    ("model", "architecture", "supported"),
    [("AMD Instinct MI300X", "gfx942", False), ("NVIDIA A100", "8.0", False), ("NVIDIA L4", "8.9", True)],
)
def test_quantizer_availability_on_gpu(monkeypatch, model, architecture, supported):
    device = SimpleNamespace(platform="gpu", device_kind=model, compute_capability=architecture)
    monkeypatch.setattr(jax, "local_devices", lambda: [device])
    # Model a process with the optional Triton dependencies installed, even on CPU test hosts.
    monkeypatch.setattr(triton_quant, "jt", object())
    monkeypatch.setattr(triton_quant, "_dual_quantize_padded_kernel", object())
    assert triton_quant.mxfp8_triton_quant_available() is supported


def _pow2(exponent):
    return jax.lax.bitcast_convert_type((exponent + 127) << 23, jnp.float32)


@functools.partial(jax.jit, static_argnames=("hidden",))
def _adversarial_buffer(key, received, *, hidden: int):
    """A bf16 ``[rows, hidden]`` buffer whose received rows' 32x32 blocks each take one of eight kinds.

    The other rows alternate NaN and +inf, which the quantizer must read as zero.
    """
    rows = received.shape[0]
    keys = jax.random.split(key, 10)
    block_shape = (-(-rows // _BLOCK), hidden // _BLOCK)

    def per_element(block_values):
        return jnp.repeat(jnp.repeat(block_values, _BLOCK, 0), _BLOCK, 1)[:rows]

    kind = per_element(jax.random.randint(keys[0], block_shape, 0, 8))
    block_exponent = per_element(jax.random.randint(keys[1], block_shape, -20, 21))
    shape = (rows, hidden)
    normal = jax.random.normal(keys[2], shape, jnp.float32)
    negative = jax.random.bernoulli(keys[3], 0.5, shape)
    sign = jnp.where(negative, -1.0, 1.0)
    row = jnp.arange(rows)[:, None]
    col = jnp.arange(hidden)[None, :]
    # One element of every block row and every block column, so each row block and token block
    # inside a 32x32 block holds one.
    diagonal = row % _BLOCK == col % _BLOCK
    block_scale = _pow2(block_exponent)
    # Values with one more mantissa bit than E4M3 at scale 1, halfway between two E4M3 numbers when
    # the bit is set, down into E4M3's subnormals.
    tie = (16 + jax.random.randint(keys[4], shape, 0, 16)) / 16 * _pow2(jax.random.randint(keys[5], shape, -12, 8))
    kinds = [
        # One magnitude per block.
        normal * block_scale,
        # 2^48 of range inside every row and token block, so most elements land in E4M3's subnormals
        # or flush to zero.
        normal * _pow2(block_exponent + jax.random.randint(keys[6], shape, -24, 25)),
        # Signed zeros: the scale clips to the smallest, 2^-126.
        sign * 0.0,
        # Amax exactly 448 * 2^k, where the scale must not round up.
        jnp.where(jax.random.bernoulli(keys[7], 0.25, shape) | diagonal, sign * 448.0, normal.clip(-3.9, 3.9) * 112.0)
        * block_scale,
        # Round-to-nearest-even ties at scale 2^k.
        jnp.where(diagonal, sign * 448.0, sign * tie) * block_scale,
        # Kind 5 is replaced by bf16 subnormals below.
        normal,
        # Tiny blocks, as the output cotangent of a mean-reduced loss without loss scaling (about 1e-9)
        # and far below, down to quotients under 2^-126, whose scale clips to the smallest.
        normal * _pow2(per_element(jax.random.randint(keys[8], block_shape, -126, -20))),
        # Up to the largest finite bf16.
        sign * jnp.where(diagonal, _BF16_MAX, jax.random.uniform(keys[9], shape, minval=0.5, maxval=1.0) * 3.38e38),
    ]
    x = kinds[0]
    for index, values in enumerate(kinds[1:], start=1):
        x = jnp.where(kind == index, values, x)
    x = x.astype(jnp.bfloat16)
    subnormal_bits = (negative.astype(jnp.uint16) << 15) | (jnp.abs(normal * 40).astype(jnp.uint16) % 127 + 1)
    x = jnp.where(kind == 5, jax.lax.bitcast_convert_type(subnormal_bits, jnp.bfloat16), x)
    unreceived = jnp.where(row % 2 == 0, jnp.nan, jnp.inf).astype(jnp.bfloat16)
    return jnp.where(received[:, None], x, unreceived)


@jax.jit
def _reference(x, received, block_perm):
    return dual_quantize_activation(jnp.where(received[:, None], x, 0), block_perm)


_kernel = jax.jit(dual_quantize_padded)
_rows_kernel = jax.jit(quantize_rows_padded)


def _assert_bitwise_equal(got, want, *, rows: int, rows_end: int):
    """Every output's bytes for the first ``rows_end`` of ``rows`` buffer rows agree.

    Each output holds the same number of bytes per buffer row, and the rows before the end come
    first in all four: the copies are row-major, and both scale layouts put those rows' tiles first.
    """
    assert len(got) == len(want), f"{len(got)} outputs, expected {len(want)}"
    for name, g, w in zip(_OUTPUTS[: len(want)], got, want, strict=True):
        assert (g.shape, g.dtype) == (w.shape, w.dtype), f"{name}: {g.dtype}{g.shape} vs {w.dtype}{w.shape}"
        prefix = w.size * rows_end // rows
        g_bytes = jax.lax.bitcast_convert_type(g, jnp.uint8).reshape(-1)[:prefix]
        w_bytes = jax.lax.bitcast_convert_type(w, jnp.uint8).reshape(-1)[:prefix]
        differ = g_bytes != w_bytes
        mismatches = int(jnp.count_nonzero(differ))
        if mismatches:
            first = np.argwhere(np.asarray(differ))[:8].ravel().tolist()
            pytest.fail(f"{name}: {mismatches} of {prefix} bytes differ, first at flat offsets {first}")


def _case(capacity: int, hidden: int, active_sizes: tuple[int, ...], seed: int):
    """The adversarial aligned receiver buffer, its layout, its received rows, and the token scales' tile order.

    The ragged backend gives ``capacity`` received rows room for every expert to start on a
    GROUP_PAD-row boundary, and the last expert's span takes the buffer's trailing rows, which the
    layout's last group stops short of.
    """
    rows = _aligned_receiver_rows(capacity, len(active_sizes), GROUP_PAD)
    active = jnp.asarray(active_sizes, jnp.int32)
    physical = _receiver_group_spans(active, receiver_rows=rows, alignment=GROUP_PAD)
    received = np.zeros(rows, bool)
    for start, size in zip(np.cumsum(physical) - np.asarray(physical), active_sizes, strict=True):
        received[start : start + size] = True
    layout = aligned_dispatch_layout(physical, active, rows=rows)
    block_perm = wgrad_block_perm(layout.padded_group_sizes, rows=hidden, total_tokens=layout.padded_rows)
    received = jnp.asarray(received)
    x = _adversarial_buffer(jax.random.key(seed), received, hidden=hidden)
    return x, layout, received, block_perm


def _check(capacity: int, hidden: int, active_sizes: tuple[int, ...], seed: int):
    x, layout, received, block_perm = _case(capacity, hidden, active_sizes, seed)
    _assert_bitwise_equal(
        _kernel(x, layout, block_perm),
        _reference(x, received, block_perm),
        rows=layout.padded_rows,
        rows_end=int(layout.group_ends[-1]),
    )


def _check_rows(capacity: int, hidden: int, active_sizes: tuple[int, ...], seed: int):
    x, layout, received, block_perm = _case(capacity, hidden, active_sizes, seed)
    q_rows, sfa, _q_tokens, _sf_wgrad = _reference(x, received, block_perm)
    _assert_bitwise_equal(
        _rows_kernel(x, layout), (q_rows, sfa), rows=layout.padded_rows, rows_end=int(layout.group_ends[-1])
    )


_SMALL_CASES = [
    pytest.param(1000, 256, (300, 0, 513), id="zero-token-expert-gaps-and-tail"),
    pytest.param(768, 128, (256, 256, 256), id="full-capacity-no-gaps"),
    pytest.param(1500, 384, (0, 1, 1200, 0), id="odd-width-empty-ends"),
    pytest.param(512, 512, (0, 0), id="no-received-rows"),
    pytest.param(4096, 3072, (1, 2500, 37, 1000), id="large-width-ragged"),
]


@pytest.mark.parametrize(("capacity", "hidden", "active_sizes"), _SMALL_CASES)
def test_dual_quantize_padded_matches_reference_bitwise(capacity, hidden, active_sizes):
    _requires_gpu()
    _check(capacity, hidden, active_sizes, seed=capacity + hidden)


@pytest.mark.parametrize(("capacity", "hidden", "active_sizes"), _SMALL_CASES)
def test_quantize_rows_padded_matches_reference_row_copy_bitwise(capacity, hidden, active_sizes):
    _requires_gpu()
    _check_rows(capacity, hidden, active_sizes, seed=capacity + hidden)


@pytest.mark.slow
@pytest.mark.timeout(600)
@pytest.mark.parametrize(
    "active_sizes",
    [
        pytest.param((182_000, 0, 117_500), id="skewed-zero-expert-tail"),
        pytest.param((100_779, 100_779, 100_778), id="balanced-full"),
    ],
)
def test_dual_quantize_padded_matches_reference_bitwise_at_large_chunk(active_sizes):
    _requires_gpu()
    _check(_LARGE_CAPACITY, _LARGE_HIDDEN, active_sizes, seed=sum(active_sizes))


@pytest.mark.slow
@pytest.mark.timeout(600)
def test_quantize_rows_padded_matches_reference_row_copy_bitwise_at_large_chunk():
    _requires_gpu()
    active_sizes = (182_000, 0, 117_500)  # skewed, an expert without rows, and a NaN/inf tail
    _check_rows(_LARGE_CAPACITY, _LARGE_HIDDEN, active_sizes, seed=sum(active_sizes))
