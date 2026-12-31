# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

"""Byte checks for MXFP8 stochastic reorientation and its SM100 consumers."""

import importlib

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from levanter.grug.mxfp8 import MX_BLOCK, mx_pack_rows, mx_quantize_cols, mx_quantize_rows
from levanter.grug.mxfp8_sr import _round_block, _words, reorient

_SEED = 0xC001BEEF


def _payload(raw):
    return jax.lax.bitcast_convert_type(jnp.asarray(raw, jnp.uint8), jnp.float8_e4m3fn)


def _exact(actual, expected):
    a, b = np.asarray(actual), np.asarray(expected)
    assert a.dtype == b.dtype and a.shape == b.shape
    np.testing.assert_array_equal(a.view(np.uint8), b.view(np.uint8))


def _codebook_reference(raw, scales, words, weight):
    # All finite E4M3FN values times any supported scale fit exactly in float64,
    # including the smallest subnormal and the largest 254 exponent.
    grid = np.arange(127, dtype=np.uint8).view(np.dtype(jnp.float8_e4m3fn)).astype(np.float64)
    axis = -1 if weight else -2
    old = np.repeat(scales, 32, axis=-2 if weight else -1)
    value = np.ldexp(grid[raw & 127], old.astype(np.int32) - 127)
    m, n = raw.shape[-2:]
    shape = (*raw.shape[:-2], m, n // 32, 32) if weight else (*raw.shape[:-2], m // 32, 32, n)
    high = value.reshape(shape).max(axis=axis)
    levels = np.ldexp(grid[-1], np.arange(1, 255) - 127)
    new = np.where(high == 0, 127, np.searchsorted(levels, high) + 1)
    scaled = np.ldexp(value, 127 - np.repeat(new, 32, axis=axis))
    upper = np.searchsorted(grid, scaled).clip(min=1)
    lower = upper - 1
    probability = (scaled - grid[lower]) / (grid[upper] - grid[lower])
    code = lower + (words < np.floor(probability * 2**32))
    return code.astype(np.uint8) | (raw & 128), new.astype(np.uint8)


@pytest.mark.parametrize("weight", [False, True])
def test_reorient_codebook(weight):
    raw = np.tile(np.arange(256, dtype=np.uint8), (256, 1))
    raw[:, 127::128] = 128
    scales = np.broadcast_to(np.arange(256).clip(1, 254)[:, None], (256, 8)).astype(np.uint8)
    if weight:
        raw, scales = raw.T, scales.T
    seed = jnp.uint32(_SEED)
    words = _words(jnp.arange(raw.size, dtype=jnp.uint32), seed)
    np.testing.assert_array_equal(words[:4], [3410620792, 1304708881, 1122381659, 1336709123])
    expected = _codebook_reference(raw, scales, np.asarray(words).reshape(raw.shape), weight)
    run = jax.jit(lambda v, s, k: reorient(v, s, k, weight=weight))
    v, s = run(_payload(raw), jnp.asarray(scales), seed)
    np.testing.assert_array_equal(np.asarray(v).view(np.uint8), expected[0])
    _exact(s, expected[1])


def test_reorient_rounding_thresholds():
    # 448 in the first row pins the new exponent. The low rows land in
    # the subnormal range. Compare both sides of the strict cutoff.
    for distance in (3, 4, 32, 33, 34, 35, 36):
        sig = 11
        cutoff = ((sig % (1 << distance)) << 32) >> distance
        bits = jnp.array([max(cutoff - 1, 0), cutoff, 0xFFFFFFFF], jnp.uint32)
        draws = jnp.stack([bits, bits])
        old = jnp.array([[127], [127 - distance]], jnp.uint8)
        raw = jnp.array([[126], [128 + sig]], jnp.uint8)
        value, scale = _round_block(raw, old, draws, 0)
        np.testing.assert_array_equal(scale, [[127]])
        np.testing.assert_array_equal(value[1], 128 + (sig >> distance) + (np.asarray(bits) < cutoff))


def test_reorient_ragged_and_empty():
    rng = np.random.default_rng(42)
    x = jnp.asarray(rng.normal(size=(69, 96)), jnp.bfloat16)
    v, s = mx_quantize_rows(x)
    blocks = jnp.array([0, 1, 1, 33, 64, 69], jnp.int32), jnp.array([1, 0, 32, 31, 2, 0], jnp.int32)
    seed = jnp.uint32(_SEED)
    out, scale = reorient(v, s, seed, blocks=blocks)
    words = np.asarray(_words(jnp.arange(x.size, dtype=jnp.uint32), seed)).reshape(x.shape)
    for i, (start, count) in enumerate(zip(*map(np.asarray, blocks), strict=True)):
        take = slice(start, start + count)
        pad = ((0, 32 - count), (0, 0))
        expected, exp = _codebook_reference(
            np.pad(np.asarray(v[take]).view(np.uint8), pad),
            np.pad(np.asarray(s[take]), pad, constant_values=127),
            np.pad(words[take], pad),
            False,
        )
        np.testing.assert_array_equal(np.asarray(out[take]).view(np.uint8), expected[:count])
        _exact(scale[i], exp[0])


def test_reorient_uses_quantized_source():
    # 450 and 448 have different BF16 encodings and identical quantized
    # values in this column. Only the saved 448 may choose the new scale.
    x = jnp.zeros((32, 32), jnp.bfloat16).at[:, 0].set(450).at[:, 1].set(-0.0)
    v, s = mx_quantize_rows(x)
    y, e = reorient(v, s, jnp.uint32(_SEED))
    assert int(s[0, 0]) == 128 and int(e[0, 0]) == 127
    assert int(mx_quantize_cols(x)[1][0, 0]) == 128
    np.testing.assert_array_equal(np.asarray(y[:, 1]).view(np.uint8), 128)
    np.testing.assert_array_equal(np.asarray(y[:, 0]).view(np.uint8), 126)


def test_reorient_backend_selection(monkeypatch):
    monkeypatch.setattr("levanter.grug.mxfp8_sr._supports_triton", lambda: False)
    values, scales = mx_quantize_rows(jnp.ones((32, 32), jnp.bfloat16))
    args = values, scales, jnp.uint32(_SEED)
    expected = reorient(*args, implementation="jax")
    with pytest.warns(UserWarning, match="trying jax"):
        got = reorient(*args, implementation=("triton", "jax"))
    for a, b in zip(got, expected, strict=True):
        _exact(a, b)
    with pytest.raises(ValueError, match="SM100"):
        reorient(*args, implementation="triton")
    with pytest.raises(ValueError, match="expected one or more"):
        reorient(*args, implementation=())
    with pytest.raises(ValueError, match="scales"):
        reorient(values, scales.T, args[-1])
    with pytest.raises(ValueError, match="uint32"):
        reorient(values, scales, jnp.int32(1))
    monkeypatch.setattr("levanter.grug.mxfp8_sr._supports_triton", lambda: True)
    _exact(reorient(*args, implementation=("jax", "triton"))[0], expected[0])


def _sm100_modules():
    if jax.default_backend() != "gpu" or float(jax.devices()[0].compute_capability) < 10:
        pytest.skip("QuACK MXFP8 kernels require SM100")
    pytest.importorskip("quack")
    return importlib.import_module("levanter.grug._moe.quack_mxfp8"), importlib.import_module(
        "levanter.grug._moe.quack_mxfp8_sr"
    )


@pytest.mark.parametrize("weight", [False, True])
def test_quantize_pair_finite_bf16(weight):
    _, sr = _sm100_modules()
    # Every finite BF16 value sets the maximum of a block. This includes
    # both signs of zero, all subnormals and every power-of-two boundary.
    raw = np.arange(1 << 16, dtype=np.uint16)
    values = raw[(raw & 0x7F80) != 0x7F80].view(np.dtype(jnp.bfloat16))
    x = np.broadcast_to(values[:, None], (len(values), MX_BLOCK))
    x = jnp.asarray(x.T if weight else x)
    seed = jnp.uint32(_SEED)

    def reference(a, key):
        forward = mx_quantize_cols(a) if weight else mx_quantize_rows(a)
        return forward, reorient(*forward, key, weight=weight, implementation="jax")

    expected = jax.jit(reference)(x, seed)
    actual = jax.jit(lambda a, key: sr.quantize_pair(a, key, weight=weight))(x, seed)
    for result, target in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
        _exact(result, target)


@pytest.mark.parametrize("weight_dtype", [jnp.bfloat16, jnp.float32])
def test_linear_sr_uses_forward_operands(weight_dtype):
    mx, sr = _sm100_modules()
    rng = np.random.default_rng(815)
    x = jnp.asarray(rng.normal(size=(2, 128, 256)), jnp.bfloat16)
    w = jnp.asarray(rng.normal(0, 1 / 16, (256, 384)), weight_dtype)
    g = jnp.asarray(rng.normal(size=(2, 128, 384)), jnp.bfloat16)
    seed = jnp.uint32(_SEED)

    def actual(a, b, dy, key):
        y, back = jax.vjp(lambda z, t: sr.mx_linear_sr(z, t, key, key + 1), a, b)
        return y, *back(dy)

    def expected(a, b, dy, key):
        a = a.reshape(-1, 256)
        gr, gc = mx.quantize_rows_cols(dy.reshape(-1, 384))
        wt = reorient(*mx_quantize_cols(b), key + 1, weight=True, implementation="jax")
        xt = reorient(*mx_quantize_rows(a), key, implementation="jax")
        y = mx.mxfp8_matmul(a, *mx_quantize_cols(b))
        dx = mx.mxfp8_matmul_dgrad(gr, *wt)
        dw = mx._wgrad_from_cols(xt, gc)
        return y.reshape(g.shape), dx.reshape(x.shape), dw.astype(b.dtype)

    mesh = jax.make_mesh((1,), ("data",), axis_types=(jax.sharding.AxisType.Explicit,))
    with jax.set_mesh(mesh):
        reference = jax.jit(expected)(x, w, g, seed)
        result = jax.jit(actual)(x, w, g, seed)
    for a, b in zip(result, reference, strict=True):
        _exact(a, b)


@pytest.mark.parametrize("packed", [False, True])
def test_grouped_sr_uses_saved_epilogue(packed):
    mx, sr = _sm100_modules()
    rng = np.random.default_rng(815)
    rows, k, n = 384, 256, 384
    active = 356
    cu = jnp.array([0, 97, 97, active], jnp.int32)
    x = jnp.asarray(rng.normal(size=(rows, k)), jnp.bfloat16)
    up = jnp.asarray(rng.normal(0, k**-0.5, (3, k, n)), jnp.bfloat16)
    down = jnp.asarray(rng.normal(0, n**-0.5, (3, n, k)), jnp.bfloat16)
    g = jnp.asarray(rng.normal(size=x.shape), jnp.bfloat16)
    seed = jnp.uint32(_SEED)

    def run(x, up, down, g, cu, key):
        arg = mx_pack_rows(x) if packed else x
        y, saved = sr.relu2_expert_mlp_sr_fwd(arg, up, down, cu, key, key + 2)
        dx, dot, args = sr.relu2_expert_mlp_sr_backward_parts(saved, g)
        dw = mx.expert_mlp_mxfp8_token_wgrads(*args, out_dtype=g.dtype)
        return y[:active], dx[:active], dot[:active], *dw

    def reference(x, up, down, g, cu, key):
        blocks = mx.token_scale_blocks(cu, rows)
        xv, xe = mx_quantize_rows(x)
        pre, post, ps = mx.mxfp8_relu2_grouped_gemm(
            xv, mx.padded_scale_rows(xe, cu), *mx.mx_weights(up, "n"), cu, b_major="n"
        )
        y = mx.mxfp8_grouped_gemm(post, ps, *mx.mx_weights(down, "n"), cu, b_major="n")
        xt = reorient(xv, xe, key, blocks=blocks, implementation="jax")
        pe = mx.unpadded_scale_rows(ps, cu, rows, n // 32)
        pt = reorient(post, pe, key + 1, blocks=blocks, implementation="jax")

        def dgrad_weight(w, seed):
            v, e = reorient(*mx_quantize_cols(w), seed, weight=True, implementation="jax")
            return v, mx.blocked_scales(e)

        (gv, ge), gt = mx.quantize_rows_and_row_blocks(g, *blocks)
        _, dv, ds, dot = mx.mxfp8_drelu2_grouped_gemm(
            gv, mx.padded_scale_rows(ge, cu), *dgrad_weight(down, key + 2), pre, cu
        )
        dx = mx.mxfp8_grouped_gemm(dv, ds, *dgrad_weight(up, key + 3), cu, b_major="k")
        de = mx.unpadded_scale_rows(ds, cu, rows, n // 32)
        dt = mx.requantize_row_blocks(dv, de, *blocks)
        dw = mx.expert_mlp_mxfp8_token_wgrads(xt, dt, pt, gt, cu, out_dtype=g.dtype)
        return y[:active], dx[:active], dot[:active], *dw

    args = x, up, down, g, cu, seed
    for a, b in zip(jax.jit(run)(*args), jax.jit(reference)(*args), strict=True):
        _exact(a, b)
