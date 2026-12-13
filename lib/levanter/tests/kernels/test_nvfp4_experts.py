# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np
import pytest

from levanter.grug._moe.mxfp8.nvfp4 import backward_mxfp8, quantize_nvfp4
from levanter.grug._moe.mxfp8.quantize import dequantize_mxfp8
from levanter.utils.jax_utils import nvidia_compute_capability


def test_nvfp4_packing_and_activation_outer_scale():
    row = np.tile(np.array([0, 0.5, 1, 1.5, 2, 3, 4, -6], dtype=np.float32), 4)
    x = jnp.asarray(np.stack([row, row * 32, row * 0]))
    q = quantize_nvfp4(x, weights=False)
    np.testing.assert_array_equal(q.packed[0, :4], [0x10, 0x32, 0x54, 0xF6])
    np.testing.assert_array_equal(q.packed[1], q.packed[0])
    np.testing.assert_array_equal(q.reconstruct(), x)


def test_jitted_nvfp4_chooses_lower_error_stored_activation_blocks():
    # The oracle scores the actual FP4 and FP8 bit patterns on the host. In
    # particular, an XLA cast-widen rewrite must not change which scale wins.
    rng = np.random.default_rng(194)
    x = rng.normal(size=(8, 128)).astype(np.float32)
    outer = np.max(np.abs(x), axis=1, keepdims=True) / np.float32(6 * 256)
    blocks = (x / outer).reshape(8, 8, 16)
    amax = np.max(np.abs(blocks), axis=-1)
    candidates = []
    for endpoint in (4, 6):
        scale = np.minimum(amax / np.float32(endpoint), 448).astype(ml_dtypes.float8_e4m3fn).astype(np.float32)
        values = np.clip(blocks / scale[..., None], -6, 6).astype(ml_dtypes.float4_e2m1fn).astype(np.float32)
        candidates.append((values * scale[..., None], scale))
    (four, four_scales), (six, six_scales) = candidates
    use_four = np.sum((four - blocks) ** 2, axis=-1) < np.sum((six - blocks) ** 2, axis=-1)
    assert np.any(use_four) and np.any(~use_four)
    result = jax.jit(lambda a: quantize_nvfp4(a, weights=False))(x)
    np.testing.assert_array_equal(result.scales.astype(jnp.float32), np.where(use_four, four_scales, six_scales))
    expected = np.where(use_four[..., None], four, six).reshape(x.shape) * outer
    np.testing.assert_allclose(result.reconstruct(), expected, rtol=2e-7, atol=0)


def test_mxfp8_transpose_preserves_nvfp4_forward_operand_in_expectation():
    x = jax.random.normal(jax.random.key(3), (1, 32, 64))
    q = quantize_nvfp4(x, weights=True)
    expected = q.reconstruct().swapaxes(-1, -2)
    keys = jax.random.split(jax.random.key(4), 512)
    samples = jax.jit(jax.vmap(lambda key: dequantize_mxfp8(*backward_mxfp8(q, key))))(keys)
    mean_error = jnp.linalg.norm(samples.mean(axis=0) - expected) / jnp.linalg.norm(expected)
    assert float(mean_error) < 0.004
    assert not np.array_equal(samples[0], samples[1])


@pytest.fixture
def sm100():
    capability = nvidia_compute_capability()
    if capability != 10.0:
        pytest.skip("requires SM100")


def test_nvfp4_grouped_gemm_restores_each_row_and_expert_scale(sm100):
    from levanter.grug._moe.mxfp8.adapter import nvfp4_grouped_gemm  # noqa: PLC0415 (CUDA extra)

    token_key, weight_key = jax.random.split(jax.random.key(78))
    x = jax.random.normal(token_key, (512, 256))
    x *= jnp.where(jnp.arange(512) % 2, 64.0, 0.25)[:, None]
    w = jax.random.normal(weight_key, (2, 128, 256)) * jnp.array([0.125, 4.0])[:, None, None]
    a, b = quantize_nvfp4(x, weights=False), quantize_nvfp4(w, weights=True)
    actual = jax.jit(nvfp4_grouped_gemm)(a, b, jnp.array([256, 512]))
    expected = np.asarray(a.reconstruct()).reshape(2, 256, 256) @ np.asarray(b.reconstruct()).swapaxes(-1, -2)
    # A single BF16 output rounding has relative error below 2^-8. Check
    # each row independently so the high-amplitude rows cannot hide a swap.
    delta = np.asarray(actual, dtype=np.float32).reshape(expected.shape) - expected
    relative = np.linalg.norm(delta, axis=-1) / np.linalg.norm(expected, axis=-1)
    assert float(relative.max()) < 0.004


def test_nvfp4_grouped_forward_and_backward_with_empty_expert(sm100):
    from levanter.grug._moe.mxfp8.nvfp4_expert import _Nvfp4ExpertMlp  # noqa: PLC0415 (CUDA extra)

    keys = jax.random.split(jax.random.key(25), 4)
    tokens = jax.random.normal(keys[0], (512, 256)).astype(jnp.bfloat16)
    w13 = (jax.random.normal(keys[1], (3, 256, 512)) / 16).astype(jnp.bfloat16)
    w2 = (jax.random.normal(keys[2], (3, 256, 256)) / 16).astype(jnp.bfloat16)
    ct = jax.random.normal(keys[3], tokens.shape).astype(jnp.bfloat16)
    valid = (jnp.arange(512) < 97) | (jnp.arange(512) == 256)
    active = jnp.array([97, 0, 1])
    spans = jnp.array([256, 0, 256])
    mlp = _Nvfp4ExpertMlp()

    @jax.jit
    def step(x, w13, w2, cotangent, spans, active, rounding_key):
        out, res = mlp.forward(x, w13, w2, spans, active)
        dx, du, dd, _ = mlp.backward(res, cotangent, rounding_key=rounding_key)
        return out, dx, du, dd

    def run(fill):
        # Keep the model weights and receiver buffers dynamic, as in a training step.
        x = jnp.where(valid[:, None], tokens, fill)
        cotangent = jnp.where(valid[:, None], ct, fill)
        return step(x, w13, w2, cotangent, spans, active, keys[0])

    out, dx, du, dd = run(jnp.nan)
    for a, b in zip((out, dx, du, dd), run(0.0), strict=True):
        np.testing.assert_array_equal(a, b)
        assert np.isfinite(np.asarray(a, dtype=np.float32)).all()
    np.testing.assert_array_equal(du[1], 0)
    np.testing.assert_array_equal(dd[1], 0)
    np.testing.assert_array_equal(out[~valid], 0)
    np.testing.assert_array_equal(dx[~valid], 0)

    def mm(left, right):
        return jnp.matmul(left, right, precision=jax.lax.Precision.HIGHEST)

    for expert, sl in [(0, slice(0, 97)), (2, slice(256, 257))]:
        # The reference differentiates the dequantized forward operands through the SwiGLU nonlinearity.
        a, b = (quantize_nvfp4(w.swapaxes(-1, -2), weights=True).reconstruct()[expert].T for w in (w13, w2))
        x = quantize_nvfp4(tokens[sl], weights=False).reconstruct()
        gate, up = jnp.split(mm(x, a).astype(jnp.bfloat16).astype(jnp.float32), 2, axis=-1)
        sig = jax.nn.sigmoid(gate)
        h = quantize_nvfp4(gate * sig * up, weights=False).reconstruct()
        dy = ct[sl].astype(jnp.float32)
        dh = mm(dy, b.T)
        dc = jnp.concatenate((dh * up * sig * (1 + gate * (1 - sig)), dh * gate * sig), axis=-1)
        for name, actual, expected, bound in [
            ("forward", out[sl], mm(h, b), 0.012),
            ("dx", dx[sl], mm(dc, a.T), 0.12),
            ("dw13", du[expert], mm(x.T, dc), 0.12),
            ("dw2", dd[expert], mm(h.T, dy), 0.12),
        ]:
            relative = jnp.linalg.norm(actual.astype(jnp.float32) - expected) / jnp.linalg.norm(expected)
            assert float(relative) < bound, f"expert {expert} {name} relative error: {float(relative)}"
