# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from levanter.kernels.pallas.rms_norm import batch_invariant_rms_norm, batch_invariant_rms_norm_reference


_EPS = 1e-5


def _independent_reference(x, weight, eps):
    x32 = x.astype(jnp.float32)
    return (
        x32 * jax.lax.rsqrt(jnp.mean(jnp.square(x32), axis=-1, keepdims=True) + eps) * weight.astype(jnp.float32)
    ).astype(x.dtype)


def _bits(value):
    host = np.asarray(value)
    return host.view(np.uint16 if host.dtype.itemsize == 2 else np.uint32)


@pytest.mark.parametrize("hidden", [128, 2560, 4096])
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.bfloat16])
def test_batch_invariant_rms_norm_is_bitwise_row_invariant(hidden, dtype):
    key_x, key_w = jax.random.split(jax.random.key(hidden))
    x = jax.random.normal(key_x, (1025, hidden), dtype=dtype)
    weight = jax.random.normal(key_w, (hidden,), dtype=dtype)

    def apply(x, weight):
        return batch_invariant_rms_norm(x, weight, _EPS, implementation="reference")

    compiled = jax.jit(apply)
    full = compiled(x, weight)
    if dtype == jnp.float32:
        np.testing.assert_allclose(
            np.asarray(full), np.asarray(_independent_reference(x, weight, _EPS)), rtol=1e-5, atol=1e-5
        )
    for start, rows in ((0, 1), (128, 127), (384, 129), (511, 513)):
        output = compiled(x[start : start + rows], weight)
        np.testing.assert_array_equal(_bits(output), _bits(full[start : start + rows]))


@pytest.mark.parametrize("shape", [(4, 128, 128), (32, 1, 256), (4, 128, 2560)])
def test_batch_invariant_rms_norm_leading_layout_and_jitted_vjp_primal_match(shape):
    key_x, key_w = jax.random.split(jax.random.key(sum(shape)))
    x = jax.random.normal(key_x, shape, dtype=jnp.float32)
    weight = jax.random.normal(key_w, (shape[-1],), dtype=jnp.float32)
    plain = jax.jit(lambda value: batch_invariant_rms_norm(value, weight, _EPS, implementation="reference"))(x)
    differentiated = jax.jit(
        lambda value: jax.vjp(
            lambda inner: batch_invariant_rms_norm(inner, weight, _EPS, implementation="reference"), value
        )[0]
    )(x)
    np.testing.assert_array_equal(np.asarray(plain), np.asarray(differentiated))


def test_batch_invariant_rms_norm_matches_independent_reference_and_fixed_schedule_gradient():
    key_x, key_w = jax.random.split(jax.random.key(17))
    x = jax.random.normal(key_x, (3, 128), dtype=jnp.float32)
    weight = jax.random.normal(key_w, (128,), dtype=jnp.float32)
    actual = batch_invariant_rms_norm(x, weight, _EPS, implementation="reference")
    expected = _independent_reference(x, weight, _EPS)
    np.testing.assert_array_equal(np.asarray(actual), np.asarray(expected))

    def actual_loss(value, scale):
        return jnp.sum(batch_invariant_rms_norm(value, scale, _EPS, implementation="reference") ** 2)

    def expected_loss(value, scale):
        return jnp.sum(_independent_reference(value, scale, _EPS) ** 2)

    def fixed_reference_loss(value, scale):
        return jnp.sum(batch_invariant_rms_norm_reference(value, scale, eps=_EPS) ** 2)

    np.testing.assert_allclose(
        np.asarray(actual_loss(x, weight)), np.asarray(expected_loss(x, weight)), rtol=1e-5, atol=1e-5
    )
    actual_grad = jax.grad(actual_loss, argnums=(0, 1))(x, weight)
    expected_grad = jax.grad(fixed_reference_loss, argnums=(0, 1))(x, weight)
    for actual_component, expected_component in zip(actual_grad, expected_grad, strict=True):
        np.testing.assert_allclose(np.asarray(actual_component), np.asarray(expected_component), rtol=1e-5, atol=1e-5)


def test_batch_invariant_rms_norm_public_pallas_backend_is_explicitly_tpu_only():
    x = jnp.ones((1, 128), dtype=jnp.float32)
    weight = jnp.ones((128,), dtype=jnp.float32)
    if jax.default_backend() == "tpu":
        pytest.skip("CPU-only contract check is not applicable on TPU.")
    with pytest.raises(NotImplementedError, match="requires a TPU backend"):
        batch_invariant_rms_norm(x, weight, _EPS, implementation="pallas_tpu")
