# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Node lgd revision 430 (t0096): the law head. Known answers on a toy matrix: after k steps the head's norm is exactly
r0 sqrt(rho_k) with rho from the closed-form recursion (sigma0 = the init RMS), its direction is AdamH's (the same
relative step on the sphere), and with the flag off the optimizer config is the AdamH head unchanged."""

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments.grug.fast_track.adamh import law_rho_step, scale_by_adamh, scale_by_adamh_law


def test_law_head_norm_follows_the_recursion_and_direction_is_adamh():
    key = jax.random.PRNGKey(0)
    w0 = 0.05 * jax.random.normal(key, (16, 32), jnp.float32)
    grads = [jax.random.normal(jax.random.PRNGKey(i + 1), w0.shape, jnp.float32) for i in range(6)]
    etas = [0.02, 0.03, 0.04, 0.04, 0.02, 0.01]
    decay = 0.05
    r0 = float(jnp.linalg.norm(w0))
    inv_s2 = w0.size / r0**2
    w_law, w_h = w0, w0
    st_law = scale_by_adamh_law(learning_rate=etas[0], decay=decay).init(w0)
    st_h = scale_by_adamh(learning_rate=etas[0]).init(w0)
    assert float(st_law.r0) == pytest.approx(r0, rel=1e-6)
    assert float(st_law.inv_sigma2) == pytest.approx(inv_s2, rel=1e-5)
    rho = 1.0
    for g, eta in zip(grads, etas):
        u_law, st_law = scale_by_adamh_law(learning_rate=eta, decay=decay).update(g, st_law, w_law)
        u_h, st_h = scale_by_adamh(learning_rate=eta).update(g, st_h, w_h)
        # direction comparison from the same starting point: one law step from w_h's position equals AdamH's direction
        w_law = w_law + u_law
        w_h = w_h + u_h
        rho = (1 - decay * eta) ** 2 * rho + eta**2 * inv_s2
        assert float(jnp.linalg.norm(w_law)) == pytest.approx(r0 * math.sqrt(rho), rel=1e-5)
        assert float(jnp.linalg.norm(w_h)) == pytest.approx(r0, rel=1e-5)
        assert float(st_law.rho) == pytest.approx(rho, rel=1e-5)
        # same Adam moments, so the unit directions agree
        cos = float(jnp.sum(w_law * w_h) / (jnp.linalg.norm(w_law) * jnp.linalg.norm(w_h)))
        assert cos == pytest.approx(1.0, abs=1e-5)
    assert rho > 1.0


def test_law_rho_step_plateau():
    # constant eta: the fixed point is eta^2 inv_s2 / (1 - (1 - d eta)^2) ~ eta / (2 d sigma0^2)
    eta, d, inv_s2 = 0.02, 0.05, 2000.0
    rho = 1.0
    for _ in range(10000):
        rho = float(law_rho_step(np.float64(rho), eta, d, inv_s2))
    fixed = eta**2 * inv_s2 / (1 - (1 - d * eta) ** 2)
    assert rho == pytest.approx(fixed, rel=1e-3)
    assert math.sqrt(rho) == pytest.approx(math.sqrt(eta / (2 * d)) * math.sqrt(inv_s2), rel=1e-2)


def test_law_head_flag_validation_and_default():
    from experiments.grug.fast_track.test_radial_muonh import _optimizer

    assert _optimizer().head_law_decay is None
    with pytest.raises(ValueError, match="head_law_decay"):
        _optimizer(head_law_decay=-1.0)
    with pytest.raises(ValueError, match="head_law_decay"):
        _optimizer(muonw=True, head_law_decay=0.05)
    assert _optimizer(radial_muonh="nonsi", head_law_decay=0.05).head_law_decay == 0.05
