# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""fast_track ``muonh_air_control_matched`` (with ``muonh_air``): the AIR matrix path ends at the late-annealed
control's last LR and sums to 1.05 x that control, and the softcapped log-radius keeps the MuonH schedule."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments.grug.fast_track.optimizer import (
    AIR_ALPHA_FRAC,
    AIR_CUMULATIVE_MULT,
    LATE_ANNEAL_FRAC,
    GrugMoeMuonHConfig,
    _control_matched_air_matrix_lr,
    _power_decay_schedule,
    scale_with_grug_muonh_radial,
)

_D, _V = 8, 16
_SHAPES = {
    "token_embed": (_V, _D),
    "output_proj": (_D, _V),
    "stacked_blocks": {"stacked": {"attn": {"w_q": (2, _D, _D), "w_o": (2, _D, _D)}, "norm": {"weight": (2, _D)}}},
}
_W_O = ("stacked_blocks", "stacked", "attn", "w_o")


def _params(seed=0):
    leaves, treedef = jax.tree.flatten(_SHAPES, is_leaf=lambda x: isinstance(x, tuple))
    keys = jax.random.split(jax.random.key(seed), len(leaves))
    return jax.tree.unflatten(treedef, [jax.random.normal(k, s) for k, s in zip(keys, leaves, strict=True)])


def _leaf(tree, path):
    for key in path:
        tree = tree[key]
    return np.asarray(tree)


def test_path_ends_at_the_control_and_sums_to_5pct_more():
    num_train_steps, peak_lr, floor = 20023, 0.0135, 0.05
    warmup = int(0.01 * num_train_steps)
    late_anneal_start = round(LATE_ANNEAL_FRAC * num_train_steps)
    recipe = _power_decay_schedule(peak_lr, floor * peak_lr, warmup, num_train_steps, 0.7)
    schedule, peak = _control_matched_air_matrix_lr(recipe, num_train_steps, warmup, late_anneal_start, AIR_ALPHA_FRAC)
    got = np.asarray(jax.vmap(schedule)(jnp.arange(num_train_steps)), np.float64)
    base = np.asarray(jax.vmap(recipe)(jnp.arange(num_train_steps)), np.float64)
    control = np.where(np.arange(num_train_steps) >= late_anneal_start, base * base / base[late_anneal_start], base)

    assert np.sum(got) == pytest.approx(AIR_CUMULATIVE_MULT * np.sum(control), rel=1e-5)
    np.testing.assert_allclose(got[:warmup], control[:warmup], rtol=1e-6)
    assert got[warmup] == pytest.approx(peak, rel=1e-6)
    # The d1280 numbers the idea states: peak 1.45 and terminal 0.013 of the recipe's matrix peak.
    assert peak / peak_lr == pytest.approx(1.45, abs=0.01)
    assert got[-1] == pytest.approx(control[-1], rel=1e-4)
    assert got[-1] / peak_lr == pytest.approx(0.013, abs=0.001)
    assert np.all(np.diff(got[warmup:]) < 0)


def test_sphere_follows_the_path_and_radius_keeps_the_muonh_schedule():
    num_train_steps, step = 40, 33
    on = GrugMoeMuonHConfig(
        learning_rate=0.1,
        warmup=0.0,
        muonh_radial_softcap=2.0,
        muonh_air=True,
        embed_lr_mult=4.0,
        muonh_air_control_matched=True,
    )
    params, grads = _params(1), _params(2)
    path, _ = _control_matched_air_matrix_lr(
        on.lr_scheduler(num_train_steps),
        num_train_steps,
        0,
        round(LATE_ANNEAL_FRAC * num_train_steps),
        AIR_ALPHA_FRAC,
    )
    matrix_lr, radius_lr = float(path(step)), float(on.lr_scheduler(num_train_steps)(step))
    assert matrix_lr != pytest.approx(radius_lr, rel=0.05)

    def last_update(optimizer, params, grads):
        state = optimizer.init(params)
        zeros = jax.tree.map(jnp.zeros_like, params)
        for _ in range(step):
            _, state = optimizer.update(zeros, state, params)
        updates, _ = optimizer.update(grads, state, params)
        return updates

    def radial_at(sphere, radius):
        return scale_with_grug_muonh_radial(
            momentum=on.momentum,
            nesterov=on.nesterov,
            steps=on.backend_steps,
            muon_eps=on.muon_epsilon,
            learning_rate=sphere,
            radius_learning_rate=radius,
            coefficient_type=on.coefficient_type,
            pre_norm=on.muon_pre_norm,
            softcap=on.muonh_radial_softcap,
            b1=on.beta1,
            b2=on.beta2,
            eps=on.epsilon,
        )

    got = last_update(on.build(num_train_steps=num_train_steps), params, grads)
    # w_o is a softcapped radial matrix (w_q, being a query projection, keeps the plain sphere).
    attn, attn_grads = params["stacked_blocks"]["stacked"]["attn"], grads["stacked_blocks"]["stacked"]["attn"]
    want = last_update(radial_at(matrix_lr, radius_lr), attn["w_o"], attn_grads["w_o"])
    radius_on_path = last_update(radial_at(matrix_lr, matrix_lr), attn["w_o"], attn_grads["w_o"])
    np.testing.assert_allclose(_leaf(got, _W_O), np.asarray(want), rtol=1e-4, atol=1e-6)
    assert not np.allclose(np.asarray(want), np.asarray(radius_on_path), rtol=1e-3, atol=1e-6)


def test_needs_muonh_air():
    with pytest.raises(ValueError, match="muonh_air_control_matched"):
        GrugMoeMuonHConfig(muonh_radial_softcap=2.0, muonh_air_control_matched=True)
