# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""fast_track ``muonc_anneal_air_alpha_frac``: under ``muonc_anneal_air`` the AIR decay's ``alpha`` is the given
fraction of the post-warmup steps (same summed LR, same end point), and the matrix decay ``lambda_t`` is capped at
``MUONC_AIR_ALPHA_DECAY_CAP``."""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments.grug.fast_track.optimizer import (
    AIR_ALPHA_FRAC,
    AIR_CUMULATIVE_MULT,
    LATE_ANNEAL_FRAC,
    MUONC_AIR_ALPHA_DECAY_CAP,
    GrugMoeMuonHConfig,
    _control_matched_air_matrix_lr,
    _power_decay_schedule,
)

_D, _V = 8, 16
_SHAPES = {
    "token_embed": (_V, _D),
    "output_proj": (_D, _V),
    "stacked_blocks": {
        "stacked": {
            "attn": {"w_q": (2, _D, _D), "w_o": (2, _D, _D)},
            "mlp": {"router": (2, _D, 4), "w_up": (2, 4, _D, _D)},
            "norm": {"weight": (2, _D)},
        }
    },
}
_W_Q = ("stacked_blocks", "stacked", "attn", "w_q")
_MUONC = {
    "muonc_anneal_decay": 1.0,
    "muonc_anneal_adamc": 12.5,
    "adamc_adam_decay": 0.3,
    "muonc_anneal_decay_floor_frac": 0.05,
    "muonc_anneal_air": True,
}


def _params(seed=0):
    leaves, treedef = jax.tree.flatten(_SHAPES, is_leaf=lambda x: isinstance(x, tuple))
    keys = jax.random.split(jax.random.key(seed), len(leaves))
    return jax.tree.unflatten(treedef, [jax.random.normal(k, s) for k, s in zip(keys, leaves, strict=True)])


def _leaf(tree, path):
    for key in path:
        tree = tree[key]
    return np.asarray(tree)


def test_faster_path_keeps_the_sum_and_the_end():
    num_train_steps, peak_lr, floor = 3030, 0.01, 0.05
    warmup = int(0.01 * num_train_steps)
    late = round(LATE_ANNEAL_FRAC * num_train_steps)
    recipe = _power_decay_schedule(peak_lr, floor * peak_lr, warmup, num_train_steps, 0.7)
    base = np.asarray(jax.vmap(recipe)(jnp.arange(num_train_steps)), np.float64)
    control = np.where(np.arange(num_train_steps) >= late, base * base / base[late], base)

    fast, fast_peak = _control_matched_air_matrix_lr(recipe, num_train_steps, warmup, late, 0.125)
    _, slow_peak = _control_matched_air_matrix_lr(recipe, num_train_steps, warmup, late, AIR_ALPHA_FRAC)
    got = np.asarray(jax.vmap(fast)(jnp.arange(num_train_steps)), np.float64)

    assert np.sum(got) == pytest.approx(AIR_CUMULATIVE_MULT * np.sum(control), rel=1e-5)
    assert got[-1] == pytest.approx(control[-1], rel=1e-4)
    assert fast_peak > slow_peak


def test_early_matrix_step_takes_the_capped_decay():
    num_train_steps, step, lr_max = 40, 2, 0.1
    on = GrugMoeMuonHConfig(learning_rate=lr_max, warmup=0.0, muonc_anneal_air_alpha_frac=0.125, **_MUONC)
    slow = dataclasses.replace(on, muonc_anneal_air_alpha_frac=0.0)
    params, grads = _params(1), _params(2)
    path, _ = _control_matched_air_matrix_lr(
        on.lr_scheduler(num_train_steps), num_train_steps, 0, round(LATE_ANNEAL_FRAC * num_train_steps), 0.125
    )
    air_lr = float(path(step))
    f = _MUONC["muonc_anneal_decay_floor_frac"]
    assert _MUONC["muonc_anneal_decay"] * ((1 - f) * air_lr / lr_max + f) > MUONC_AIR_ALPHA_DECAY_CAP

    def update_at(config):
        optimizer = config.build(num_train_steps=num_train_steps)
        state = optimizer.init(params)
        zeros = jax.tree.map(jnp.zeros_like, params)
        for _ in range(step):
            _, state = optimizer.update(zeros, state, params)
        updates, _ = optimizer.update(grads, state, params)
        return updates

    # A constant schedule at the AIR LR with lambda fixed at the cap gives the capped run's matrix update.
    constant = dataclasses.replace(
        slow,
        learning_rate=air_lr,
        lr_schedule="constant",
        muonc_anneal_air=False,
        muonc_anneal_decay=MUONC_AIR_ALPHA_DECAY_CAP,
        muonc_anneal_decay_floor_frac=0.0,
    )
    np.testing.assert_allclose(_leaf(update_at(on), _W_Q), _leaf(update_at(constant), _W_Q), rtol=1e-4, atol=1e-6)
    assert not np.allclose(_leaf(update_at(on), _W_Q), _leaf(update_at(slow), _W_Q), rtol=1e-3, atol=1e-6)


def test_needs_muonc_anneal_air():
    with pytest.raises(ValueError, match="muonc_anneal_air_alpha_frac"):
        GrugMoeMuonHConfig(muonc_anneal_decay=0.2, muonc_anneal_air_alpha_frac=0.125)
