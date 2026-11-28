# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""fast_track ``muonc_anneal_embed_row_adamh_exp_floor``: the token_embed exponential LR decays to this floor
(``adam_lr (f + (1 - f) exp(-u / tau))`` with ``f`` this value) in place of ``EMBED_EXP_LR_FLOOR``."""

import jax
import numpy as np

from experiments.grug.fast_track.optimizer import GrugMoeMuonHConfig

_TAU = 0.133
_FLOOR = 0.15
_NUM_TRAIN_STEPS = 20
_WARMUP = 0.1
_D, _V = 8, 16
_SHAPES = {
    "token_embed": (_V, _D),
    "stacked_blocks": {"stacked": {"attn": {"w_o": (2, _D, _D)}, "mlp": {"router": (2, _D, 4)}}},
    "output_proj": (_D, _V),
}


def _config(floor: float):
    return GrugMoeMuonHConfig(
        learning_rate=0.1,
        adam_lr=0.01,
        warmup=_WARMUP,
        muonc_anneal_decay=0.2,
        muonc_anneal_adamc=12.5,
        adamc_adam_decay=0.3,
        muonc_anneal_embed_row_adamh=True,
        muonc_anneal_embed_row_adamh_exp_tau=_TAU,
        muonc_anneal_embed_row_adamh_exp_floor=floor,
    )


def _random_tree(key):
    leaves, treedef = jax.tree.flatten(_SHAPES, is_leaf=lambda x: isinstance(x, tuple))
    keys = jax.random.split(key, len(leaves))
    return jax.tree.unflatten(treedef, [jax.random.normal(k, s) for k, s in zip(keys, leaves, strict=True)])


def _expected_embed_lr(config, step: int) -> float:
    warmup_steps = round(_WARMUP * _NUM_TRAIN_STEPS)
    if step < warmup_steps:
        return float(config.lr_scheduler(_NUM_TRAIN_STEPS, override_lr=config.adam_lr)(step))
    u = (step - warmup_steps) / (_NUM_TRAIN_STEPS - warmup_steps)
    return config.adam_lr * (_FLOOR + (1 - _FLOOR) * np.exp(-u / _TAU))


def test_token_embed_rows_turn_at_the_raised_floor_lr():
    config = _config(_FLOOR)
    optimizer = config.build(num_train_steps=_NUM_TRAIN_STEPS)
    params = _random_tree(jax.random.key(0))
    state = optimizer.init(params)
    m = np.zeros((_V, _D))
    v = np.zeros((_V, _D))
    # Run to the end of training, where the exponential has decayed onto the floor.
    for step in range(_NUM_TRAIN_STEPS):
        grads = _random_tree(jax.random.key(10 + step))
        updates, state = optimizer.update(grads, state, params)
        g = np.asarray(grads["token_embed"])
        m = config.beta1 * m + (1 - config.beta1) * g
        v = config.beta2 * v + (1 - config.beta2) * g * g
        u = (m / (1 - config.beta1 ** (step + 1))) / (np.sqrt(v / (1 - config.beta2 ** (step + 1))) + config.epsilon)
        w = np.asarray(params["token_embed"])
        stepped = w - _expected_embed_lr(config, step) * u
        renormed = stepped * np.linalg.norm(w, axis=-1, keepdims=True) / np.linalg.norm(stepped, axis=-1, keepdims=True)
        np.testing.assert_allclose(np.asarray(updates["token_embed"]), renormed - w, rtol=1e-4, atol=1e-6)
        params = jax.tree.map(lambda p, d: p + d, params, updates)


def test_other_leaves_match_the_default_floor_run():
    params = _random_tree(jax.random.key(1))
    on_opt = _config(_FLOOR).build(num_train_steps=_NUM_TRAIN_STEPS)
    off_opt = _config(0.0).build(num_train_steps=_NUM_TRAIN_STEPS)
    on_state, off_state = on_opt.init(params), off_opt.init(params)
    on_params, off_params = params, params
    for step in range(6):
        grads = _random_tree(jax.random.key(20 + step))
        on, on_state = on_opt.update(grads, on_state, on_params)
        off, off_state = off_opt.update(grads, off_state, off_params)
        for name in ("stacked_blocks", "output_proj"):
            jax.tree.map(lambda a, b: np.testing.assert_array_equal(np.asarray(a), np.asarray(b)), on[name], off[name])
        on_params = jax.tree.map(lambda p, d: p + d, on_params, on)
        off_params = jax.tree.map(lambda p, d: p + d, off_params, off)
