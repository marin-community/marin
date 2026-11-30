# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""fast_track ``muonc_anneal_embed_no_decay_lr_mult``: under ``muonc_anneal_embed_no_decay`` ``token_embed`` takes
Adam with no decay at ``c x adam_lr_t``; the router and every other leaf are unchanged."""

import jax
import numpy as np

from experiments.grug.fast_track.optimizer import GrugMoeMuonHConfig

_LR_MULT = 4.0
_NUM_TRAIN_STEPS = 20
_D, _V = 8, 16
_SHAPES = {
    "token_embed": (_V, _D),
    "stacked_blocks": {"stacked": {"attn": {"w_o": (2, _D, _D)}, "mlp": {"router": (2, _D, 4)}}},
    "output_proj": (_D, _V),
}


def _config(lr_mult: float):
    return GrugMoeMuonHConfig(
        learning_rate=0.1,
        adam_lr=0.01,
        warmup=0.0,
        muonc_anneal_decay=0.2,
        muonc_anneal_adamc=12.5,
        adamc_adam_decay=0.3,
        muonc_anneal_embed_no_decay=True,
        muonc_anneal_embed_no_decay_lr_mult=lr_mult,
    )


def _random_tree(key):
    leaves, treedef = jax.tree.flatten(_SHAPES, is_leaf=lambda x: isinstance(x, tuple))
    keys = jax.random.split(key, len(leaves))
    return jax.tree.unflatten(treedef, [jax.random.normal(k, s) for k, s in zip(keys, leaves, strict=True)])


def test_token_embed_takes_adam_at_the_multiplied_lr():
    config = _config(_LR_MULT)
    optimizer = config.build(num_train_steps=_NUM_TRAIN_STEPS)
    params = _random_tree(jax.random.key(0))
    state = optimizer.init(params)
    adam_schedule = config.lr_scheduler(_NUM_TRAIN_STEPS, override_lr=config.adam_lr)
    m = np.zeros((_V, _D))
    v = np.zeros((_V, _D))
    for step in range(3):
        grads = _random_tree(jax.random.key(10 + step))
        updates, state = optimizer.update(grads, state, params)
        g = np.asarray(grads["token_embed"])
        m = config.beta1 * m + (1 - config.beta1) * g
        v = config.beta2 * v + (1 - config.beta2) * g * g
        m_hat = m / (1 - config.beta1 ** (step + 1))
        v_hat = v / (1 - config.beta2 ** (step + 1))
        expected = -_LR_MULT * float(adam_schedule(step)) * m_hat / (np.sqrt(v_hat) + config.epsilon)
        np.testing.assert_allclose(np.asarray(updates["token_embed"]), expected, rtol=1e-4, atol=1e-7)


def test_other_leaves_match_the_unmultiplied_run():
    params = _random_tree(jax.random.key(1))
    grads = _random_tree(jax.random.key(2))
    multiplied = _config(_LR_MULT).build(num_train_steps=_NUM_TRAIN_STEPS)
    plain = _config(0.0).build(num_train_steps=_NUM_TRAIN_STEPS)
    on, _ = multiplied.update(grads, multiplied.init(params), params)
    off, _ = plain.update(grads, plain.init(params), params)
    for name in ("stacked_blocks", "output_proj"):
        jax.tree.map(lambda a, b: np.testing.assert_array_equal(np.asarray(a), np.asarray(b)), on[name], off[name])
    np.testing.assert_allclose(
        np.asarray(on["token_embed"]), _LR_MULT * np.asarray(off["token_embed"]), rtol=1e-5, atol=1e-8
    )
