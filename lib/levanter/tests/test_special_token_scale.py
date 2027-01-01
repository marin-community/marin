# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

import equinox as eqx
import haliax as hax
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from levanter.grug.sharding import compact_grug_mesh
from levanter.models.snowball import SnowballConfig
from levanter.optim.config import AdamConfig
from levanter.optim.special_token_scale import with_token_lr_multipliers
from levanter.tracker import current_tracker, log_optimizer_hyperparams
from levanter.tracker.tracker import DictTracker

MODEL_CONFIG = SnowballConfig(
    vocab_size=32,
    hidden_dim=16,
    intermediate_dim=16,
    shared_expert_intermediate_dim=16,
    num_experts=4,
    num_experts_per_token=2,
    num_layers=1,
    num_heads=2,
    num_kv_heads=1,
    head_dim=8,
    max_seq_len=8,
    sliding_window=4,
    attention_implementation="reference",
)
ADAM = AdamConfig(learning_rate=0.5, weight_decay=0.1, warmup=0.0, lr_schedule="constant", max_grad_norm=None)
MULTIPLIERS = {1: 4.0, 30: 0.25}


def test_token_lr_multipliers_scale_each_listed_token_and_keep_the_adam_state_layout():
    optimizer = with_token_lr_multipliers(ADAM.build(10), MULTIPLIERS)
    with jax.set_mesh(compact_grug_mesh()):
        model = MODEL_CONFIG.build(hax.Axis("vocab", MODEL_CONFIG.vocab_size), key=jax.random.key(0))
        params = eqx.filter(model, eqx.is_inexact_array)
        state = optimizer.init(params)
        grads = jax.tree.map(jnp.ones_like, params)
        # The trainer passes extra keyword arguments to update.
        updates, state = optimizer.update(grads, state, params, obj_fn=None, loss=jnp.array(1.0))
        assert jax.tree.structure(state) == jax.tree.structure(ADAM.build(10).init(params))

    # Unit gradients give an Adam step of approximately 1. The multiplier scales the whole update,
    # weight decay included.
    token_scale = np.ones((MODEL_CONFIG.vocab_size, 1))
    for token, multiplier in MULTIPLIERS.items():
        token_scale[token] = multiplier

    def expected(param, scale):
        return -ADAM.learning_rate * (1.0 + ADAM.weight_decay * np.asarray(param)) * scale

    transformer, updated = params.transformer, updates.transformer
    np.testing.assert_allclose(updated.token_embed, expected(transformer.token_embed, token_scale), rtol=1e-5)
    np.testing.assert_allclose(updated.output_proj, expected(transformer.output_proj, token_scale.T), rtol=1e-5)
    router = transformer.blocks[0].mlp.router
    np.testing.assert_allclose(updated.blocks[0].mlp.router, expected(router, 1.0), rtol=1e-5)

    tracker = DictTracker()
    with current_tracker(tracker):
        log_optimizer_hyperparams(state, prefix="optim")
    assert tracker.metrics["optim/learning_rate"] == ADAM.learning_rate


def test_token_lr_multipliers_reject_a_model_without_token_update_scaling():
    # A multiplier that matched no embedding or LM head would silently train at the base rate.
    params = {"w": jnp.ones((4, 4))}
    optimizer = with_token_lr_multipliers(ADAM.build(10), MULTIPLIERS)
    with pytest.raises(ValueError, match="does not support token learning-rate multipliers"):
        optimizer.update(jax.tree.map(jnp.ones_like, params), optimizer.init(params), params)
