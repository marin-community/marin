# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""fast_track ``random_active_experts_per_layer``: each layer draws its own 0, K/2 or K per token, the flag-on model
differs from the shared-draw model, and it trains."""

import dataclasses

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from experiments.belay.model_probe import SEQ, tiny_config, tiny_mesh
from experiments.grug.fast_track.model import Transformer, random_active_k


def _config():
    return dataclasses.replace(tiny_config(), random_active_experts_per_layer=True)


def _tokens(vocab: int) -> jax.Array:
    return jax.random.randint(jax.random.key(1), (2, SEQ), 0, vocab)


def test_layer_draws_are_independent_and_even():
    tokens = jax.random.randint(jax.random.key(0), (8, 512), 0, 16384)
    with jax.set_mesh(tiny_mesh()):
        shared = np.asarray(random_active_k(tokens, 8))
        layers = [np.asarray(random_active_k(tokens, 8, layer=i)) for i in range(3)]
    for draw in layers:
        values, counts = np.unique(draw, return_counts=True)
        np.testing.assert_array_equal(values, [0.0, 4.0, 8.0])
        np.testing.assert_allclose(counts / draw.size, 1 / 3, atol=0.02)
    # Independent draws agree on about a third of the tokens.
    for a, b in [(shared, layers[0]), (layers[0], layers[1]), (layers[1], layers[2])]:
        np.testing.assert_allclose(np.mean(a == b), 1 / 3, atol=0.03)


def test_per_layer_draw_differs_from_the_shared_draw():
    config = _config()
    with jax.set_mesh(tiny_mesh()):
        model = Transformer.init(config, key=jax.random.key(0))
        # The flags add no parameters, so the same key gives the shared-draw model the same weights.
        shared = Transformer.init(
            dataclasses.replace(config, random_active_experts_per_layer=False, random_active_experts=True),
            key=jax.random.key(0),
        )
        tokens = _tokens(config.vocab_size)
        full = jnp.full(tokens.shape, float(config.num_experts_per_token))
        forward = eqx.filter_jit(lambda m, t: m(t)[0])
        overridden = eqx.filter_jit(lambda m, t, a: m(t, active_k=a)[0])
        moved = np.abs(np.asarray(forward(model, tokens)) - np.asarray(forward(shared, tokens))).max()
        # An explicit active_k overrides the per-layer draw in every layer.
        np.testing.assert_allclose(
            np.asarray(overridden(model, tokens, full)),
            np.asarray(overridden(shared, tokens, full)),
            rtol=1e-5,
            atol=1e-5,
        )
    assert moved > 1e-4


def test_flag_on_model_trains():
    config = _config()
    with jax.set_mesh(tiny_mesh()):
        model = Transformer.init(config, key=jax.random.key(0))
        tokens = _tokens(config.vocab_size)
        weight = jnp.ones(tokens.shape, jnp.float32)
        loss, grads = eqx.filter_jit(eqx.filter_value_and_grad(lambda m: m.next_token_loss(tokens, weight)))(model)
    assert np.isfinite(float(loss))
    w_down = np.asarray(grads.stacked_blocks.stacked.mlp.expert_mlp.w_down)
    assert np.all(np.isfinite(w_down)) and np.abs(w_down).max() > 0
