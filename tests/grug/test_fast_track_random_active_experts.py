# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""fast_track ``random_active_experts``: the per-token draw covers 0, K/2 and K, a token with K active experts matches
the plain model, a token with 0 active experts ignores the routed experts' weights, and the flag-on model trains."""

import dataclasses

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from experiments.belay.model_probe import SEQ, tiny_config, tiny_mesh
from experiments.grug.fast_track.model import Transformer, random_active_k


def _config():
    return dataclasses.replace(tiny_config(), random_active_experts=True)


def _tokens(vocab: int) -> jax.Array:
    return jax.random.randint(jax.random.key(1), (2, SEQ), 0, vocab)


def test_draw_covers_each_count_evenly():
    tokens = jax.random.randint(jax.random.key(0), (8, 512), 0, 16384)
    with jax.set_mesh(tiny_mesh()):
        draw = np.asarray(random_active_k(tokens, 8))
    values, counts = np.unique(draw, return_counts=True)
    np.testing.assert_array_equal(values, [0.0, 4.0, 8.0])
    np.testing.assert_allclose(counts / draw.size, 1 / 3, atol=0.02)


def test_full_count_matches_the_plain_model():
    config = _config()
    with jax.set_mesh(tiny_mesh()):
        model = Transformer.init(config, key=jax.random.key(0))
        # The flag adds no parameters, so the same key gives the plain model the same weights.
        plain = Transformer.init(dataclasses.replace(config, random_active_experts=False), key=jax.random.key(0))
        tokens = _tokens(config.vocab_size)
        full = jnp.full(tokens.shape, float(config.num_experts_per_token))
        got, _ = eqx.filter_jit(lambda m, t, a: m(t, active_k=a))(model, tokens, full)
        want, _ = eqx.filter_jit(lambda m, t: m(t))(plain, tokens)
    np.testing.assert_allclose(np.asarray(got), np.asarray(want), rtol=1e-5, atol=1e-5)


def test_zero_count_ignores_the_routed_experts():
    config = _config()
    with jax.set_mesh(tiny_mesh()):
        model = Transformer.init(config, key=jax.random.key(0))
        tokens = _tokens(config.vocab_size)
        zero = jnp.zeros(tokens.shape)

        def forward(m, t, a):
            return m(t, active_k=a)[0]

        base = eqx.filter_jit(forward)(model, tokens, zero)
        bumped_model = eqx.tree_at(
            lambda m: m.stacked_blocks.stacked.mlp.expert_mlp.w_down,
            model,
            replace_fn=lambda w: 3.0 * w + 0.1,
        )
        bumped = eqx.filter_jit(forward)(bumped_model, tokens, zero)
        # With the default draw some tokens use their experts, so the same change moves the output.
        drawn = eqx.filter_jit(lambda m, t: m(t)[0])
        moved = np.abs(np.asarray(drawn(bumped_model, tokens)) - np.asarray(drawn(model, tokens))).max()
    np.testing.assert_allclose(np.asarray(bumped), np.asarray(base), rtol=1e-5, atol=1e-5)
    assert moved > 1e-3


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
