# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""fast_track ``middle_loop_pass_queries``: at initialization each pass's own queries equal the shared ones, so the
model matches the shared-query middle loop; once they move, each pass reads through its own queries, the per-pass
queries (and cross-loop queries) get gradients, and they train in the AttnRes query group."""

import dataclasses

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments.belay.model_probe import SEQ, tiny_config, tiny_mesh
from experiments.grug.fast_track.model import MIDDLE_LOOP_LAYERS, Transformer
from experiments.grug.fast_track.optimizer import GrugMoeMuonHConfig


def _model(middle_loop: str, pass_queries: bool) -> Transformer:
    config = dataclasses.replace(tiny_config(), middle_loop=middle_loop, middle_loop_pass_queries=pass_queries)
    return Transformer.init(config, key=jax.random.key(0))


def _tokens() -> jax.Array:
    return jax.random.randint(jax.random.key(1), (2, SEQ), 0, tiny_config().vocab_size)


def _forward(model: Transformer) -> np.ndarray:
    return np.asarray(eqx.filter_jit(lambda m, t: m(t)[0])(model, _tokens()), np.float32)


def _with_gated_cross(model: Transformer) -> Transformer:
    w_g = 0.5 * jax.random.normal(jax.random.key(4), model.middle_loop_w_g.shape)
    return eqx.tree_at(lambda m: m.middle_loop_w_g, model, w_g)


@pytest.mark.parametrize("middle_loop", ["window_x2", "cross_x3"])
def test_initial_model_matches_the_shared_query_middle_loop(middle_loop):
    with jax.set_mesh(tiny_mesh()):
        shared, per_pass = _model(middle_loop, False), _model(middle_loop, True)
        if middle_loop.startswith("cross"):
            shared, per_pass = _with_gated_cross(shared), _with_gated_cross(per_pass)
        np.testing.assert_allclose(_forward(per_pass), _forward(shared), atol=1e-5)


def test_later_passes_read_through_their_own_queries():
    with jax.set_mesh(tiny_mesh()):
        model = _model("window_x3", True)
        assert model.middle_loop_attn_res_query_pass.shape == (2, 2 * MIDDLE_LOOP_LAYERS, tiny_config().hidden_dim)
        base = _forward(model)
        queries = model.middle_loop_attn_res_query_pass
        moved = queries.at[1].set(jax.random.normal(jax.random.key(5), queries.shape[1:]))
        changed = _forward(eqx.tree_at(lambda m: m.middle_loop_attn_res_query_pass, model, moved))
    # Only the third pass's gates read the moved queries, yet the output moves through the coda.
    assert np.abs(changed - base).max() > 1e-3


def test_per_pass_queries_get_gradients_and_train_as_attn_res_queries():
    with jax.set_mesh(tiny_mesh()):
        model = _with_gated_cross(_model("cross_x3", True))
        tokens = _tokens()
        weight = jnp.ones(tokens.shape, jnp.float32)
        loss, grads = eqx.filter_jit(eqx.filter_value_and_grad(lambda m: m.next_token_loss(tokens, weight)))(model)
    assert np.isfinite(float(loss))
    pass_grad = np.asarray(grads.middle_loop_attn_res_query_pass)
    cross_grad = np.asarray(grads.middle_loop_attn_res_query_cross_pass)
    assert np.all(np.isfinite(pass_grad)) and np.abs(pass_grad).max() > 0
    assert np.all(np.isfinite(cross_grad)) and np.abs(cross_grad).max() > 0
    assert model.middle_loop_attn_res_query_cross_pass.shape[0] == 1

    mask = GrugMoeMuonHConfig().create_mask(eqx.filter(model, eqx.is_array))
    assert mask.middle_loop_attn_res_query_pass == "attn_res_query"
    assert mask.middle_loop_attn_res_query_cross_pass == "attn_res_query"


def test_two_pass_cross_loop_keeps_its_one_set_of_cross_queries():
    with jax.set_mesh(tiny_mesh()):
        model = _model("cross_x2", True)
    assert model.middle_loop_attn_res_query_cross_pass is None
    assert model.middle_loop_attn_res_query_pass.shape[0] == 1
