# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""fast_track ``attn_res_two_layer_blocks``: Block AttnRes closes a block every two layers at any depth, an odd last
layer is its own block, and the flag-on model differs from the configured block count and trains."""

import dataclasses

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments.belay.model_probe import SEQ, tiny_config, tiny_mesh
from experiments.grug.fast_track.model import Transformer, attn_res_block_starts


@pytest.mark.parametrize(
    ("num_layers", "starts"),
    [
        (6, (0, 2, 4)),
        (8, (0, 2, 4, 6)),
        (12, (0, 2, 4, 6, 8, 10)),
        (16, (0, 2, 4, 6, 8, 10, 12, 14)),
        (7, (0, 2, 4, 6)),
    ],
)
def test_block_starts_every_two_layers(num_layers, starts):
    config = dataclasses.replace(tiny_config(), num_layers=num_layers, attn_res_two_layer_blocks=True)
    assert attn_res_block_starts(config) == starts


def test_flag_on_model_differs_and_trains():
    # Four one-layer blocks without the flag; two two-layer blocks with it.
    base = dataclasses.replace(tiny_config(), attn_res_num_blocks=4)
    config = dataclasses.replace(base, attn_res_two_layer_blocks=True)
    assert attn_res_block_starts(base) == (0, 1, 2, 3)
    with jax.set_mesh(tiny_mesh()):
        model = Transformer.init(config, key=jax.random.key(0))
        # The block layout adds no parameters, so the same key gives the same weights.
        per_layer = Transformer.init(base, key=jax.random.key(0))
        tokens = jax.random.randint(jax.random.key(1), (2, SEQ), 0, config.vocab_size)
        forward = eqx.filter_jit(lambda m, t: m(t)[0])
        moved = np.abs(np.asarray(forward(model, tokens)) - np.asarray(forward(per_layer, tokens))).max()
        weight = jnp.ones(tokens.shape, jnp.float32)
        loss, grads = eqx.filter_jit(eqx.filter_value_and_grad(lambda m: m.next_token_loss(tokens, weight)))(model)
    assert moved > 1e-4
    assert np.isfinite(float(loss))
    leaves = [np.asarray(x) for x in jax.tree_util.tree_leaves(eqx.filter(grads, eqx.is_array))]
    assert all(np.all(np.isfinite(x)) for x in leaves)
