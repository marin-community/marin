# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""fast_track ``inkling_static_table``: the band holds ``table[h, i - j]`` for every token, and the tiny model trains
the table on Adam in place of the content-dependent Inkling weights."""

import dataclasses

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from levanter.grug.attention._inkling_relpos import dense_rel_bias

from experiments.belay.model_probe import tiny_config, tiny_mesh
from experiments.grug.fast_track.heuristic import MoeHeuristic
from experiments.grug.fast_track.model import StaticRelPos, Transformer


def _config():
    return dataclasses.replace(tiny_config(), inkling_static_table=True)


def test_band_is_the_table_at_each_distance():
    config = _config()
    heads, extent, seq, batch = config.num_heads, config.rel_extent, 2 * config.max_seq_len, 3
    table = jax.random.normal(jax.random.key(0), (heads, extent))
    with jax.set_mesh(tiny_mesh()):
        band = StaticRelPos(table=table)(jnp.zeros((batch, seq, config.hidden_dim)))
        dense = np.asarray(dense_rel_bias(band, seq, seq))

    distance = np.arange(seq)[:, None] - np.arange(seq)[None, :]
    in_band = (distance >= 0) & (distance < extent)
    expected = np.where(in_band, np.asarray(table)[:, np.clip(distance, 0, extent - 1)], 0.0)
    for b in range(batch):
        np.testing.assert_array_equal(dense[b], expected)


def test_tiny_model_trains_the_table_on_adam():
    config = _config()
    with jax.set_mesh(tiny_mesh()):
        model = Transformer.init(config, key=jax.random.key(0))
        tokens = jax.random.randint(jax.random.key(1), (2, config.max_seq_len), 0, config.vocab_size)
        rel_pos = model.stacked_blocks.stacked.attn.rel_pos
        assert isinstance(rel_pos, StaticRelPos)
        assert not np.any(np.asarray(rel_pos.table))

        _, grads = eqx.filter_jit(eqx.filter_value_and_grad(lambda m: jnp.sum(m(tokens)[0] ** 2)))(model)
        assert float(jnp.linalg.norm(grads.stacked_blocks.stacked.attn.rel_pos.table)) > 0

        # A live table moves the hidden states.
        forward = eqx.filter_jit(lambda m, t: m(t)[0])
        live = eqx.tree_at(lambda m: m.stacked_blocks.stacked.attn.rel_pos.table, model, jnp.ones_like(rel_pos.table))
        assert not np.allclose(forward(model, tokens), forward(live, tokens))

    optimizer = MoeHeuristic().build_optimizer_config(
        num_train_steps=100, batch_size=8, hidden_dim=config.hidden_dim, seq_len=config.max_seq_len
    )
    mask = optimizer.create_mask(eqx.filter(model, eqx.is_array))
    labels = {jax.tree_util.keystr(path): label for path, label in jax.tree_util.tree_flatten_with_path(mask)[0]}
    rel_labels = {label for name, label in labels.items() if ".rel_pos." in name}
    assert rel_labels == {"adam"}
    assert not any(name.endswith(("rel_pos.r_proj", "rel_pos.proj")) for name in labels)
