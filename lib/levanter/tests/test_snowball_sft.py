# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

import jax
import jax.numpy as jnp
import numpy as np
from haliax import Axis

from levanter.grug.sharding import compact_grug_mesh
from levanter.models.snowball import SnowballConfig, SnowballLMHeadModel
from levanter.models.snowball_sft import SnowballSftConfig, reseed_snowball_head, snowball_update_transform

CONFIG = SnowballConfig(
    vocab_size=48,
    hidden_dim=32,
    intermediate_dim=64,
    shared_expert_intermediate_dim=48,
    num_experts=8,
    num_experts_per_token=2,
    num_layers=2,
    num_heads=4,
    num_kv_heads=2,
    head_dim=12,
    max_seq_len=32,
    sliding_window=4,
    attention_implementation="reference",
)
CONTROLS = SnowballSftConfig(
    special_token_ids=(40, 41), anchor_token_ids=(3, 5), special_token_update_multiplier=4.0, freeze_router_bias=True
)


def _model() -> SnowballLMHeadModel:
    return SnowballLMHeadModel.init(Axis("vocab", CONFIG.vocab_size), CONFIG, key=jax.random.key(0))


def test_reseed_copies_anchor_head_columns_and_keeps_embeddings():
    with jax.set_mesh(compact_grug_mesh(expert_axis_size=1)):
        model = _model()
        reseeded = reseed_snowball_head(model, CONTROLS)
        head, original = np.asarray(reseeded.transformer.output_proj), np.asarray(model.transformer.output_proj)
        embed = np.asarray(reseeded.transformer.token_embed)
    np.testing.assert_array_equal(head[:, [40, 41]], original[:, [3, 5]])
    untouched = [index for index in range(CONFIG.vocab_size) if index not in (40, 41)]
    np.testing.assert_array_equal(head[:, untouched], original[:, untouched])
    np.testing.assert_array_equal(embed, np.asarray(model.transformer.token_embed))


def test_update_transform_scales_special_tokens_and_freezes_router_bias():
    with jax.set_mesh(compact_grug_mesh(expert_axis_size=1)):
        updates = jax.tree.map(jnp.ones_like, _model())
        transform = snowball_update_transform(CONTROLS)
        scaled, _ = transform.update(updates, transform.init(updates))
        embed = np.asarray(scaled.transformer.token_embed)
        head = np.asarray(scaled.transformer.output_proj)
        leaves, _ = jax.tree_util.tree_flatten_with_path(scaled)
    np.testing.assert_array_equal(embed[[40, 41]], 4.0)
    np.testing.assert_array_equal(embed[:40], 1.0)
    np.testing.assert_array_equal(head[:, [40, 41]], 4.0)
    np.testing.assert_array_equal(head[:, :40], 1.0)
    router_biases = [np.asarray(value) for path, value in leaves if jax.tree_util.keystr(path).endswith("router_bias")]
    assert router_biases and all(not bias.any() for bias in router_biases)
