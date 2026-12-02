# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

import haliax as hax
import jax
import jax.numpy as jnp
import numpy as np

from levanter.grug.sharding import compact_grug_mesh
from levanter.models.snowball import SnowballConfig
from levanter.models.special_tokens import SpecialTokenUpdateScale, special_token_update_scaling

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


def test_update_scaling_scales_only_special_token_rows_and_columns():
    with jax.set_mesh(compact_grug_mesh()):
        model = MODEL_CONFIG.build(hax.Axis("vocab", 32), key=jax.random.key(0))
        updates = jax.tree.map(jnp.ones_like, model)
        transform = special_token_update_scaling(SpecialTokenUpdateScale((30, 31), 4.0))
        scaled, _ = transform.update(updates, transform.init(model))
        expected = np.ones((32, 16))
        expected[30:] = 4
        np.testing.assert_array_equal(scaled.transformer.token_embed, expected)
        np.testing.assert_array_equal(scaled.transformer.output_proj, expected.T)
        np.testing.assert_array_equal(scaled.transformer.blocks[0].mlp.router, 1)
