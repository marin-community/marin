# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import haliax as hax
import jax
import pytest
from levanter.grug.sharding import compact_grug_mesh
from levanter.models.snowball import SnowballConfig, SnowballLMHeadModel
from levanter.utils.jax_utils import leaf_key_paths

from experiments.post_training.snowball_sft import EXP7_ADAM_BANKS_SPEC, EXP7_SPEC

_BANKS = ("w_gate", "w_up", "w_down")


@pytest.mark.parametrize(("spec", "bank_group"), [(EXP7_SPEC, "muonh"), (EXP7_ADAM_BANKS_SPEC, "adam")])
def test_bank_optimizer_routes_snowball_expert_banks(spec, bank_group):
    config = SnowballConfig(
        vocab_size=32,
        hidden_dim=16,
        intermediate_dim=16,
        shared_expert_intermediate_dim=16,
        num_experts=8,
        num_experts_per_token=2,
        num_layers=2,
        num_heads=2,
        num_kv_heads=1,
        head_dim=8,
        max_seq_len=16,
        sliding_window=4,
        attention_implementation="reference",
    )
    with jax.set_mesh(compact_grug_mesh()):
        model = jax.eval_shape(lambda: SnowballLMHeadModel.init(hax.Axis("vocab", 32), config, key=jax.random.key(0)))

    paths = jax.tree.leaves(leaf_key_paths(model))
    groups = dict(zip(paths, jax.tree.leaves(spec.optimizer.create_mask(model)), strict=True))
    baseline = dict(zip(paths, jax.tree.leaves(EXP7_SPEC.optimizer.create_mask(model)), strict=True))

    banks = {f"transformer.blocks.{layer}.mlp.expert_mlp.{name}" for layer in range(2) for name in _BANKS}
    assert {groups[path] for path in banks} == {bank_group}
    assert {path: group for path, group in groups.items() if path not in banks} == {
        path: group for path, group in baseline.items() if path not in banks
    }
    assert groups["transformer.blocks.0.shared.w_gate"] == "muonh"
