# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import jax
import numpy as np
import pytest
from haliax import Axis
from levanter.grug.sharding import compact_grug_mesh
from levanter.models.snowball import SnowballConfig, SnowballLMHeadModel, snowball_to_state_dict
from levanter.testing.devices import use_cpu_devices

from experiments.grug.moe_hero_ep.model import GrugModelConfig, Transformer, grugmoe_inference_state_dict
from experiments.post_training.mochi_levanter.publication import publication_arrays, publication_plan


@pytest.mark.multidevice
def test_expert_and_context_shards_reconstruct_hero_export():
    cfg = GrugModelConfig(
        vocab_size=64,
        hidden_dim=16,
        intermediate_dim=24,
        latent_dim=8,
        num_experts=12,
        num_experts_per_token=2,
        num_layers=2,
        num_heads=2,
        num_kv_heads=1,
        max_seq_len=32,
        sliding_window=16,
        global_every=2,
    )
    with use_cpu_devices(4):
        mesh = compact_grug_mesh(expert_axis_size=2, context_axis_size=2, replica_axis_size=1)
        with jax.set_mesh(mesh):
            model = Transformer.init(cfg, key=jax.random.key(23))
            reference = grugmoe_inference_state_dict(model)
        _check_export(mesh, model, reference)


@pytest.mark.multidevice
def test_expert_and_context_shards_reconstruct_snowball_export():
    cfg = SnowballConfig(
        vocab_size=64,
        hidden_dim=16,
        intermediate_dim=24,
        shared_expert_intermediate_dim=32,
        num_experts=12,
        num_experts_per_token=2,
        num_layers=2,
        num_heads=2,
        num_kv_heads=1,
        head_dim=8,
        max_seq_len=32,
        sliding_window=16,
    )
    with use_cpu_devices(4):
        mesh = compact_grug_mesh(expert_axis_size=2, context_axis_size=2, replica_axis_size=1)
        with jax.set_mesh(mesh):
            model = SnowballLMHeadModel.init(Axis("vocab", cfg.vocab_size), cfg, key=jax.random.key(23))
            reference = snowball_to_state_dict(model.transformer)
        _check_export(mesh, model, reference)


def _check_export(mesh, model, reference):
    plan = publication_plan(model, mesh)
    for stage, value in publication_arrays(model, mesh, plan):
        shards = {shard.device: shard.data for shard in value.addressable_shards}
        positions = []
        blocks = []
        for rank, device in enumerate(mesh.devices.flat):
            rows = stage.local_rows(rank, mesh.size)
            if rows:
                positions.extend(rows)
                blocks.append(np.asarray(shards[device]))
        expected = [np.asarray(reference.pop(spec.name)) for spec in stage.specs]
        target = np.concatenate(expected, axis=1) if len(expected) == 2 else expected[0]
        assert positions == list(range(target.shape[0]))
        np.testing.assert_array_equal(np.concatenate(blocks), target.astype(stage.dtype))
    assert not reference
