# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from levanter.checkpoint import save_checkpoint
from levanter.grug.sharding import compact_grug_mesh
from levanter.testing.devices import use_test_devices
from marin.execution.lazy import run
from marin.rl.skyrl import skyrl_step

from experiments.grug.moe_hero_ep.model import GrugModelConfig, Transformer
from experiments.grug.moe_hero_ep.ops.vibe_check.completions import digest
from experiments.post_training.mochi_assets import MOCHI_STEP_400407_EXPORT
from experiments.post_training.mochi_levanter.initialization import _restore_policy
from experiments.post_training.mochi_levanter.launch import Mode, Workload, execution, experiment_spec


def test_publication_uses_export_without_registering_it_in_scratch(tmp_path, monkeypatch):
    monkeypatch.setenv("MARIN_PREFIX", str(tmp_path / "scratch"))
    mode, workload = Mode.PUBLICATION, Workload.SINGLE_TURN
    spec = experiment_spec("2026.12.12.1", mode, top_k=0, workload=workload)
    (export,) = skyrl_step(spec, execution(mode, workload)).deps
    assert export.lower().output_path == MOCHI_STEP_400407_EXPORT
    source = tmp_path / "existing-export"
    source.mkdir()
    run(replace(export, adopt_source=str(source)))
    assert not (tmp_path / "scratch" / "models").exists()
    assert not any(source.iterdir())


@pytest.mark.multidevice
def test_native_masters_restore_with_export_rounding_and_pending_bias(tmp_path):
    config = GrugModelConfig(
        vocab_size=32,
        hidden_dim=16,
        latent_dim=8,
        intermediate_dim=16,
        shared_expert_intermediate_dim=16,
        num_experts=4,
        num_experts_per_token=2,
        num_layers=2,
        num_heads=2,
        num_kv_heads=1,
        max_seq_len=16,
    )
    root = tmp_path / "checkpoint"
    with use_test_devices(4):
        source_mesh = compact_grug_mesh(expert_axis_size=4, replica_axis_size=1)
        with jax.set_mesh(source_mesh):
            source = Transformer.init(config, key=jax.random.key(5))
            state = {
                "params": jax.tree.map(lambda x: jnp.zeros_like(x, dtype=jnp.bfloat16), source),
                "master_params": source,
                "pending_qb_betas": jnp.asarray([[1, -2, 4, -1], [-4, 1, 2, 7]], dtype=jnp.float32),
            }
            save_checkpoint(state, step=400407, checkpoint_path=str(root), is_temporary=False)
            expected = {key: np.asarray(value, dtype=jnp.bfloat16) for key, value in source.to_state_dict().items()}
            expected["model.layers.0.mlp.router.bias"] = np.asarray([-0.5, 2.5, -3.5, 1.5])
            expected["model.layers.1.mlp.router.bias"] = np.asarray([5.5, 0.5, -0.5, -5.5])

        metadata_digest = digest(json.loads((root / "metadata.json").read_text()))
        for context, dtype in [(2, jnp.float32), (1, jnp.bfloat16)]:
            mesh = compact_grug_mesh(expert_axis_size=4 // context, context_axis_size=context, replica_axis_size=1)
            with jax.set_mesh(mesh):
                model = _restore_policy(str(root), metadata_digest, config, mesh, dtype=dtype)
                installed = model.to_state_dict()
                assert installed.keys() == expected.keys()
                for name, value in installed.items():
                    target_dtype = jnp.float32 if ".mlp.router." in name else dtype
                    assert value.dtype == target_dtype
                    np.testing.assert_array_equal(value, expected[name].astype(target_dtype), err_msg=name)
                bank = model.stacked_blocks.stacked.mlp.expert_mlp.w_gate
                assert bank.addressable_shards[0].data.size * 4 == bank.size
