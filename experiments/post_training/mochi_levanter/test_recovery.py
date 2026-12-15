# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
from dataclasses import replace
from unittest.mock import Mock

import equinox as eqx
import jax
import numpy as np
import pytest
from click.testing import CliRunner
from levanter.grug.sharding import compact_grug_mesh
from levanter.testing.devices import use_test_devices
from marin.testing.skyrl import run_skyrl_cpu_module
from safetensors import safe_open

from experiments.grug.moe_hero_ep.model import GrugModelConfig, Transformer
from experiments.grug.moe_hero_ep.ops import upload_hf
from experiments.grug.moe_hero_ep.ops.export_cpu import full_expert_bank_read_bytes
from experiments.grug.moe_hero_ep.optimizer import GrugMoeMuonHConfig
from experiments.post_training.mochi_levanter import checkpoint_export
from experiments.post_training.mochi_levanter.debug_node import copy_learner
from experiments.post_training.mochi_levanter.initialization import MOCHI_MODEL
from experiments.post_training.mochi_levanter.learner import (
    LearnerConfig,
    Objective,
    initialize_learner,
    make_update,
    put_batch,
)
from experiments.post_training.mochi_levanter.objective import PolicyConfig
from experiments.post_training.mochi_levanter.recovery import (
    ContinuationCheck,
    restore_learner,
    save_learner,
    state_digest,
)
from experiments.post_training.mochi_levanter.replay import ReplayRow, pack_replay
from vendor.skyrl.cloud.iris.runtime_environment import LEVANTER_EXPORT_MEMORY_BYTES

pytestmark = [pytest.mark.multidevice, pytest.mark.timeout(180)]


@pytest.fixture
def checkpoint(tmp_path):
    model_config = GrugModelConfig(
        vocab_size=128,
        hidden_dim=32,
        latent_dim=16,
        intermediate_dim=16,
        shared_expert_intermediate_dim=16,
        num_experts=4,
        num_experts_per_token=2,
        num_layers=2,
        num_heads=4,
        num_kv_heads=2,
        max_seq_len=8,
        sliding_window=4,
        global_every=2,
        capacity_factor=4.0,
        initializer_std=0.1,
        attention_implementation="reference",
        moe_implementation="fixed_all_to_all",
        report_capacity_overflow=True,
    )
    learner = LearnerConfig(
        Objective.PPO,
        PolicyConfig(temperature=0.7),
        GrugMoeMuonHConfig(learning_rate=0.001, warmup=0, lr_schedule="constant", use_syrk=False),
        total_steps=2,
        offload_optimizer=True,
    )
    rows = [
        ReplayRow(
            np.arange(start, start + 8),
            np.ones(7),
            advantages=np.linspace(-1.0, 1.0, 7),
            rollout_logprobs=np.full(7, -5.0),
            replay_experts=np.broadcast_to(np.array([[1, 3], [0, 2]]), (7, 2, 2)),
        )
        for start in (5, 61)
    ]
    batch = pack_replay(rows, sequence_length=8, batch_multiple=2, model=model_config)
    provenance = {"source": "tiny", "input": "first-batch"}
    with use_test_devices(4):
        mesh = compact_grug_mesh(expert_axis_size=2, context_axis_size=2, replica_axis_size=1)
        with jax.set_mesh(mesh):
            model = Transformer.init(model_config, key=jax.random.key(22))
            placed = put_batch(batch, mesh, microbatch_rows=2)
            state = initialize_learner(model, learner)
            update = make_update(learner).lower(state, placed).compile()
            state, _ = update(state, placed)
            router_bias = state.params.stacked_blocks.stacked.mlp.router_bias
            distinct_bias = 0.1234567 * np.arange(1, router_bias.size + 1, dtype=np.float32).reshape(router_bias.shape)
            params = eqx.tree_at(
                lambda params: params.stacked_blocks.stacked.mlp.router_bias,
                state.params,
                jax.device_put(distinct_bias, router_bias.sharding),
            )
            state = replace(state, params=params)
            path = str(tmp_path / "step-1")
            save_learner(path, state, step=1, provenance=provenance)
            # Use a different policy signal for the batch admitted after the save.
            next_batch = placed._replace(advantages=-placed.advantages)
            yield ContinuationCheck(path, learner, provenance), state, next_batch, update


def test_mochi_export_budget_fits_full_expert_bank_and_iris_reservation(monkeypatch):
    metadata = {"step": 1, "learner": checkpoint_export.learner_model_identity(MOCHI_MODEL)}
    monkeypatch.setattr(checkpoint_export, "load_checkpoint_metadata", lambda _: metadata)
    convert = Mock(side_effect=InterruptedError)
    monkeypatch.setattr(checkpoint_export, "export_portable_hf", convert)
    options = dict(step=1, source_revision="a" * 40, tokenizer_uri="tokenizer", tokenizer_revision="b" * 40)
    with pytest.raises(InterruptedError):
        checkpoint_export.export_checkpoint("checkpoint", "export", **options)
    config = convert.call_args.args[0]
    assert full_expert_bank_read_bytes(MOCHI_MODEL) <= config.read_host_budget_bytes < LEVANTER_EXPORT_MEMORY_BYTES


def test_export_committed_learner_weights(checkpoint, tmp_path, monkeypatch):
    check, state, _, _ = checkpoint
    destination = tmp_path / "hf"
    with pytest.raises(RuntimeError, match="Learner steps do not match requested checkpoint step 2"):
        save_learner(str(tmp_path / "step-2"), state, step=2, provenance=check.provenance)
    assert not (tmp_path / "step-2").exists()

    def tokenizer_metadata(directory, **_):
        (directory / "tokenizer.json").write_text("{}")
        (directory / "tokenizer_config.json").write_text("{}")
        (directory / "generation_config.json").write_text('{"temperature":0.6,"top_p":0.95}')

    monkeypatch.setattr(upload_hf, "write_tokenizer_metadata", tokenizer_metadata)
    monkeypatch.setattr(checkpoint_export, "MOCHI_MODEL", state.params.config)
    argv = (
        "--checkpoint",
        check.path,
        "--destination",
        str(destination),
        "--step",
        "1",
        "--source-revision",
        "a" * 40,
        "--tokenizer-uri",
        "tokenizer",
        "--tokenizer-revision",
        "b" * 40,
    )
    for _ in range(2):
        result = CliRunner().invoke(checkpoint_export.main, argv)
        assert result.exit_code == 0, result.exception
    index = json.loads((destination / "model.safetensors.index.json").read_text())["weight_map"]
    key = "model.embed_tokens.weight"
    with safe_open(destination / index[key], framework="flax") as shard:
        np.testing.assert_array_equal(shard.get_tensor(key), state.params.token_embed.astype("bfloat16"))
    for layer, expected in enumerate(state.params.stacked_blocks.stacked.mlp.router_bias):
        key = f"model.layers.{layer}.mlp.router.bias"
        with safe_open(destination / index[key], framework="flax") as shard:
            bias = shard.get_tensor(key)
            np.testing.assert_array_equal(bias, expected)
            assert bias.dtype == np.float32
    run_skyrl_cpu_module("cloud.iris.tests.verify_hf_export", "levanter", str(destination))
    for step, model in ((2, state.params.config), (1, replace(state.params.config, vocab_size=256))):
        declined = tmp_path / f"declined-{step}"
        monkeypatch.setattr(checkpoint_export, "MOCHI_MODEL", model)
        with pytest.raises(ValueError, match=f"requested Mochi model at step {step}"):
            checkpoint_export.export_checkpoint(
                check.path,
                str(declined),
                step=step,
                source_revision="a" * 40,
                tokenizer_uri="tokenizer",
                tokenizer_revision="b" * 40,
            )
        assert not declined.exists()


def test_ppo_continues_bitwise_from_committed_offloaded_state(checkpoint, tmp_path):
    check, state, batch, update = checkpoint
    model = state.params.config
    mesh = state.params.output_proj.sharding.mesh
    duplicate = copy_learner(state)
    expected, reference_metrics = update(state, batch)
    repeated, metrics = update(duplicate, batch)
    assert state_digest(repeated) == state_digest(expected)
    continued, replay_metrics = check.verify(repeated, metrics, batch=batch, update=update)
    assert all(leaf.is_deleted() for leaf in jax.tree.leaves(repeated))
    assert all(leaf.sharding.memory_kind == "pinned_host" for leaf in jax.tree.leaves(continued.opt_state))
    assert int(continued.step) == 2
    assert state_digest(continued) == state_digest(expected)
    for key in ("loss", "grad_norm", "step"):
        np.testing.assert_array_equal(replay_metrics[key], reference_metrics[key])
    with pytest.raises(ValueError, match="provenance"):
        restore_learner(check.path, mesh, check.config, provenance={"input": "other"}, model_config=model)
    with pytest.raises(ValueError, match="provenance"):
        restore_learner(
            check.path,
            mesh,
            check.config,
            provenance=check.provenance,
            model_config=replace(model, pooled_transport_capacity_factor=1.375),
        )
    metadata_path = tmp_path / "step-1" / "metadata.json"
    metadata = json.loads(metadata_path.read_text())
    metadata["state_sha256"] = state_digest(expected)
    metadata_path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="differs from committed"):
        restore_learner(check.path, mesh, check.config, provenance=check.provenance, model_config=model)


@pytest.mark.parametrize("difference", ["state", "loss", "grad_norm"])
def test_learner_rejects_divergent_continuation(checkpoint, difference):
    check, state, batch, update = checkpoint
    result, metrics = update(state, batch)
    if difference == "state":
        result = replace(result, pending_qb_betas=result.pending_qb_betas + 1)
    else:
        value = np.asarray(metrics[difference])
        metrics[difference] = np.nextafter(value, np.full_like(value, np.inf))
    with pytest.raises(RuntimeError, match="Continuation diverged"):
        check.verify(result, metrics, batch=batch, update=update)
