# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace

import jax
import numpy as np
import pytest
from levanter.grug.sharding import compact_grug_mesh
from levanter.testing.devices import use_cpu_devices

from experiments.grug.moe_hero_ep.model import GrugModelConfig, Transformer
from experiments.grug.moe_hero_ep.optimizer import GrugMoeMuonHConfig
from experiments.post_training.mochi_levanter.learner import (
    LearnerConfig,
    Objective,
    initialize_learner,
    make_update,
    put_batch,
)
from experiments.post_training.mochi_levanter.objective import PolicyConfig
from experiments.post_training.mochi_levanter.replay import ReplayRow, pack_replay


@pytest.mark.timeout(180)
@pytest.mark.multidevice
@pytest.mark.parametrize("microbatches", [2, 3, 4])
def test_host_accumulation_matches_device_ppo_and_optimizer_slots(microbatches):
    config = GrugModelConfig(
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
        offload_optimizer=False,
    )
    rng = np.random.default_rng(71)
    rows = [
        ReplayRow(
            rng.integers(0, config.vocab_size, size=8),
            np.ones(length),
            advantages=rng.normal(size=length),
            rollout_logprobs=np.full(length, -5.0),
            replay_experts=np.broadcast_to(np.array([[0, 3], [2, 1]]), (length, 2, 2)),
        )
        for length in (1, 2, 6, 7, 5, 4, 7, 1)[: 2 * microbatches]
    ]
    batch = pack_replay(rows, sequence_length=8, batch_multiple=2, model=config)
    with use_cpu_devices(4):
        mesh = compact_grug_mesh(expert_axis_size=2, context_axis_size=2, replica_axis_size=1)
        with jax.set_mesh(mesh):
            placed = put_batch(batch, mesh, microbatch_rows=2)

            def run(recipe, *, monitor=False):
                state = initialize_learner(Transformer.init(config, key=jax.random.key(42)), recipe)
                update = make_update(recipe, monitor=monitor)
                # Exercise accumulation into nonzero Adam and Muon moments.
                state, _ = update(state, placed)
                return update(state, placed)

            expected, device_metrics = run(learner)
            recipe = replace(learner, offload_optimizer=True)
            actual, host_metrics = run(recipe)
            assert all(x.sharding.memory_kind == "pinned_host" for x in jax.tree.leaves(actual.opt_state))
            jax.tree.map(np.testing.assert_array_equal, actual, expected)
            np.testing.assert_array_equal(host_metrics["grad_norm"], device_metrics["grad_norm"])
            np.testing.assert_allclose(host_metrics["loss"], device_metrics["loss"], rtol=1e-6, atol=1e-7)

            monitored, metrics = run(recipe, monitor=True)
            jax.tree.map(np.testing.assert_array_equal, monitored, actual)
            for key, expected_value in host_metrics.items():
                np.testing.assert_array_equal(metrics[key], expected_value)
            assert metrics["action_log_probs"].sharding == placed.loss_mask.sharding
            assert metrics["nonfinite_loss"].sharding == placed.loss_mask.sharding
            assert int(metrics["nonfinite_loss_tokens"]) == int(metrics["nonfinite_grad"]) == 0
            assert int(metrics["replayed_tokens"]) == sum(len(row.loss_mask) for row in rows)
            assert 0 < float(metrics["policy_entropy"]) <= np.log(config.vocab_size)

            # A single pass still normalizes globally over unequal response lengths.
            if microbatches == 2:
                single = put_batch(batch, mesh, microbatch_rows=len(rows))
                update = make_update(recipe, monitor=True)
                model = Transformer.init(config, key=jax.random.key(42))
                _, accumulated = update(initialize_learner(model, recipe), placed)
                model = Transformer.init(config, key=jax.random.key(42))
                _, direct = update(initialize_learner(model, recipe), single)
                assert int(direct["step"]) == 1
                assert int(direct["loss_tokens"]) == sum(len(row.loss_mask) for row in rows)
                np.testing.assert_array_equal(direct["dropped"], accumulated["dropped"])
                np.testing.assert_allclose(direct["loss"], accumulated["loss"], rtol=1e-6, atol=1e-7)
                np.testing.assert_allclose(direct["policy_entropy"], accumulated["policy_entropy"], rtol=1e-6)
                np.testing.assert_array_equal(
                    np.asarray(direct["action_log_probs"]).reshape(batch.loss_mask.shape),
                    np.asarray(accumulated["action_log_probs"]).reshape(batch.loss_mask.shape),
                )

                # A NaN behavior score corrupts one token's loss term, and through it every gradient.
                position = tuple(np.argwhere(batch.loss_mask > 0)[3])
                behavior = np.array(batch.rollout_logprobs)
                behavior[position] = np.nan
                poisoned = put_batch(batch._replace(rollout_logprobs=behavior), mesh, microbatch_rows=2)
                model = Transformer.init(config, key=jax.random.key(42))
                _, faulty = update(initialize_learner(model, recipe), poisoned)
                flags = np.asarray(faulty["nonfinite_loss"]).reshape(batch.loss_mask.shape)
                assert [tuple(index) for index in np.argwhere(flags)] == [position]
                assert int(faulty["nonfinite_loss_tokens"]) == 1 and int(faulty["nonfinite_grad"]) > 0
                assert np.isnan(float(faulty["loss"]))
