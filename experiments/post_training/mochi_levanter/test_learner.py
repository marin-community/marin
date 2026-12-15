# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace

import jax
import jax.numpy as jnp
import jmp
import numpy as np
import pytest
from jax.sharding import AxisType, Mesh
from levanter.grug.attention import AttentionMask
from levanter.grug.sharding import compact_grug_mesh
from levanter.testing.devices import use_cpu_devices, use_test_devices

from experiments.grug.moe_hero_ep.model import GrugModelConfig, Transformer
from experiments.grug.moe_hero_ep.optimizer import GrugMoeMuonHConfig
from experiments.post_training.mochi_levanter.benchmark import _full_attention_reference, _warm_and_reset
from experiments.post_training.mochi_levanter.learner import (
    LearnerConfig,
    Objective,
    _compute_model,
    batch_gradients,
    initialize_learner,
    loss_totals,
    make_update,
    put_batch,
)
from experiments.post_training.mochi_levanter.objective import PolicyConfig
from experiments.post_training.mochi_levanter.replay import ReplayRow, pack_replay


def test_loss_totals_keep_exact_action_count_and_fractional_weights():
    totals = jax.jit(loss_totals)
    count = 2**24 + 1
    _, actions = totals(jnp.ones(count, dtype=jnp.float32))
    assert int(actions) == count
    weight, actions = totals(jnp.array([0.5, 0.0, 0.25]))
    assert float(weight) == 0.75
    assert int(actions) == 2


def test_offline_ppo_requires_every_layer_only_for_scored_actions():
    model = GrugModelConfig(vocab_size=32, num_layers=2, num_experts=4, num_experts_per_token=2)
    row = ReplayRow(
        tokens=np.array([1, 2, 3, 4, 5]),
        loss_mask=np.array([1, 0, 1]),
        advantages=np.array([1.0, 0.0, -1.0]),
        rollout_logprobs=np.array([-1.0, 0.0, -2.0]),
        replay_experts=np.array([[[0, 1], [2, 3]], [[1, 3], [0, 0]], [[2, 0], [1, 3]]]),
    )
    with use_cpu_devices(1):
        mesh = compact_grug_mesh()
        batch = pack_replay([row], sequence_length=8, batch_multiple=1, model=model)
        placed = put_batch(batch, mesh, microbatch_rows=1)
        assert placed.replay_experts is not None
        np.testing.assert_array_equal(placed.replay_experts[0, 0, 1:4], row.replay_experts)

        scored = replace(row, loss_mask=np.ones(3))
        batch = pack_replay([scored], sequence_length=8, batch_multiple=1, model=model)
        with pytest.raises(ValueError, match="Missing expert routes"):
            put_batch(batch, mesh, microbatch_rows=1)


@pytest.mark.multidevice
def test_layerwise_cast_matches_full_bf16_cast_with_replayed_and_native_routes():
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
        attention_implementation="reference",
        moe_implementation="fixed_all_to_all",
    )
    precision = jmp.get_policy("params=float32,compute=bfloat16,output=bfloat16")
    with use_cpu_devices(4):
        mesh = compact_grug_mesh(expert_axis_size=2, context_axis_size=2, replica_axis_size=1)
        with jax.set_mesh(mesh):
            params = Transformer.init(config, key=jax.random.key(7))
            tokens = jnp.arange(16, dtype=jnp.int32).reshape(2, 8)
            mask = AttentionMask.causal().with_segment_ids(jnp.zeros_like(tokens))
            routes = jnp.zeros((2, 8, 2, 2), jnp.int32).at[:, 3:7].set(jnp.array([[1, 2], [3, 0]]))

            def run(cast):
                def loss(weights):
                    return cast(weights).next_token_loss(tokens, None, mask=mask, replay_experts=routes)

                return jax.jit(jax.value_and_grad(loss))(params)

            expected = run(precision.cast_to_compute)
            actual = run(_compute_model)
            jax.tree.map(np.testing.assert_array_equal, actual, expected)


@pytest.mark.timeout(180)
@pytest.mark.multidevice
@pytest.mark.parametrize(
    ("objective", "context", "offload"),
    [
        (Objective.NEXT_TOKEN, 2, False),
        (Objective.PPO, 2, False),
        (Objective.NEXT_TOKEN, 8, True),
        (Objective.PPO, 8, True),
    ],
)
def test_one_update_across_context_shards_and_uneven_microbatches(objective, context, offload):
    config = GrugModelConfig(
        vocab_size=128,
        hidden_dim=32,
        latent_dim=16,
        intermediate_dim=16,
        shared_expert_intermediate_dim=16,
        num_experts=2 * context,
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
        objective,
        PolicyConfig(temperature=0.7),
        GrugMoeMuonHConfig(learning_rate=0.001, warmup=0, lr_schedule="constant", use_syrk=False),
        2,
        offload,
    )
    rng = np.random.default_rng(17)
    rows = []
    for length in (1, 2, 7, 6):
        tokens = rng.integers(0, config.vocab_size, size=8)
        mask = np.ones(length)
        if objective is Objective.PPO:
            rows.append(
                ReplayRow(
                    tokens,
                    mask,
                    advantages=rng.normal(size=length),
                    rollout_logprobs=np.full(length, -5.0),
                    replay_experts=np.broadcast_to(np.array([[1, 3], [0, 2]]), (length, 2, 2)),
                )
            )
        else:
            rows.append(ReplayRow(tokens, mask))
    batch = pack_replay(rows, sequence_length=8, batch_multiple=2, model=config)
    with use_test_devices(2 * context) as devices:
        mesh = Mesh(
            np.asarray(devices).reshape(1, 1, 2, context, 1),
            ("replica_dcn", "data", "expert", "context", "model"),
            axis_types=(AxisType.Explicit,) * 5,
        )
        with jax.set_mesh(mesh):
            model = Transformer.init(config, key=jax.random.key(42))
            original = np.array(model.output_proj)
            bias = np.array(model.stacked_blocks.stacked.mlp.router_bias)
            state = initialize_learner(model, learner)
            placed = put_batch(batch, mesh, microbatch_rows=2)
            unchecked = Transformer.init(replace(config, report_capacity_overflow=False), key=jax.random.key(42))
            with pytest.raises(ValueError, match="report_capacity_overflow"):
                batch_gradients(unchecked, placed, learner)
            # The diagnostic must leave both donated inputs usable for the real update.
            reference = _full_attention_reference(state.params, placed, learner)
            update = make_update(learner).lower(state, placed).compile()
            if offload:
                state, snapshot, warmup = _warm_and_reset(state, placed, update, learner, None)
                np.testing.assert_array_equal(state.params.output_proj, original)
            updated, metrics = update(state, placed)
            if offload:
                assert warmup["loss"] == float(metrics["loss"])
                assert warmup["grad_norm"] == float(metrics["grad_norm"])
                if objective is Objective.PPO:
                    control = snapshot.restore(replace(learner, objective=Objective.NEXT_TOKEN))
                    assert int(control.step) == 0
                    np.testing.assert_array_equal(control.params.output_proj, original)
                    assert not np.array_equal(updated.params.output_proj, original)
            assert reference["targets"] == int(metrics["loss_tokens"])
            np.testing.assert_allclose(reference["loss"], metrics["loss"], rtol=1e-6, atol=1e-7)
            np.testing.assert_allclose(reference["grad_norm"], metrics["grad_norm"], rtol=1e-6, atol=1e-7)
            assert int(updated.step) == 1
            np.testing.assert_array_equal(updated.params.stacked_blocks.stacked.mlp.router_bias, bias)
            assert np.isfinite(float(metrics["loss"])) and 0 < float(metrics["grad_norm"]) < np.inf
            assert int(metrics["loss_tokens"]) == 16
            assert np.any(np.asarray(updated.params.output_proj) != original)
            np.testing.assert_array_equal(metrics["dropped"], 0)
