# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
from dataclasses import replace

import jax
import numpy as np
import pytest
from levanter.grug.sharding import compact_grug_mesh
from levanter.testing.devices import use_test_devices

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
from experiments.post_training.mochi_levanter.recovery import (
    ContinuationCheck,
    restore_learner,
    save_learner,
    state_digest,
)
from experiments.post_training.mochi_levanter.replay import ReplayRow, pack_replay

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
            update = make_update(learner, monitor=True).lower(state, placed).compile()
            state, _ = update(state, placed)
            path = save_learner(str(tmp_path / "native"), state, provenance=provenance)
            # Use a different policy signal for the batch admitted after the save.
            next_batch = placed._replace(advantages=-placed.advantages)
            yield ContinuationCheck(path, learner, provenance), state, next_batch, update


@pytest.mark.parametrize("score_layout", ["global", "worker"])
def test_ppo_continues_bitwise_from_committed_offloaded_state(checkpoint, tmp_path, score_layout):
    check, state, batch, compiled = checkpoint

    def update(state, batch):
        updated, metrics = compiled(state, batch)
        if score_layout == "worker":
            # TrainingWorker supplies one rank's local scores on both executions.
            metrics["action_log_probs"] = metrics["action_log_probs"].addressable_data(0)
        return updated, metrics

    model = state.params.config
    mesh = state.params.output_proj.sharding.mesh
    duplicate = jax.tree.map(lambda x: jax.device_put(x, x.sharding, may_alias=False), state)
    assert state_digest(duplicate) == state_digest(state)
    expected, reference_metrics = update(state, batch)
    repeated, metrics = update(duplicate, batch)
    assert state_digest(repeated) == state_digest(expected)
    continued, replay_metrics = check.verify(repeated, metrics, batch=batch, update=update)
    assert all(leaf.is_deleted() for leaf in jax.tree.leaves(repeated))
    assert all(leaf.sharding.memory_kind == "pinned_host" for leaf in jax.tree.leaves(continued.opt_state))
    assert int(continued.step) == 2
    assert state_digest(continued) == state_digest(expected)
    for key in ("loss", "grad_norm", "step", "action_log_probs"):
        np.testing.assert_array_equal(replay_metrics[key], reference_metrics[key])
    with pytest.raises(ValueError, match="provenance"):
        restore_learner(check.path, mesh, check.config, provenance={"input": "other"}, model_config=model)
    with pytest.raises(ValueError, match="provenance"):
        restore_learner(
            check.path,
            mesh,
            check.config,
            provenance=check.provenance,
            model_config=replace(model, capacity_factor=1.375),
        )
    metadata_path = tmp_path / "native" / "metadata.json"
    metadata = json.loads(metadata_path.read_text())
    metadata["state_sha256"] = state_digest(expected)
    metadata_path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="differs from committed"):
        restore_learner(check.path, mesh, check.config, provenance=check.provenance, model_config=model)


@pytest.mark.parametrize("difference", ["state", "loss", "grad_norm", "action_log_probs"])
def test_learner_rejects_divergent_continuation(checkpoint, difference):
    check, state, batch, update = checkpoint
    result, metrics = update(state, batch)
    if difference == "state":
        result = replace(result, pending_qb_betas=result.pending_qb_betas + 1)
    else:
        # Change only the last shard for the distributed score tensor.
        value = metrics[difference]
        index = (-1,) * value.ndim
        changed = np.array(value, copy=True)
        changed[index] = np.nextafter(changed[index], np.float32(np.inf))
        metrics[difference] = jax.device_put(changed, value.sharding)
    with pytest.raises(RuntimeError, match="Continuation diverged"):
        check.verify(result, metrics, batch=batch, update=update)
