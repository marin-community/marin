# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

from dataclasses import asdict, dataclass, replace

import draccus
import equinox as eqx
import haliax as hax
import jax
import jax.numpy as jnp
import numpy as np

from levanter.grug.sharding import compact_grug_mesh
from levanter.models.snowball import SnowballConfig
from levanter.optim.config import AdamConfig, OptimizerConfig
from levanter.optim.special_token_scale import SpecialTokenScaledAdamConfig
from levanter.tracker import current_tracker, log_optimizer_hyperparams
from levanter.tracker.tracker import DictTracker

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
ADAM = AdamConfig(learning_rate=0.5, weight_decay=0.1, warmup=0.0, lr_schedule="constant", max_grad_norm=None)
SCALED = SpecialTokenScaledAdamConfig(**asdict(ADAM), token_ids=(1, 30), multiplier=4.0)


def test_scaled_adam_step_scales_token_updates_and_preserves_state_layout():
    optimizer = SCALED.build(10)
    with jax.set_mesh(compact_grug_mesh()):
        model = MODEL_CONFIG.build(hax.Axis("vocab", MODEL_CONFIG.vocab_size), key=jax.random.key(0))
        params = eqx.filter(model, eqx.is_inexact_array)
        state = optimizer.init(params)
        grads = jax.tree.map(jnp.ones_like, params)
        # The trainer passes extra keyword arguments to update.
        updates, state = optimizer.update(grads, state, params, obj_fn=None, loss=jnp.array(1.0))
        assert jax.tree.structure(state) == jax.tree.structure(ADAM.build(10).init(params))

    # Unit gradients give an Adam step of approximately 1. Only that step is scaled; weight decay is not.
    adam_step = np.ones((MODEL_CONFIG.vocab_size, MODEL_CONFIG.hidden_dim))
    adam_step[list(SCALED.token_ids)] *= SCALED.multiplier

    def expected(step, param):
        return -ADAM.learning_rate * (step + ADAM.weight_decay * np.asarray(param))

    transformer, updated = params.transformer, updates.transformer
    np.testing.assert_allclose(updated.token_embed, expected(adam_step, transformer.token_embed), rtol=1e-5)
    np.testing.assert_allclose(updated.output_proj, expected(adam_step.T, transformer.output_proj), rtol=1e-5)
    router = transformer.blocks[0].mlp.router
    np.testing.assert_allclose(updated.blocks[0].mlp.router, expected(1.0, router), rtol=1e-5)

    tracker = DictTracker()
    with current_tracker(tracker):
        log_optimizer_hyperparams(state, prefix="optim")
    assert tracker.metrics["optim/learning_rate"] == ADAM.learning_rate


def test_update_clipping_bounds_the_scaled_token_updates():
    clip = 1.0
    optimizer = replace(SCALED, weight_decay=0.0, update_rms_clipping=clip).build(10)
    with jax.set_mesh(compact_grug_mesh()), current_tracker(DictTracker()):
        model = MODEL_CONFIG.build(hax.Axis("vocab", MODEL_CONFIG.vocab_size), key=jax.random.key(0))
        params = eqx.filter(model, eqx.is_inexact_array)
        grads = jax.tree.map(jnp.ones_like, params)
        updates, _ = optimizer.update(grads, optimizer.init(params), params, obj_fn=None, loss=jnp.array(1.0))

    # The 4x rows lift the block's RMS above the clip, so the clip rescales the whole block back to it.
    # Scaling after the clip would leave the block at about 1.39x the clip.
    for update in (updates.transformer.token_embed, updates.transformer.output_proj):
        step = np.asarray(update) / -ADAM.learning_rate
        np.testing.assert_allclose(np.sqrt(np.mean(step**2)), clip, rtol=1e-5)
    embed_step = np.asarray(updates.transformer.token_embed) / -ADAM.learning_rate
    np.testing.assert_allclose(embed_step[1] / embed_step[0], SCALED.multiplier, rtol=1e-5)


@dataclass(frozen=True)
class _OptimizerField:
    optimizer: OptimizerConfig


def test_scaled_optimizer_round_trips_through_draccus_parse(tmp_path):
    config = _OptimizerField(SCALED)
    path = tmp_path / "config.yaml"
    path.write_text(draccus.dump(config))
    assert draccus.parse(_OptimizerField, str(path), args=[]) == config
