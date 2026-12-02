# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass

import draccus
import equinox as eqx
import haliax as hax
import jax
import jax.numpy as jnp
import numpy as np

import levanter.tracker
from levanter.grug.sharding import compact_grug_mesh
from levanter.models.snowball import SnowballConfig
from levanter.optim.config import AdamConfig, OptimizerConfig
from levanter.optim.special_token_scale import SpecialTokenScaledAdamConfig
from levanter.tracker.helpers import log_optimizer_hyperparams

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
ADAM = dict(learning_rate=0.5, weight_decay=0.0, warmup=0.0, lr_schedule="constant", max_grad_norm=None)
SCALED = SpecialTokenScaledAdamConfig(**ADAM, token_ids=(30, 31), multiplier=4.0)


def test_scaled_optimizer_multiplies_only_special_token_updates_and_keeps_base_state(monkeypatch):
    optimizer = SCALED.build(10)
    with jax.set_mesh(compact_grug_mesh()):
        params = eqx.filter(MODEL_CONFIG.build(hax.Axis("vocab", 32), key=jax.random.key(0)), eqx.is_inexact_array)
        state = optimizer.init(params)
        # Checkpoints and resumes see the same optimizer state as plain Adam.
        assert jax.tree.structure(state) == jax.tree.structure(AdamConfig(**ADAM).build(10).init(params))
        grads = jax.tree.map(jnp.ones_like, params)
        # The trainer passes extra keyword arguments to update.
        updates, state = optimizer.update(grads, state, params, obj_fn=None, loss=jnp.array(1.0))

    # Adam's first step with unit gradients moves every element by -lr; the special rows move 4x that.
    expected = np.full((32, 16), -0.5)
    expected[30:] *= 4
    np.testing.assert_allclose(updates.transformer.token_embed, expected, rtol=1e-5)
    np.testing.assert_allclose(updates.transformer.output_proj, expected.T, rtol=1e-5)
    np.testing.assert_allclose(updates.transformer.blocks[0].mlp.router, -0.5, rtol=1e-5)

    logged: dict = {}
    monkeypatch.setattr(levanter.tracker, "log", lambda metrics, step=None, commit=None: logged.update(metrics))
    log_optimizer_hyperparams(state, prefix="optim")
    assert logged["optim/learning_rate"] == 0.5


@dataclass(frozen=True)
class _OptimizerField:
    optimizer: OptimizerConfig


def test_scaled_optimizer_round_trips_through_draccus_parse(tmp_path):
    """Launchers write TrainLmConfig to a file that the training pod parses with draccus.parse."""
    config = _OptimizerField(SCALED)
    path = tmp_path / "config.yaml"
    path.write_text(draccus.dump(config))
    assert draccus.parse(_OptimizerField, str(path), args=[]) == config
