# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace

import jax
import numpy as np
import optax
import pytest
from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec

from experiments.grug.moe_hero_ep.optimizer import ExpertNormalization, GrugMoeMuonHConfig
from experiments.post_training.mochi_levanter.hero_optimizer import hero_optimizer
from experiments.post_training.mochi_levanter.optimizer import learner_optimizer


@pytest.fixture
def recipe():
    return dict(
        scheduler="constant_with_warmup",
        num_warmup_steps=0,
        optimizer="MuonH",
        lr=0.03,
        weight_decay=0.0,
        max_grad_norm=0.0,
        adam_betas=(0.8, 0.97),
        optimizer_kwargs=dict(
            adam_lr=0.004,
            momentum=0.92,
            nesterov=False,
            backend_steps=3,
            epsilon=1e-5,
            muon_epsilon=1e-4,
            offload_momentum=True,
            expert_normalization="per_expert",
        ),
    )


def test_nondefault_skyrl_recipe_matches_native_updates_and_optimizer_slots(recipe):
    settings = learner_optimizer(recipe)
    assert settings.offload_momentum
    # Use the CPU Newton-Schulz path for both optimizers.
    translated = replace(hero_optimizer(settings), use_syrk=False)
    expected = GrugMoeMuonHConfig(
        learning_rate=0.03,
        adam_lr=0.004,
        momentum=0.92,
        nesterov=False,
        backend_steps=3,
        beta1=0.8,
        beta2=0.97,
        epsilon=1e-5,
        muon_epsilon=1e-4,
        weight_decay=0.0,
        warmup=0,
        lr_schedule="constant",
        expert_normalization=ExpertNormalization.PER_EXPERT,
        use_syrk=False,
    )

    rng = np.random.default_rng(13309)
    mesh = Mesh(np.asarray(jax.devices("cpu")[:1]), ("expert",), axis_types=(AxisType.Explicit,))

    def values(shape):
        return jax.device_put(rng.standard_normal(shape, dtype=np.float32), NamedSharding(mesh, PartitionSpec()))

    with jax.set_mesh(mesh):
        # Exercise Adam on the router, MuonH on a bank with unequal expert norms and AdamH on the head.
        params = {
            "mlp": {"router": values((2, 8, 3)), "expert_mlp": {"w_gate": values((2, 3, 8, 4))}},
            "output_proj": values((8, 11)),
        }
        gradients = [jax.tree.map(lambda p: values(p.shape), params) for _ in range(3)]

        def train(config):
            opt = config.build(len(gradients))
            weights, state = params, opt.init(params)
            for grad in gradients:
                updates, state = opt.update(grad, state, weights)
                weights = optax.apply_updates(weights, updates)
            return weights, state

        jax.tree.map(np.testing.assert_array_equal, train(translated), train(expected))


@pytest.mark.parametrize("override", [{"num_warmup_steps": 5}, {"lr_warmup_steps_ratio": 0.1}, {"scheduler": "cosine"}])
def test_native_learner_rejects_schedule_drift(recipe, override):
    with pytest.raises(ValueError, match="constant"):
        learner_optimizer(recipe | override)
