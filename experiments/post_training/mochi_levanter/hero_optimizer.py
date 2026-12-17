# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Build Hero optimizers in the JAX process, keeping the SkyRL driver independent of JAX."""

from experiments.grug.moe_hero_ep.optimizer import ExpertNormalization, GrugMoeMuonHConfig
from experiments.post_training.mochi_levanter.optimizer import MuonHSettings


def hero_optimizer(settings: MuonHSettings) -> GrugMoeMuonHConfig:
    """Build the constant-rate Mochi update. The learner places optimizer state separately."""
    return GrugMoeMuonHConfig(
        learning_rate=settings.learning_rate,
        adam_lr=settings.adam_lr,
        beta1=settings.beta1,
        beta2=settings.beta2,
        momentum=settings.momentum,
        nesterov=settings.nesterov,
        backend_steps=settings.backend_steps,
        epsilon=settings.epsilon,
        muon_epsilon=settings.muon_epsilon,
        weight_decay=0.0,
        warmup=0,
        lr_schedule="constant",
        expert_normalization=ExpertNormalization(settings.expert_normalization),
    )
