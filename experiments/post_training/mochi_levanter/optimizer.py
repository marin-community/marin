# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""MuonH settings shared by the SkyRL driver and its isolated Hero processes."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal


@dataclass(frozen=True)
class MuonHSettings:
    """The resolved Mochi recipe crossing from the SkyRL driver to the learner."""

    learning_rate: float
    adam_lr: float
    beta1: float
    beta2: float
    momentum: float
    nesterov: bool
    backend_steps: int
    epsilon: float
    muon_epsilon: float
    offload_momentum: bool
    expert_normalization: Literal["all_experts", "per_expert"]

    def __post_init__(self):
        if self.expert_normalization not in ("all_experts", "per_expert"):
            raise ValueError(f"Unknown expert normalization {self.expert_normalization!r}")
        if not isinstance(self.offload_momentum, bool):
            raise TypeError("MuonH offload_momentum must be a bool")


def learner_optimizer(optimizer: Mapping[str, Any]) -> MuonHSettings:
    """Translate the Mochi recipe before launching the JAX workers."""
    if (
        optimizer["scheduler"] != "constant_with_warmup"
        or optimizer["num_warmup_steps"] != 0
        or optimizer.get("lr_warmup_steps_ratio")
    ):
        raise ValueError("The native Mochi learner requires a constant learning rate without warmup")
    if optimizer["optimizer"] != "MuonH" or optimizer["max_grad_norm"] != 0 or optimizer["weight_decay"] != 0:
        raise ValueError("Expected unclipped MuonH without weight decay")
    beta1, beta2 = optimizer["adam_betas"]
    return MuonHSettings(learning_rate=optimizer["lr"], beta1=beta1, beta2=beta2, **optimizer["optimizer_kwargs"])
