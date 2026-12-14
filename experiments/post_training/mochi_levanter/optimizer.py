# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""MuonH settings shared by the SkyRL driver and its isolated Hero processes."""

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class MuonHSettings:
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
