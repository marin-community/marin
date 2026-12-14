# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Frozen inputs for the reduced Mochi PPO comparison, shared across Python environments."""

from typing import NamedTuple

import numpy as np

from experiments.post_training.mochi_levanter.optimizer import MuonHSettings

# Match the Mochi RL preset. Use separate rates for Adam and the hyperball groups.
OPTIMIZER = MuonHSettings(
    learning_rate=1e-5,
    adam_lr=2.307692307692308e-6,
    beta1=0.9,
    beta2=0.95,
    momentum=0.95,
    nesterov=True,
    backend_steps=5,
    epsilon=1e-8,
    muon_epsilon=1e-8,
    offload_momentum=True,
    expert_normalization="all_experts",
)
TEMPERATURE = 0.7
STEPS = 3
GROUPS = ("router", "w_gate", "w_up", "w_down", "output_proj")


class FrozenBatch[Array](NamedTuple):
    tokens: Array
    mask: Array
    advantages: Array
    routes: Array
    behavior: Array
    candidates: Array
    hidden: Array
    bias: Array
    router: Array
    w_gate: Array
    w_up: Array
    w_down: Array
    output_proj: Array


def frozen_batch() -> FrozenBatch[np.ndarray]:
    """Unequal action counts, masked tool spans and non-native routes including expert zero."""
    rng = np.random.default_rng(13252)
    mask = np.array([[1, 1, 0, 0, 1, 1, 1, 1], [1, 0, 0, 0, 0, 1, 0, 1]], np.float32)
    tokens = rng.integers(0, 32, (2, 12), dtype=np.int32)
    actions = tokens[:, -mask.shape[1] :]

    def normal(*shape):
        return rng.standard_normal(shape, dtype=np.float32)

    routes = normal(*mask.shape, 4).argsort(-1)[..., :2].astype(np.int32)
    routes[mask == 0] = 0
    # Freeze a full behavior distribution. Force some sampled actions into the
    # clipped TIS regime while keeping their head scores self-consistent.
    logits = normal(*mask.shape, 32)
    np.put_along_axis(logits, actions[..., None], np.where(mask[..., None] > 0, -2.0, 0.0), axis=-1)
    logits[0, 1, actions[0, 1]] = 1.2
    logits[1, 0, actions[1, 0]] = 1.5
    behavior = logits - np.logaddexp.reduce(logits, axis=-1, keepdims=True)
    candidates = np.argsort(-behavior, axis=-1)[..., :8].astype(np.int32)
    return FrozenBatch(
        tokens,
        mask,
        normal(*mask.shape),
        routes[:, :, None],
        behavior,
        candidates,
        normal(2, 12, 16),
        normal(4),
        normal(16, 4) * 0.3,
        normal(4, 16, 8) * 0.2,
        normal(4, 16, 8) * 0.2,
        normal(4, 8, 16) * 0.25,
        normal(16, 32) * 0.2,
    )
