# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

"""Scale optimizer updates for chat special tokens."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol, Self, runtime_checkable

import optax

from levanter.optim.config import OptimizerConfig


@runtime_checkable
class SupportsTokenUpdateScale(Protocol):
    """An update pytree, with its model's structure, whose vocabulary rows can be rescaled."""

    def scale_token_updates(self, token_ids: Sequence[int], multiplier: float) -> Self: ...


@OptimizerConfig.register_subclass("special_token_scaled")
@dataclass(frozen=True, kw_only=True)
class SpecialTokenScaledConfig(OptimizerConfig):
    """Run ``base``, then scale the listed tokens' embedding and LM-head updates by ``multiplier``.

    The scale applies after the base optimizer's normalization, so it raises those rows' effective
    learning rate. Only ``base``'s hyperparameters and schedule apply; this config's inherited
    ones are unused.
    """

    base: OptimizerConfig
    token_ids: tuple[int, ...]
    multiplier: float

    def __post_init__(self):
        if not self.token_ids or len(set(self.token_ids)) != len(self.token_ids):
            raise ValueError("token_ids must be nonempty and unique")
        if self.multiplier <= 0:
            raise ValueError(f"multiplier must be positive, got {self.multiplier}")

    def build(self, num_train_steps: int) -> optax.GradientTransformation:
        return optax.chain(self.base.build(num_train_steps), self._scale_updates())

    def _scale_updates(self) -> optax.GradientTransformation:
        def init_state(params):
            del params
            return optax.EmptyState()

        def update(updates, state, params=None):
            del params
            if not isinstance(updates, SupportsTokenUpdateScale):
                raise ValueError(f"{type(updates).__name__} does not support special-token update scaling")
            return updates.scale_token_updates(self.token_ids, self.multiplier), state

        return optax.GradientTransformation(init_state, update)
