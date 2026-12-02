# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

"""Scale optimizer updates for chat special tokens."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol, Self, runtime_checkable

import optax

from levanter.optim.config import AdamConfig, OptimizerConfig


@runtime_checkable
class SupportsTokenUpdateScale(Protocol):
    """An update pytree, with its model's structure, whose vocabulary rows can be rescaled."""

    def scale_token_updates(self, token_ids: Sequence[int], multiplier: float) -> Self: ...


@OptimizerConfig.register_subclass("adam_special_token_scaled")
@dataclass(frozen=True, kw_only=True)
class SpecialTokenScaledAdamConfig(AdamConfig):
    """Adam that scales the listed tokens' embedding and LM-head updates by ``multiplier``.

    The scale applies after Adam's normalization, so it raises those rows' effective learning rate.
    It subclasses ``AdamConfig`` rather than wrapping an ``OptimizerConfig`` field: draccus expands
    every registered optimizer's fields into command-line flags, so an optimizer nested inside an
    optimizer expands without end.
    """

    token_ids: tuple[int, ...]
    multiplier: float

    def __post_init__(self):
        if not self.token_ids or len(set(self.token_ids)) != len(self.token_ids):
            raise ValueError("token_ids must be nonempty and unique")
        if self.multiplier <= 0:
            raise ValueError(f"multiplier must be positive, got {self.multiplier}")

    def build(self, num_train_steps: int) -> optax.GradientTransformationExtraArgs:
        # The scale is stateless, so the optimizer keeps Adam's state unchanged: hyperparameter
        # logging and checkpoint structure are the same as for plain Adam.
        adam = optax.with_extra_args_support(super().build(num_train_steps))

        def update(updates, state, params=None, **extra_args):
            updates, state = adam.update(updates, state, params, **extra_args)
            if not isinstance(updates, SupportsTokenUpdateScale):
                raise ValueError(f"{type(updates).__name__} does not support special-token update scaling")
            return updates.scale_token_updates(self.token_ids, self.multiplier), state

        return optax.GradientTransformationExtraArgs(adam.init, update)
