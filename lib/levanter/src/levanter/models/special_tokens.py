# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

"""Scale optimizer updates for chat special tokens."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol, Self, runtime_checkable

import optax


@dataclass(frozen=True)
class SpecialTokenUpdateScale:
    """Scale the listed tokens' embedding and LM-head updates after the base optimizer."""

    token_ids: tuple[int, ...]
    multiplier: float

    def __post_init__(self):
        if not self.token_ids or len(set(self.token_ids)) != len(self.token_ids):
            raise ValueError("token_ids must be nonempty and unique")
        if self.multiplier <= 0:
            raise ValueError(f"multiplier must be positive, got {self.multiplier}")


@runtime_checkable
class SupportsTokenUpdateScale(Protocol):
    """An update pytree, with its model's structure, whose vocabulary rows can be rescaled."""

    def scale_token_updates(self, token_ids: Sequence[int], multiplier: float) -> Self: ...


def special_token_update_scaling(scale: SpecialTokenUpdateScale) -> optax.GradientTransformation:
    """An optimizer stage that scales the special tokens' embedding and LM-head updates."""

    def init_state(params):
        del params
        return optax.EmptyState()

    def update(updates, state, params=None):
        del params
        if not isinstance(updates, SupportsTokenUpdateScale):
            raise ValueError(f"{type(updates).__name__} does not support special-token update scaling")
        return updates.scale_token_updates(scale.token_ids, scale.multiplier), state

    return optax.GradientTransformation(init_state, update)
