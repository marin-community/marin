# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol, Self, runtime_checkable

import optax

from levanter.optim.config import AdamConfig, OptimizerConfig


@runtime_checkable
class SupportsTokenUpdateScale(Protocol):
    """An update tree that can scale updates for selected vocabulary IDs.

    Scale each parameter once: a model with tied input and output embeddings must scale its shared
    matrix a single time, or those rows receive ``multiplier`` squared.
    """

    def scale_token_updates(self, token_ids: Sequence[int], multiplier: float) -> Self: ...


@OptimizerConfig.register_subclass("adam_special_token_scaled")
@dataclass(frozen=True, kw_only=True)
class SpecialTokenScaledAdamConfig(AdamConfig):
    """Multiply selected embedding and LM-head updates after the Adam step.

    The multiplier applies to Adam's normalized step, before weight decay and update clipping. Weight
    decay is therefore the same for every row, and ``update_rms_clipping`` or ``clip_update_norm``
    sees the scaled rows.
    """

    token_ids: tuple[int, ...]
    multiplier: float

    def __post_init__(self):
        super().__post_init__()
        if not self.token_ids or len(set(self.token_ids)) != len(self.token_ids):
            raise ValueError("token_ids must be nonempty and unique")
        if self.multiplier <= 0:
            raise ValueError(f"multiplier must be positive, got {self.multiplier}")

    def _preconditioner(self) -> optax.GradientTransformation:
        adam = super()._preconditioner()

        def update(updates, state, params=None):
            updates, state = adam.update(updates, state, params)
            if not isinstance(updates, SupportsTokenUpdateScale):
                raise ValueError(f"{type(updates).__name__} does not support special-token update scaling")
            return updates.scale_token_updates(self.token_ids, self.multiplier), state

        # Reusing Adam's init keeps the optimizer state identical to plain Adam's.
        return optax.GradientTransformation(adam.init, update)
