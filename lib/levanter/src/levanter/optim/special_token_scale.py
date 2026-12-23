# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Mapping
from typing import Protocol, Self, runtime_checkable

import optax


@runtime_checkable
class SupportsTokenUpdateScale(Protocol):
    """An update tree that can scale updates for selected vocabulary IDs.

    Scale each parameter once: a model with tied input and output embeddings must scale its shared
    matrix a single time, or those rows receive the multiplier squared.
    """

    def scale_token_updates(self, multipliers: Mapping[int, float]) -> Self: ...


def with_token_lr_multipliers(
    optimizer: optax.GradientTransformation, multipliers: Mapping[int, float]
) -> optax.GradientTransformation:
    """Multiply the final updates of selected vocabulary IDs by their multipliers; other IDs keep 1.0.

    The scale applies after the whole optimizer, so it multiplies the step the optimizer would take,
    including any weight decay or update clipping inside it. It is stateless: the optimizer state is
    ``optimizer``'s own, so checkpoints and learning-rate logging are unchanged. An empty mapping returns
    ``optimizer`` itself.
    """
    if not multipliers:
        return optimizer
    if any(multiplier <= 0 for multiplier in multipliers.values()):
        raise ValueError(f"token learning-rate multipliers must be positive, got {dict(multipliers)}")

    inner = optax.with_extra_args_support(optimizer)

    def update(updates, state, params=None, **extra_args):
        updates, state = inner.update(updates, state, params, **extra_args)
        if not isinstance(updates, SupportsTokenUpdateScale):
            raise ValueError(f"{type(updates).__name__} does not support token learning-rate multipliers")
        return updates.scale_token_updates(multipliers), state

    return optax.GradientTransformationExtraArgs(inner.init, update)
