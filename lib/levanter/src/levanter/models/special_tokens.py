# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

"""Start chat special tokens from ordinary-token LM-head columns and train them faster."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol, Self, runtime_checkable

import optax


@dataclass(frozen=True)
class SpecialTokenInit:
    """Reseed special-token LM-head columns from anchor tokens and scale their updates.

    Pretraining rarely predicts chat special tokens, so their LM-head columns start near noise.
    When ``train_lm`` loads pretrained weights (not when it resumes), each ``token_ids`` column of
    the LM head is copied from the matching ``anchor_ids`` column; input embeddings are kept. Every
    step multiplies the optimizer updates of those tokens' embedding rows and LM-head columns by
    ``update_multiplier``, after the optimizer's normalization.
    """

    token_ids: tuple[int, ...]
    anchor_ids: tuple[int, ...]
    update_multiplier: float

    def __post_init__(self):
        if not self.token_ids or len(set(self.token_ids)) != len(self.token_ids):
            raise ValueError("token_ids must be nonempty and unique")
        if len(self.anchor_ids) != len(self.token_ids):
            raise ValueError("each special token needs exactly one anchor token")
        if set(self.anchor_ids) & set(self.token_ids):
            raise ValueError("anchor tokens must not be reseeded themselves")
        if self.update_multiplier <= 0:
            raise ValueError(f"update_multiplier must be positive, got {self.update_multiplier}")


@runtime_checkable
class SupportsSpecialTokenInit(Protocol):
    """An LM whose vocabulary rows of the embedding and LM head can be reseeded and rescaled.

    ``scale_token_updates`` is called on an update pytree with the model's structure.
    """

    def with_lm_head_columns_from(self, token_ids: Sequence[int], anchor_ids: Sequence[int]) -> Self: ...

    def scale_token_updates(self, token_ids: Sequence[int], multiplier: float) -> Self: ...


def reseed_special_tokens(model, init: SpecialTokenInit):
    if not isinstance(model, SupportsSpecialTokenInit):
        raise ValueError(f"{type(model).__name__} does not support special-token initialization")
    return model.with_lm_head_columns_from(init.token_ids, init.anchor_ids)


def special_token_update_scaling(init: SpecialTokenInit) -> optax.GradientTransformation:
    """An optimizer stage that scales the special tokens' embedding and LM-head updates."""

    def init_state(params):
        del params
        return optax.EmptyState()

    def update(updates, state, params=None):
        del params
        if not isinstance(updates, SupportsSpecialTokenInit):
            raise ValueError(f"{type(updates).__name__} does not support special-token update scaling")
        return updates.scale_token_updates(init.token_ids, init.update_multiplier), state

    return optax.GradientTransformation(init_state, update)
