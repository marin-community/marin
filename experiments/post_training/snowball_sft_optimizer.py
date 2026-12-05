# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""MuonH with the update controls of Snowball SFT Experiment 6."""

from dataclasses import dataclass

import jax
import optax
from levanter.optim.config import OptimizerConfig
from levanter.optim.special_token_scale import SupportsTokenUpdateScale
from levanter.utils.jax_utils import leaf_key_paths

from experiments.grug.moe_hero_ep.optimizer import _EXPERT_BANK_SUFFIXES, BankOptimizer, GrugMoeMuonHConfig


def _scale_token_updates(token_ids: tuple[int, ...], multiplier: float) -> optax.GradientTransformation:
    def update(updates, state, params=None):
        del params
        if not isinstance(updates, SupportsTokenUpdateScale):
            raise ValueError(f"{type(updates).__name__} does not support special-token update scaling")
        return updates.scale_token_updates(token_ids, multiplier), state

    return optax.GradientTransformation(lambda params: optax.EmptyState(), update)


@OptimizerConfig.register_subclass("snowball_sft_muonh")
@dataclass(frozen=True, kw_only=True)
class SnowballSftMuonHConfig(GrugMoeMuonHConfig):
    """MuonH that clips the whole gradient and scales special-token updates.

    ``global_gradient_clip`` bounds the norm over every parameter before MuonH; ``max_grad_norm``
    would instead clip the muonh, adamh and adam groups separately. The multiplier applies to the
    finished update of the listed tokens' embedding rows and LM-head columns, after the learning
    rate.

    Snowball stores each layer's routed expert bank as a separate 3-D leaf and stacks the layers only
    in its forward pass, so ``bank_optimizer`` also routes those 3-D banks.
    """

    global_gradient_clip: float
    special_token_ids: tuple[int, ...]
    special_token_multiplier: float

    def __post_init__(self):
        super().__post_init__()
        if self.max_grad_norm is not None:
            raise ValueError("Set global_gradient_clip; max_grad_norm clips each parameter group separately")
        if self.global_gradient_clip <= 0 or self.special_token_multiplier <= 0:
            raise ValueError("global_gradient_clip and special_token_multiplier must be positive")
        if not self.special_token_ids or len(set(self.special_token_ids)) != len(self.special_token_ids):
            raise ValueError("special_token_ids must be nonempty and unique")

    def build(self, num_train_steps):
        return optax.chain(
            optax.clip_by_global_norm(self.global_gradient_clip),
            super().build(num_train_steps),
            _scale_token_updates(self.special_token_ids, self.special_token_multiplier),
        )

    def create_mask(self, params):
        mask = super().create_mask(params)
        if self.bank_optimizer == BankOptimizer.MUONH:
            return mask

        def route_bank(group, param, path):
            if param.ndim == 3 and path.lower().endswith(_EXPERT_BANK_SUFFIXES):
                return self.bank_optimizer.value
            return group

        return jax.tree.map(route_bank, mask, params, leaf_key_paths(params))
