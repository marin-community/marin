# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import math
from dataclasses import dataclass, field
from enum import StrEnum

import jax
import jax.numpy as jnp
import optax
from levanter.optim.config import OptimizerConfig
from levanter.optim.util import CoefficientType
from levanter.utils.tree_utils import leaf_key_paths

from experiments.grug.moe_hero_ep.adamh import scale_by_adamh
from experiments.grug.moe_hero_ep.grugmuon_hero import _grug_scale_with_muon_hero, _target_named_sharding


class ExpertNormalization(StrEnum):
    ALL_EXPERTS = "all_experts"
    PER_EXPERT = "per_expert"


class BankOptimizer(StrEnum):
    MUONH = "muonh"
    ADAM = "adam"


_EXPERT_BANK_SUFFIXES = (".expert_mlp.w_gate", ".expert_mlp.w_up", ".expert_mlp.w_down")
# Smallest norm the hyperball step divides by, for a zero direction or a zero parameter.
_NORM_FLOOR = 1e-10


def _match_named_update_sharding() -> optax.GradientTransformation:
    """Restore named mesh sharding without touching single-device arrays."""

    def init_fn(params):
        del params
        return optax.EmptyState()

    def update_fn(updates, state, params=None):
        if params is None:
            return updates, state
        updates = _match_named_sharding_to_params(updates, params)
        return updates, state

    return optax.GradientTransformation(init_fn, update_fn)


def _match_named_sharding_to_params(updates, params):
    def match_sharding(update, param):
        if update is None:
            return None
        target_sharding = _target_named_sharding(param)
        if target_sharding is None:
            return update
        return jax.sharding.reshard(update, target_sharding)

    return jax.tree.map(match_sharding, updates, params, is_leaf=lambda x: x is None)


def _pin_sharding(x, ref):
    """Reshard ``x`` to ``ref``'s named sharding so a following reduction sums correctly.

    A computed intermediate left with an SPMD-inferred sharding lets a sharded reduction over it
    over-count; ``norm(new_param)`` once collapsed the tensor this way (issue #8073). This reshard is a
    same-layout no-op at runtime.
    """
    sharding = _target_named_sharding(ref)
    return jax.sharding.reshard(x, sharding) if sharding is not None else x


def _scale_invariant_hyperball_updates(
    params,
    direction_updates,
    learning_rate: float,
    expert_normalization: ExpertNormalization,
    expert_bank_learning_rate: float | None = None,
):
    """MuonH hyperball step: move along the orthogonalized direction, then project back to the
    parameter's Frobenius sphere (scale-invariant update).

    ``expert_bank_learning_rate`` replaces ``learning_rate`` for the routed expert banks only, in both
    the scanned 4-D and the pipeline 3-D layouts.
    """
    direction_updates = _match_named_sharding_to_params(direction_updates, params)

    paths = leaf_key_paths(params)

    def scale_invariant_update(param, update, path):
        if update is None:
            return None
        if not hasattr(param, "ndim"):
            return update
        # Run the step and re-projection in float32 so BF16 storage does not round
        # the norms, and reduce with plain sums plus a same-layout reshard so
        # sharded reductions do not over-count (issue #8073).
        param_f32 = param.astype(jnp.float32)
        update_f32 = update.astype(jnp.float32)
        step_size = learning_rate
        if param.ndim == 2:
            axes = (0, 1)
        elif path.endswith(_EXPERT_BANK_SUFFIXES):
            if expert_bank_learning_rate is not None:
                step_size = expert_bank_learning_rate
            # Pipeline blocks have [experts, in, out]; the scanned EP model adds
            # a leading layer axis. Normalize the same expert bank in both layouts.
            bank_dims = 3 if expert_normalization == ExpertNormalization.ALL_EXPERTS else 2
            axes = tuple(range(param.ndim - bank_dims, param.ndim))
        else:
            axes = tuple(range(1, param.ndim))
        param_norm_sq = jnp.sum(jnp.square(param_f32), axis=axes, keepdims=True)
        param_norm = jnp.sqrt(param_norm_sq)
        update_norm = jnp.sqrt(jnp.sum(jnp.square(update_f32), axis=axes, keepdims=True))
        raw_step = step_size * update_f32 * param_norm / jnp.maximum(update_norm, _NORM_FLOOR)
        raw_step = _pin_sharding(raw_step, param)  # correct the sharded reduction below (issue #8073)
        new_param = _pin_sharding(param_f32 - raw_step, param)
        norm_sq_change = -jnp.sum(raw_step * (new_param + param_f32), axis=axes, keepdims=True)
        new_norm_sq = jnp.sum(jnp.square(new_param), axis=axes, keepdims=True)
        # Scale by 1 / sqrt(1 + relative_change). The square root and the division see only the
        # small relative_change, so their rounding reaches the norm scaled by relative_change / 2;
        # a float32 ratio of the two norms carried it in full, and the norm drifted (issue #12669).
        # Adding the correction to the raw step keeps its precision until parameter + update, and a
        # zero raw step still gives an exactly zero update.
        floored_norm_sq = jnp.maximum(param_norm_sq, _NORM_FLOOR**2)
        relative_change = norm_sq_change / floored_norm_sq
        # A step that removes more than half of the squared norm (learning rates above about 0.29)
        # leaves 1 + relative_change to cancellation; the ratio of the two squared norms is then the
        # more accurate, and it stays accurate when the step nearly cancels the parameter.
        large_shrink = relative_change < -0.5
        norm_sq_ratio = jnp.where(large_shrink, new_norm_sq / floored_norm_sq, 1.0 + relative_change)
        ratio_change = jnp.where(large_shrink, norm_sq_ratio - 1.0, relative_change)
        norm_sq_ratio = jnp.maximum(norm_sq_ratio, _NORM_FLOOR**2)
        scale_minus_one = -ratio_change / (jnp.sqrt(norm_sq_ratio) + norm_sq_ratio)
        return (new_param * scale_minus_one - raw_step).astype(param.dtype)

    return jax.tree.map(scale_invariant_update, params, direction_updates, paths, is_leaf=lambda x: x is None)


def _is_gate_or_router_weight(path_lower: str) -> bool:
    """True for exactly the ``attn_gate`` and MoE ``router`` weight leaves.

    Matches the leaf attribute name at the end of the path, so it selects ``...attn.attn_gate`` and
    ``...mlp.router`` but not the separate ``...mlp.router_bias`` leaf.
    """
    return path_lower.endswith(".attn_gate") or path_lower.endswith(".router")


def _gate_router_decay_mask(params):
    """Boolean pytree that is True on the ``attn_gate`` and ``router`` weight leaves -- the ones that
    receive decoupled weight decay -- and False everywhere else."""
    paths = leaf_key_paths(params)

    def is_target(_, path):
        path_str = ".".join(path) if isinstance(path, (list, tuple)) else str(path)
        return _is_gate_or_router_weight(path_str.lower())

    return jax.tree.map(is_target, params, paths)


def _scale_by_adam_gate_router_decay(
    b1: float, b2: float, eps: float, weight_decay: float, total_steps: int
) -> optax.GradientTransformation:
    """``scale_by_adam`` plus decoupled weight decay on ``attn_gate`` and the ``router`` weight,
    annealed linearly to 0 over ``total_steps``. The coefficient reads the Adam ``count`` and the
    state stays ``ScaleByAdamState``, so a checkpoint written without decay resumes at the right step
    with its moments intact."""
    adam = optax.scale_by_adam(b1, b2, eps)

    def init_fn(params):
        return adam.init(params)

    def update_fn(updates, state, params=None):
        if params is None:
            raise ValueError("_scale_by_adam_gate_router_decay requires params for decoupled decay")
        step = state.count
        updates, next_state = adam.update(updates, state, params)
        wd = weight_decay * jnp.clip(1.0 - step / total_steps, 0.0, None)
        mask = _gate_router_decay_mask(params)
        updates = jax.tree.map(lambda u, p, keep: u + wd * p if keep else u, updates, params, mask)
        return updates, next_state

    return optax.GradientTransformation(init_fn, update_fn)


def scale_with_grug_muonh(
    momentum: float = 0.95,
    nesterov: bool = True,
    steps: int = 5,
    muon_eps: float = 1e-8,
    learning_rate: float = 0.02,
    coefficient_type: CoefficientType = "quintic",
    use_syrk: bool = True,
    expert_normalization: ExpertNormalization = ExpertNormalization.ALL_EXPERTS,
    expert_bank_learning_rate: float | None = None,
    momentum_dtype: jnp.dtype | None = None,
) -> optax.GradientTransformation:
    """MuonH transform for the stacked hero model: Newton-Schulz direction + Frobenius hyperball step."""
    expert_normalization = ExpertNormalization(expert_normalization)
    muon_transform = _grug_scale_with_muon_hero(
        momentum=momentum,
        nesterov=nesterov,
        steps=steps,
        muon_eps=muon_eps,
        coefficient_type=coefficient_type,
        use_syrk=use_syrk,
        momentum_dtype=momentum_dtype,
    )

    def init_fn(params):
        return muon_transform.init(params)

    def update_fn(updates, state, params=None):
        if params is None:
            raise ValueError("scale_with_grug_muonh requires params for norm-preserving updates")
        muon_updates, next_state = muon_transform.update(updates, state, params)
        muonh_updates = _scale_invariant_hyperball_updates(
            params, muon_updates, learning_rate, expert_normalization, expert_bank_learning_rate
        )
        return muonh_updates, next_state

    return optax.GradientTransformation(init_fn, update_fn)


@dataclass(frozen=True)
class ScheduleExtension:
    """Learning rate for training past the end of the schedule.

    From the schedule's floor, ``min_lr_ratio`` of peak, the rate moves linearly to ``final_lr_ratio`` of peak
    over ``steps`` steps and then stays there. ``final_lr_ratio == min_lr_ratio`` holds the floor. The heuristic,
    weight decay, and data stages keep the schedule's length, which an extension does not change.
    """

    steps: int
    final_lr_ratio: float

    def __post_init__(self):
        if self.steps <= 0:
            raise ValueError(f"steps must be positive, got {self.steps}")
        if self.final_lr_ratio < 0:
            raise ValueError(f"final_lr_ratio must not be negative, got {self.final_lr_ratio}")


@dataclass(frozen=True)
class ResumeWarmup:
    """Linearly ramp the learning rate from ``start_lr_ratio`` to 1.0 over ``steps`` starting at ``start_step``."""

    start_step: int
    steps: int
    start_lr_ratio: float = 0.1

    def __post_init__(self):
        if self.start_step < 0:
            raise ValueError(f"start_step must be non-negative, got {self.start_step}")
        if self.steps <= 0:
            raise ValueError(f"steps must be positive, got {self.steps}")
        if not 0.0 <= self.start_lr_ratio <= 1.0:
            raise ValueError(f"start_lr_ratio must be in [0, 1], got {self.start_lr_ratio}")


@OptimizerConfig.register_subclass("grug_moe_hero_ep_muonh_v1")
@dataclass(frozen=True)
class GrugMoeMuonHConfig(OptimizerConfig):
    """MuonH optimizer for the EP hero model. Three LR groups (muonh / adamh / adam):

    - ``muonh``: matrix leaves (attn, MoE MLP, shared) and GatedNorms -- Newton-Schulz
      orthogonalization + Frobenius hyperball scale-invariant step.
    - ``adamh``: ``output_proj`` / ``lm_head``.
    - ``adam``: ``token_embed`` / ``router`` / ``router_bias`` / ``attn_gate`` / 1-D norm gains
      and the tiny SConv kernels.

    ``use_syrk`` routes the 4D expert-stack Newton-Schulz through QuACK's symmetric GEMM.
    ``expert_normalization`` selects a shared Frobenius sphere for each layer's
    routed expert bank or a separate sphere for each routed expert.
    ``bank_optimizer`` can route the scanned 4-D expert banks to Adam.
    ``expert_bank_lr_multiplier`` scales the scheduled MuonH rate for the routed expert banks
    only (scanned 4-D and pipeline 3-D), so it requires the scanned banks on MuonH.
    ``momentum_dtype`` names the dtype the MuonH momentum is stored in, by default the parameters'.
    """

    adam_lr: float = 6e-4
    momentum: float = 0.95
    nesterov: bool = True
    backend_steps: int = 5
    beta1: float = 0.9
    beta2: float = 0.95
    epsilon: float = 1e-8
    muon_epsilon: float = 1e-8
    max_grad_norm: float | None = None
    coefficient_type: CoefficientType = "quintic"
    use_syrk: bool = True
    gate_router_weight_decay: float = 0.0
    expert_normalization: ExpertNormalization = ExpertNormalization.ALL_EXPERTS
    schedule_extension: ScheduleExtension | None = None
    resume_warmup: ResumeWarmup | None = field(default=None, metadata={"fingerprint_omit_value": None})
    bank_optimizer: BankOptimizer = field(
        default=BankOptimizer.MUONH, metadata={"fingerprint_omit_value": BankOptimizer.MUONH}
    )
    expert_bank_lr_multiplier: float = field(default=1.0, metadata={"fingerprint_omit_value": 1.0})
    momentum_dtype: str | None = field(default=None, metadata={"fingerprint_omit_value": None})

    def __post_init__(self):
        if not math.isfinite(self.expert_bank_lr_multiplier) or self.expert_bank_lr_multiplier <= 0:
            raise ValueError(
                f"expert_bank_lr_multiplier must be positive and finite, got {self.expert_bank_lr_multiplier}"
            )
        if self.expert_bank_lr_multiplier != 1.0 and self.bank_optimizer != BankOptimizer.MUONH:
            raise ValueError(
                "expert_bank_lr_multiplier scales the MuonH step of the 4-D expert banks, but "
                f"bank_optimizer={self.bank_optimizer.value} routes them to Adam"
            )
        extension = self.schedule_extension
        if extension is not None and extension.final_lr_ratio > self.min_lr_ratio:
            raise ValueError(
                f"final_lr_ratio={extension.final_lr_ratio} would raise the rate above min_lr_ratio={self.min_lr_ratio}"
            )

    def lr_scheduler(self, num_train_steps, override_lr=None):
        schedule = super().lr_scheduler(num_train_steps, override_lr)
        peak = self.learning_rate if override_lr is None else override_lr
        if self.resume_warmup is not None:
            warmup = self.resume_warmup
            ramp = optax.linear_schedule(peak * warmup.start_lr_ratio, peak, warmup.steps)
            base_schedule = schedule

            def with_warmup(count, _base=base_schedule, _ramp=ramp, _warmup=warmup):
                return jnp.where(
                    (count >= _warmup.start_step) & (count < _warmup.start_step + _warmup.steps),
                    _ramp(count - _warmup.start_step),
                    _base(count),
                )

            schedule = with_warmup
        extension = self.schedule_extension
        if extension is None:
            return schedule
        tail = optax.linear_schedule(peak * self.min_lr_ratio, peak * extension.final_lr_ratio, extension.steps)
        # The schedule itself still serves `num_train_steps`, so every step through it keeps its exact value.
        return lambda count: jnp.where(count <= num_train_steps, schedule(count), tail(count - num_train_steps))

    def build(self, num_train_steps):
        learning_rate_schedule = self.lr_scheduler(num_train_steps)
        adam_lr_schedule = self.lr_scheduler(num_train_steps, override_lr=self.adam_lr)

        def optimizer(learning_rate, adam_lr):
            def muonh_transform():
                components = []
                if self.max_grad_norm:
                    components.append(optax.clip_by_global_norm(self.max_grad_norm))
                components.append(
                    scale_with_grug_muonh(
                        momentum=self.momentum,
                        nesterov=self.nesterov,
                        steps=self.backend_steps,
                        muon_eps=self.muon_epsilon,
                        learning_rate=learning_rate,
                        coefficient_type=self.coefficient_type,
                        use_syrk=self.use_syrk,
                        expert_normalization=self.expert_normalization,
                        # 1x passes None so the compiled step matches a run without the multiplier.
                        expert_bank_learning_rate=(
                            learning_rate * self.expert_bank_lr_multiplier
                            if self.expert_bank_lr_multiplier != 1.0
                            else None
                        ),
                        momentum_dtype=None if self.momentum_dtype is None else jnp.dtype(self.momentum_dtype),
                    )
                )
                components.append(_match_named_update_sharding())
                return optax.chain(*components)

            def adamh_transform_at(lr):
                components = []
                if self.max_grad_norm:
                    components.append(optax.clip_by_global_norm(self.max_grad_norm))
                components.append(scale_by_adamh(self.beta1, self.beta2, self.epsilon, lr))
                return optax.chain(*components)

            def adam_transform_at(lr):
                components = []
                if self.max_grad_norm:
                    components.append(optax.clip_by_global_norm(self.max_grad_norm))
                if self.gate_router_weight_decay > 0.0:
                    components.append(
                        _scale_by_adam_gate_router_decay(
                            self.beta1, self.beta2, self.epsilon, self.gate_router_weight_decay, num_train_steps
                        )
                    )
                else:
                    components.append(optax.scale_by_adam(self.beta1, self.beta2, self.epsilon))
                components.append(optax.scale(-lr))
                return optax.chain(*components)

            transforms = {
                "muonh": muonh_transform(),
                "adamh": adamh_transform_at(learning_rate),
                "adam": adam_transform_at(adam_lr),
            }
            return optax.multi_transform(transforms, self.create_mask)

        return optax.inject_hyperparams(optimizer)(
            learning_rate=learning_rate_schedule,
            adam_lr=adam_lr_schedule,
        )

    def create_mask(self, params):
        paths = leaf_key_paths(params)

        def mask_fn(param, path):
            path_str = ".".join(path) if isinstance(path, (list, tuple)) else str(path)
            path_lower = path_str.lower()
            if "token_embed" in path_lower or "router_bias" in path_lower or _is_gate_or_router_weight(path_lower):
                return "adam"
            if "output_proj" in path_lower or "lm_head" in path_lower:
                return "adamh"
            # GatedNorms route to muonh (NS + Frobenius hyperball), same as matrices.
            if "gated_norm" in path_lower:
                return "muonh"
            # Route norm gains and SConv kernels by name because scanning increases their rank.
            if path_lower.endswith(".weight"):
                return "adam"
            if hasattr(param, "ndim") and param.ndim in (2, 3, 4):
                if param.ndim == 4 and path_lower.endswith(_EXPERT_BANK_SUFFIXES):
                    return self.bank_optimizer.value
                return "muonh"
            return "adam"

        return jax.tree.map(mask_fn, params, paths)


__all__ = [
    "BankOptimizer",
    "ExpertNormalization",
    "GrugMoeMuonHConfig",
    "ScheduleExtension",
    "scale_with_grug_muonh",
]
