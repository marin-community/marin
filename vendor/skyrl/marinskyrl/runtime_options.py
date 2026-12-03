"""Typed choices shared by the launcher and training runtime."""

from collections.abc import Mapping
from enum import StrEnum
from typing import Any

from shellbox.deployment import ShellboxConfig


def shellbox_configs(settings: Mapping[str, Any]) -> tuple[ShellboxConfig, ShellboxConfig]:
    """Use the same deployment order for both phases of task rollout."""
    order = tuple(settings.get("factory_order", ()))
    training = {name: settings[name] for name in order if name in settings}
    overrides = settings.get("evaluation_backend_options") or {}
    evaluation = training | {
        name: None if options is None else {**(training.get(name) or {}), **options}
        for name, options in overrides.items()
    }
    return (
        ShellboxConfig.model_validate({"order": order, "options": training}),
        ShellboxConfig.model_validate({"order": order, "options": evaluation}),
    )


class BatchBuilder(StrEnum):
    DRIVER = "driver"
    WORKER = "worker"


class R3Transport(StrEnum):
    BY_VALUE = "by_value"
    RESIDENT = "resident"
    DECENTRAL = "decentral"


class WeightSyncTransport(StrEnum):
    BROADCAST = "broadcast"
    EXPERT_BLOCK = "expert_block"


class RayTeardownOwner(StrEnum):
    """Choose who reclaims model workers and their weight-sync groups."""

    TRAINER = "trainer"
    CLUSTER_RUNTIME = "cluster_runtime"


TRAJECTORY_SELECTOR_TYPE_PATH = "trainer.trajectory_selector.type"


class RolloutGrading(StrEnum):
    """Select terminal task grading without importing the rollout runtime."""

    VERIFY = "verify"
    SKIP = "skip"


class AdvantageEstimator(StrEnum):
    GRPO = "grpo"
    RLOO = "rloo"
    RLOO_N = "rloo_n"  # RLOO-Neutral: excludes masked samples from baseline
    REINFORCE_PP = "reinforce++"
    UNIFORM = "uniform"
    REWARD = "reward"


OUTCOME_ADVANTAGE_ESTIMATORS = frozenset((AdvantageEstimator.RLOO, AdvantageEstimator.RLOO_N, AdvantageEstimator.GRPO))


class PolicyLossType(StrEnum):
    REGULAR = "regular"
    DUAL_CLIP = "dual_clip"
    BEHAVIOR_CLIP = "behavior_clip"
    GSPO = "gspo"
    CISPO = "cispo"
    CLIP_COV = "clip_cov"
    KL_COV = "kl_cov"
    SAPO = "sapo"
    SFT = "sft"
    FTPO = "ftpo"
    DPO = "dpo"
    IMPORTANCE_SAMPLING = "importance_sampling"


PREFERENCE_PAIR_ENV_CLASS = "preference_pair"


class EvaluationRunner(StrEnum):
    TRAINING = "training"
    TASK = "task"


def ftpo_requested(algorithm: Mapping[str, Any]) -> bool:
    """Return whether standalone or auxiliary FTPO is configured."""
    return (
        algorithm.get("policy_loss_type") == PolicyLossType.FTPO
        or algorithm.get("ftpo", {}).get("auxiliary_weight") is not None
    )


def reference_model_required(algorithm: Mapping[str, Any]) -> bool:
    """Return whether the objective needs a frozen reference actor."""
    return bool(
        algorithm.get("use_kl_loss")
        or algorithm.get("use_kl_in_reward")
        or ftpo_requested(algorithm)
        or algorithm.get("policy_loss_type") == PolicyLossType.DPO
    )


def static_preference_pairs_requested(config: Mapping[str, Any]) -> bool:
    """Return whether training reads static chosen/rejected completions instead of generating rollouts."""
    environment = config.get("environment") if isinstance(config, Mapping) else None
    if environment is None:
        return False
    return environment.get("env_class") == PREFERENCE_PAIR_ENV_CLASS


def inference_engines_required(config: Mapping[str, Any]) -> bool:
    """Static preference training needs generation engines for task validation."""
    if not static_preference_pairs_requested(config):
        return True
    return EvaluationRunner(config["trainer"]["evaluation_runner"]) is not EvaluationRunner.TRAINING
