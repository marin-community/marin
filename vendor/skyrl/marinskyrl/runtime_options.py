"""Typed choices shared by the launcher and training runtime."""

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from shellbox.deployment import ShellboxConfig
from skyrlrecipe.declared import shellbox_options


@dataclass(frozen=True)
class RemoteJudgeSettings:
    base_url: str
    api_key_env: str


def shellbox_configs(settings: Mapping[str, Any]) -> tuple[ShellboxConfig, ShellboxConfig]:
    """Return training and evaluation deployments, applying overrides to evaluation."""
    training, evaluation = shellbox_options(settings)
    return ShellboxConfig.model_validate(training), ShellboxConfig.model_validate(evaluation)


def dataset_shellbox_configs(settings: Mapping[str, Any]) -> dict[str, ShellboxConfig]:
    """Return the actor and verifier deployment for each explicitly routed training dataset."""
    return {
        name: ShellboxConfig.model_validate(config)
        for name, config in settings.get("deployment_by_dataset", {}).items()
    }


POLICY_MODEL_ID = "policy"
H3_ORTH_METADATA_PATH = "h3_orth_metadata_path"
H3_ORTH_VLLM_WORKER = "skyrl_train.inference_engines.vllm.grug_h3_worker.H3OrthWorker"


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
    IMPORTANCE_SAMPLING = "importance_sampling"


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
    )
