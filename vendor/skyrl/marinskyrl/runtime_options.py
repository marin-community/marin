"""Typed choices shared by the launcher and training runtime."""

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from shellbox.backends.daytona.lifecycle import lifecycle_for_clock
from shellbox.deployment import ShellboxConfig
from skyrlrecipe.declared import shellbox_options


@dataclass(frozen=True)
class RemoteJudgeSettings:
    base_url: str
    api_key_env: str


def _session_clock_seconds(settings: Mapping[str, Any]) -> float | None:
    """Return the longest clock an RL task session can hold a sandbox, when it declares one."""
    clocks = []

    def add(tier: Mapping[str, Any] | None) -> None:
        for key in ("attempt_timeout", "total_turn_timeout"):
            value = (tier or {}).get(key)
            if value is not None:
                clocks.append(float(value))

    task_spec = settings.get("task_spec") or {}
    add(settings.get("session"))
    add(task_spec.get("session"))
    # Per-dataset limits reach each row after the deployment exists, so they count too.
    for override in (task_spec.get("by_dataset") or {}).values():
        if isinstance(override, Mapping):
            add(override)
    return max(clocks) if clocks else None


def _with_daytona_lifecycle(deployment: Mapping[str, Any], clock_seconds: float | None) -> dict[str, Any]:
    """Give a Daytona deployment lifecycle windows that outlast its session clock."""
    options = dict(deployment["options"])
    daytona = options.get("daytona")
    if daytona is None:
        return {"order": tuple(deployment["order"]), "options": options}
    daytona = dict(daytona)
    daytona["lifecycle"] = lifecycle_for_clock(daytona.get("lifecycle"), clock_seconds)
    options["daytona"] = daytona
    return {"order": tuple(deployment["order"]), "options": options}


def shellbox_configs(settings: Mapping[str, Any]) -> tuple[ShellboxConfig, ShellboxConfig]:
    """Return training and evaluation deployments, applying overrides to evaluation."""
    training, evaluation = shellbox_options(settings)
    if not any("daytona" in deployment["options"] for deployment in (training, evaluation)):
        return ShellboxConfig.model_validate(training), ShellboxConfig.model_validate(evaluation)
    clock = _session_clock_seconds(settings)
    return (
        ShellboxConfig.model_validate(_with_daytona_lifecycle(training, clock)),
        ShellboxConfig.model_validate(_with_daytona_lifecycle(evaluation, clock)),
    )


POLICY_MODEL_ID = "policy"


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
