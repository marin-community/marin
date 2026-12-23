"""Typed choices shared by the launcher and training runtime."""

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Any
from urllib.parse import urlparse

from shellbox.deployment import ShellboxConfig
from skyrlrecipe.declared import shellbox_options


IRIS_SCHEME = "iris"


@dataclass(frozen=True)
class JudgeEndpoint:
    """One judge server and the environment variable that holds its key.

    ``base_url`` is an HTTP URL, or ``iris:///<endpoint name>`` for a server registered with the job's own cluster.
    Workers look up an Iris name again for each batch or loop-judge call, so they find a server that restarted.
    """

    base_url: str
    api_key_env: str

    def __post_init__(self) -> None:
        if self.iris_endpoint is None and not self.external_host:
            raise ValueError("A remote judge base_url must contain a hostname, or name an endpoint as iris:///<name>")

    @property
    def iris_endpoint(self) -> str | None:
        url = urlparse(self.base_url)
        return url.path if url.scheme == IRIS_SCHEME and not url.netloc and url.path.strip("/") else None

    @property
    def external_host(self) -> str | None:
        url = urlparse(self.base_url)
        return None if url.scheme == IRIS_SCHEME else url.hostname


@dataclass(frozen=True)
class RemoteJudgeSettings:
    """The judge server for each judge model that a run's tasks name."""

    default: JudgeEndpoint
    by_model: Mapping[str, JudgeEndpoint]

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> "RemoteJudgeSettings":
        fields = dict(config)
        by_model = fields.pop("by_model", None) or {}
        return cls(JudgeEndpoint(**fields), {model: JudgeEndpoint(**entry) for model, entry in by_model.items()})

    @property
    def endpoints(self) -> tuple[JudgeEndpoint, ...]:
        return (self.default, *self.by_model.values())


def shellbox_configs(settings: Mapping[str, Any]) -> tuple[ShellboxConfig, ShellboxConfig]:
    """Return training and evaluation deployments, applying overrides to evaluation."""
    training, evaluation = shellbox_options(settings)
    return ShellboxConfig.model_validate(training), ShellboxConfig.model_validate(evaluation)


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
