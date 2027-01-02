# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Eval policy declarations and catalog validation."""

import re
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType

from evalrecords.policy_release import RELEASE_TAG_PREFIX
from evalrecords.records import EvaluationSelection
from marin.evaluation.model_config import ModelConfig

from experiments.evaluation.catalog import evaluation_benchmarks
from experiments.evaluation.curated import requires_judge
from experiments.evaluation.models import models

HF_COMMIT = re.compile(r"[0-9a-f]{40}")


@dataclass(frozen=True)
class ComplianceThresholds:
    """Warning and infra-failure thresholds for runs of a policy."""

    max_length_stop_fraction: float = 0.10
    min_scored_fraction: float = 0.95
    max_timeout_stop_fraction: float = 0.10
    max_chat_infra_failure_fraction: float = 0.0
    max_agent_infra_failure_fraction: float = 0.0

    def __post_init__(self) -> None:
        if not 0.0 <= self.max_length_stop_fraction <= 1.0:
            raise ValueError(f"max_length_stop_fraction must be in [0, 1], got {self.max_length_stop_fraction}")
        if not 0.0 <= self.min_scored_fraction <= 1.0:
            raise ValueError(f"min_scored_fraction must be in [0, 1], got {self.min_scored_fraction}")
        if not 0.0 <= self.max_timeout_stop_fraction <= 1.0:
            raise ValueError(f"max_timeout_stop_fraction must be in [0, 1], got {self.max_timeout_stop_fraction}")
        if not 0.0 <= self.max_chat_infra_failure_fraction <= 1.0:
            raise ValueError(
                f"max_chat_infra_failure_fraction must be in [0, 1], got {self.max_chat_infra_failure_fraction}"
            )
        if not 0.0 <= self.max_agent_infra_failure_fraction <= 1.0:
            raise ValueError(
                f"max_agent_infra_failure_fraction must be in [0, 1], got {self.max_agent_infra_failure_fraction}"
            )

    def max_infra_failure_fraction(self, *, agent: bool) -> float:
        return self.max_agent_infra_failure_fraction if agent else self.max_chat_infra_failure_fraction


@dataclass(frozen=True)
class Policy:
    """One eval policy version: baselines, evaluations, exclusions, and compliance thresholds."""

    version: str
    baselines: tuple[str, ...]
    evaluations: tuple[EvaluationSelection, ...]
    exclusions: Mapping[tuple[str, str], str] = field(default_factory=lambda: MappingProxyType({}))
    thresholds: ComplianceThresholds = ComplianceThresholds()
    base: str | None = None
    evaluations_per_server: int = 4
    agent_evaluations_per_server: int = 2
    dedicated_server_evaluations: tuple[str, ...] = ()
    smoke_limit: int = 20

    def __post_init__(self) -> None:
        if self.version.startswith(RELEASE_TAG_PREFIX):
            raise ValueError(f"{self.version}: {RELEASE_TAG_PREFIX!r} is reserved for policy release tags")
        if self.base == self.version:
            raise ValueError(f"{self.version} cannot patch itself")
        if self.evaluations_per_server < 1:
            raise ValueError(f"evaluations_per_server must be at least 1, got {self.evaluations_per_server}")
        if self.agent_evaluations_per_server < 1:
            raise ValueError(f"agent_evaluations_per_server must be at least 1, got {self.agent_evaluations_per_server}")
        if self.smoke_limit < 1:
            raise ValueError(f"smoke_limit must be at least 1, got {self.smoke_limit}")
        _require_unique("baseline", list(self.baselines))
        _require_unique("evaluation", [evaluation.name for evaluation in self.evaluations])
        evaluation_names = {evaluation.name for evaluation in self.evaluations}
        for name in self.dedicated_server_evaluations:
            if name not in evaluation_names:
                raise ValueError(f"dedicated_server_evaluations entry {name!r} is not an evaluation of {self.version}")
        for model_name, evaluation_name in self.exclusions:
            if model_name not in self.baselines or evaluation_name not in evaluation_names:
                raise ValueError(
                    f"exclusion ({model_name!r}, {evaluation_name!r}) is not a baseline and evaluation of {self.version}"
                )
        for evaluation in self.evaluations:
            if evaluation.run.limit is not None:
                raise ValueError(f"{evaluation.name}: policy evaluations run every item; use --limit for smoke runs")

    def baseline(self, name: str) -> ModelConfig:
        """Return the catalog entry for a declared baseline of this policy."""
        if name not in self.baselines:
            raise ValueError(f"{name} is not a baseline of {self.version}; known: {list(self.baselines)}")
        entries = models()
        if name not in entries:
            raise ValueError(f"{name} is not in the model catalog")
        return entries[name]


def validate_policy(policy: Policy) -> None:
    """Validate that a policy's baselines and evaluations match the model and benchmark catalogs."""
    model_catalog = models()
    for name in policy.baselines:
        if name not in model_catalog:
            raise ValueError(f"{name} is not in the model catalog")
        _require_pinned(model_catalog[name])
    benchmark_catalog = evaluation_benchmarks()
    for evaluation in policy.evaluations:
        if evaluation.benchmark not in benchmark_catalog:
            raise ValueError(f"{evaluation.name}: no benchmark {evaluation.benchmark!r} in the benchmark catalog")
        benchmark_catalog[evaluation.benchmark].resolve(
            evaluation.protocol, evaluation.num_fewshot, evaluation.prompt_format
        )
        if (evaluation.run.judge is not None) != requires_judge(evaluation):
            needs = "needs a judge" if evaluation.run.judge is None else "takes no judge"
            raise ValueError(f"{evaluation.name}: the benchmark {needs}")


def _require_pinned(model: ModelConfig) -> None:
    if "://" in model.location:
        return
    if model.revision is None or HF_COMMIT.fullmatch(model.revision) is None:
        raise ValueError(f"{model.name}: pin {model.location} to a Hugging Face commit SHA")
    tokenizer = model.tokenizer or model.location
    tokenizer_revision = model.effective_tokenizer_revision
    if "://" not in tokenizer and (tokenizer_revision is None or HF_COMMIT.fullmatch(tokenizer_revision) is None):
        raise ValueError(f"{model.name}: pin tokenizer {tokenizer} to a Hugging Face commit SHA")


def _require_unique(kind: str, names: list[str]) -> None:
    if duplicates := sorted(name for name, count in Counter(names).items() if count > 1):
        raise ValueError(f"more than one {kind} {duplicates}")
