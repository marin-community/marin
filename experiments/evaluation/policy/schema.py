# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""An eval policy: which baseline models run which named evaluations, at which window, with which exclusions."""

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
class Policy:
    """One version of an eval policy. Every evaluation runs for every baseline unless the pair is excluded.

    ``baselines`` are model catalog keys whose settings the policy has validated; other models run its
    evaluations as supplied models.

    ``evaluations`` are named catalog selections, normally ``load_evaluations`` of the version's
    ``evaluations.yaml``. ``serving_window`` is the context window every model is served at, or the model's own
    window if smaller. ``exclusions`` maps a (baseline, evaluation) pair to the reason it does not run.

    A patch names the released version it patches as ``base``: each evaluation whose inputs are unchanged apart
    from the version keeps the base release's run. ``evaluations_per_server`` is how many evaluations a model's
    server runs at once, and ``separate_agent_server`` gives agent evaluations, whose episodes have time limits, a
    server of their own; both schedule work and never change a score.
    """

    version: str
    baselines: tuple[str, ...]
    evaluations: tuple[EvaluationSelection, ...]
    serving_window: int
    exclusions: Mapping[tuple[str, str], str] = field(default_factory=lambda: MappingProxyType({}))
    base: str | None = None
    evaluations_per_server: int = 4
    separate_agent_server: bool = False

    def __post_init__(self) -> None:
        # The generic launcher also rejects unknown versions with this prefix.
        if self.version.startswith(RELEASE_TAG_PREFIX):
            raise ValueError(f"{self.version}: {RELEASE_TAG_PREFIX!r} names policy tags, not versions")
        if self.base == self.version:
            raise ValueError(f"{self.version} can't patch itself")
        _require_unique("baseline", list(self.baselines))
        _require_unique("evaluation", [evaluation.name for evaluation in self.evaluations])
        catalog = models()
        for name in self.baselines:
            if name not in catalog:
                raise ValueError(f"{name} is not in the model catalog")
            _require_pinned(catalog[name])
        names = {evaluation.name for evaluation in self.evaluations}
        for model, evaluation in self.exclusions:
            if model not in self.baselines or evaluation not in names:
                raise ValueError(f"exclusion of {model} on {evaluation} names no baseline or evaluation of this policy")
        for evaluation in self.evaluations:
            _check_evaluation(evaluation)

    def baseline(self, name: str) -> ModelConfig:
        """The catalog entry of one of the policy's baselines."""
        if name not in self.baselines:
            raise ValueError(f"{name} is not a baseline of {self.version}; known: {list(self.baselines)}")
        return models()[name]


def _check_evaluation(evaluation: EvaluationSelection) -> None:
    """Reject a selection the catalog does not declare, a judge where none is needed or missing, and an item limit."""
    catalog = evaluation_benchmarks()
    if evaluation.benchmark not in catalog:
        raise ValueError(f"{evaluation.name}: no benchmark {evaluation.benchmark!r} in the benchmark catalog")
    catalog[evaluation.benchmark].resolve(evaluation.protocol, evaluation.num_fewshot, evaluation.prompt_format)
    if (evaluation.run.judge is not None) != requires_judge(evaluation):
        needs = "needs a judge" if evaluation.run.judge is None else "takes no judge"
        raise ValueError(f"{evaluation.name}: the benchmark {needs}")
    if evaluation.run.limit is not None:
        raise ValueError(f"{evaluation.name}: a policy evaluation runs every item; --limit makes a smoke run")


def _require_pinned(model: ModelConfig) -> None:
    """A Hugging Face model pins commits for its weights and tokenizer, so the policy names one checkpoint."""
    if "://" in model.location:
        return
    if model.revision is None or HF_COMMIT.fullmatch(model.revision) is None:
        raise ValueError(f"{model.name}: pin {model.location} to a Hugging Face commit SHA")
    tokenizer = model.tokenizer or model.location
    tokenizer_revision = model.effective_tokenizer_revision
    if "://" not in tokenizer and (tokenizer_revision is None or HF_COMMIT.fullmatch(tokenizer_revision) is None):
        raise ValueError(f"{model.name}: pin its tokenizer {tokenizer} to a Hugging Face commit SHA")


def _require_unique(kind: str, names: list[str]) -> None:
    if duplicates := sorted(name for name, count in Counter(names).items() if count > 1):
        raise ValueError(f"more than one {kind} {duplicates}")
