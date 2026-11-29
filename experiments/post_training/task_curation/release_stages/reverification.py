# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Deterministic samples and paired, executable-definition drift decisions."""

import hashlib
import math
from collections import Counter
from collections.abc import Iterable
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue, StrictInt, model_validator

from experiments.post_training.task_curation.release_stages.manifest import ArtifactRef

SAMPLE_POLICY = "atlas-definition-reverification-v1"
SAMPLE_SIZE = 32


class FrozenDefinition(BaseModel):
    """The executable tree and its reachable definition, not the change trigger."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    revision: str = Field(pattern=r"^[0-9a-f]{40}$")
    tree_sha: str = Field(pattern=r"^[0-9a-f]{40}$")
    definition_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    code: ArtifactRef
    scope: Literal["recipe", "recipe-and-qualification"] = "recipe-and-qualification"


class SampleCandidate(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    task_id: str
    task_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    shard_uri: str
    row_index: StrictInt = Field(ge=0)
    grader: str
    backend: str
    blocker_contract: str

    @property
    def stratum(self) -> tuple[str, str, str]:
        return self.grader, self.backend, self.blocker_contract


class DeterministicSample(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    policy: Literal["atlas-definition-reverification-v1"] = SAMPLE_POLICY
    source_id: str
    population: StrictInt = Field(ge=0)
    strata: dict[str, StrictInt]
    selected: tuple[SampleCandidate, ...]
    replacement_candidates: tuple[SampleCandidate, ...] = Field(default=(), exclude_if=lambda value: not value)
    excluded_task_ids: tuple[str, ...] = Field(default=(), exclude_if=lambda value: not value)


def sample_order(source_id: str, identifier: str) -> tuple[str, str]:
    digest = hashlib.sha256(f"{SAMPLE_POLICY}\0{source_id}\0{identifier}".encode()).hexdigest()
    return digest, identifier


def stratified_sample(source_id: str, rows: Iterable[SampleCandidate]) -> DeterministicSample:
    """Cover each stratum before taking additional rows; retain only bounded metadata.

    More than 32 strata are deterministically sampled and reported, rather than
    claiming that a 32-task panel covers every contract in the population.
    """
    candidates: dict[tuple[str, str, str], list[SampleCandidate]] = {}
    populations: Counter = Counter()
    identifiers: set[str] = set()
    for row in rows:
        if row.task_id in identifiers:
            raise ValueError(f"Repeated task ID in the frozen population: {row.task_id}")
        identifiers.add(row.task_id)
        populations[row.stratum] += 1
        group = candidates.setdefault(row.stratum, [])
        group.append(row)
        group.sort(key=lambda candidate: sample_order(source_id, candidate.task_id))
        del group[SAMPLE_SIZE:]
    strata = sorted(candidates, key=lambda group: sample_order(source_id, "\0".join(group)))
    selected = []
    target = min(SAMPLE_SIZE, len(identifiers))
    for depth in range(SAMPLE_SIZE):
        for stratum in strata:
            if len(selected) == target:
                break
            if depth < len(candidates[stratum]):
                selected.append(candidates[stratum][depth])
        if len(selected) == target:
            break
    return DeterministicSample(
        source_id=source_id,
        population=len(identifiers),
        strata={"\0".join(group): populations[group] for group in strata},
        selected=tuple(selected),
    )


class ProbeState(StrEnum):
    PASSED = "passed"
    FAILED = "failed"
    UNAVAILABLE = "unavailable"


class TaskProbe(BaseModel):
    """A scored/static outcome; infrastructure failures never become failed controls."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    task_id: str
    state: ProbeState
    outcome: JsonValue
    observations: JsonValue = None
    detail: str = ""


class DefinitionProbe(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    source_id: str
    definition: FrozenDefinition
    sample: ArtifactRef
    tasks: tuple[TaskProbe, ...]
    elapsed_seconds: float = Field(ge=0)
    execution: Literal["executed", "sealed-evidence"] = "executed"
    baseline_evidence: tuple[ArtifactRef, ...] = ()

    @model_validator(mode="after")
    def unique_tasks(self):
        if len({task.task_id for task in self.tasks}) != len(self.tasks):
            raise ValueError("Definition probe repeats a task ID")
        if self.execution == "sealed-evidence" and not self.baseline_evidence:
            raise ValueError("A sealed baseline requires its exact qualification evidence")
        return self


class ComparisonState(StrEnum):
    MATCHED = "MATCHED"
    CURRENT_QUALIFIED = "CURRENT_QUALIFIED"
    RECIPE_DRIFT = "RECIPE_DRIFT"
    UNAVAILABLE = "UNAVAILABLE"


class BaselineReplayUnavailable(BaseModel):
    """Actual failed old-runtime probes retained beside a fresh CURRENT qualification."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["old-baseline-unreplayable"] = "old-baseline-unreplayable"
    old_probe: ArtifactRef
    task_errors: dict[str, str] = Field(min_length=1)


class DefinitionComparison(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    source_id: str
    state: ComparisonState
    sample: ArtifactRef
    old_definition: FrozenDefinition
    current_definition: FrozenDefinition
    changed_tasks: tuple[str, ...]
    unavailable_tasks: tuple[str, ...]
    policy: Literal["atlas-definition-reverification-v1"] = SAMPLE_POLICY
    baseline_unreplayable: BaselineReplayUnavailable | None = None


def compare_definitions(
    sample: DeterministicSample, sample_ref: ArtifactRef, old: DefinitionProbe, current: DefinitionProbe
) -> DefinitionComparison:
    """Require the same complete panel before accepting or demoting a source."""
    expected = {row.task_id for row in sample.selected}
    if (
        not expected
        or old.source_id != sample.source_id
        or current.source_id != sample.source_id
        or old.sample != sample_ref
        or current.sample != sample_ref
        or {row.task_id for row in old.tasks} != expected
        or {row.task_id for row in current.tasks} != expected
    ):
        raise ValueError("Paired definition probes do not bind the complete identical frozen sample")
    previous = {row.task_id: row for row in old.tasks}
    changed, unavailable = [], []
    for row in current.tasks:
        baseline = previous[row.task_id]
        if baseline.state is not ProbeState.PASSED or row.state is ProbeState.UNAVAILABLE:
            unavailable.append(row.task_id)
        elif row.state is ProbeState.FAILED or row.outcome != baseline.outcome:
            changed.append(row.task_id)
    state = (
        ComparisonState.UNAVAILABLE
        if unavailable
        else ComparisonState.RECIPE_DRIFT if changed else ComparisonState.MATCHED
    )
    return DefinitionComparison(
        source_id=sample.source_id,
        state=state,
        sample=sample_ref,
        old_definition=old.definition,
        current_definition=current.definition,
        changed_tasks=tuple(sorted(changed)),
        unavailable_tasks=tuple(sorted(unavailable)),
    )


def qualify_current_definition(
    sample: DeterministicSample,
    sample_ref: ArtifactRef,
    old: DefinitionProbe,
    old_ref: ArtifactRef,
    current: DefinitionProbe,
) -> DefinitionComparison:
    """Qualify the same CURRENT panel when the old runtime cannot produce a baseline."""
    paired = compare_definitions(sample, sample_ref, old, current)
    failures = {row.task_id: row.detail for row in old.tasks if row.state is ProbeState.UNAVAILABLE}
    if old.execution != "executed" or not failures:
        raise ValueError("Fresh CURRENT qualification requires actual unreplayable old-runtime evidence")
    changed, unavailable = [], []
    for row in current.tasks:
        outcome = row.outcome
        conclusive = isinstance(outcome, dict) and all(
            isinstance(outcome.get(arm), dict) and outcome[arm] for arm in ("oracle", "noop")
        )
        if row.state is ProbeState.UNAVAILABLE or not conclusive:
            unavailable.append(row.task_id)
        elif row.state is ProbeState.FAILED:
            changed.append(row.task_id)
    state = (
        ComparisonState.UNAVAILABLE
        if unavailable
        else ComparisonState.RECIPE_DRIFT if changed else ComparisonState.CURRENT_QUALIFIED
    )
    return paired.model_copy(
        update={
            "state": state,
            "changed_tasks": tuple(sorted(changed)),
            "unavailable_tasks": tuple(sorted(unavailable)),
            "baseline_unreplayable": BaselineReplayUnavailable(old_probe=old_ref, task_errors=failures),
        }
    )


def admitted_control_concurrency(
    usage: dict, *, unobserved_reserved_sandboxes: int = 0, cpu_budget: int | None = None
) -> int:
    """Bound both org-share and current headroom, reserving two machines per control."""
    if unobserved_reserved_sandboxes < 0 or usage.get("usage_source") != "sandbox_inventory":
        raise ValueError("Control admission needs an actual inventory and non-negative outstanding reservations")
    resources = usage["resources"]
    requests = {"cpu": 4, "memory_gib": 8, "disk_gib": 10}
    limits = [128]
    for name, request in requests.items():
        capacity = resources[name]
        available = min(capacity["quota"] / 3, capacity["available"])
        if name == "cpu" and cpu_budget is not None:
            available = min(available, cpu_budget)
        limits.append(max(0, math.floor(available / request) - unobserved_reserved_sandboxes))
    return min(limits) // 2


class ControlAccount(StrEnum):
    RL = "rl"
    EVAL = "eval"

    @property
    def credential_name(self) -> str:
        return f"DAYTONA_{self.name}_API_KEY"


class AccountIsolationRuling(BaseModel):
    """Continue qualification without releasing another account's held ownership."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    message_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    previous_job: Literal["atlas-drift-reverify-20261128-controls-v5"]
    next_job: Literal["atlas-drift-reverify-20261128-controls-v6"]
    previous_account: Literal["rl"] = "rl"
    next_account: Literal["eval"] = "eval"


class DaytonaControlEndpoint(BaseModel):
    """One explicit nonsecret provider route shared by admission and physical trials."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    api_url: str = Field(pattern=r"^https://[^/]+(?:/.*)?$")
    target: str = Field(min_length=1, pattern=r"^\S+$")
    account: ControlAccount = ControlAccount.RL
    cpu_budget: StrictInt | None = Field(default=None, gt=0, le=256)

    @model_validator(mode="after")
    def require_eval_budget(self):
        if self.account is ControlAccount.EVAL and self.cpu_budget is None:
            raise ValueError("EVAL qualification requires an explicit CPU budget")
        return self
