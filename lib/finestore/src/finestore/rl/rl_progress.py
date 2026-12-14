# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Validate gate results and retained progress records."""

import re
from collections.abc import Iterable
from datetime import datetime, timedelta
from enum import StrEnum
from itertools import pairwise
from typing import Annotated, Any, Literal, TypedDict

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, StrictInt, field_validator, model_validator

GRADER_REPORTS_DIR = "grader_reports"
GRADER_REPORT_FILENAME = "grader_report.json"
CONTROL_COUNT = 5
GB200_H100_EQUIVALENT = 2.5


def config_values(value, prefix: str = "") -> dict[str, object]:
    """Flatten a configuration to its dotted value paths."""
    if isinstance(value, (dict, list)) and value:
        items = value.items() if isinstance(value, dict) else enumerate(value)
        return {
            path: leaf
            for key, child in items
            for path, leaf in config_values(child, f"{prefix}.{key}".lstrip(".")).items()
        }
    return {prefix: value}


class Verdict(StrEnum):
    PASS = "pass"
    FAIL = "fail"
    INVALID = "invalid"


class Effect(StrEnum):
    IMPROVES = "improves"
    TRADE_OFF = "trade-off"
    NO_CHANGE = "no change"
    REGRESSION = "regression"


class Change(StrEnum):
    BETTER = "better"
    WORSE = "worse"
    SAME = "same"
    UNAVAILABLE = "unavailable"
    CHANGED = "changed"


class ComparisonRole(StrEnum):
    OBJECTIVE = "objective"
    GUARD = "guard"
    REQUIREMENT = "requirement"
    REPORTED = "reported"
    SLICE = "slice"


class Invariant(BaseModel):
    name: str
    value: bool | int | float
    limit: bool | int | float
    comparator: Literal["<=", ">=", "=="] | None = None
    holds: bool
    replicate: int = 0


class EvaluationScore(BaseModel):
    profile: str
    step: int
    statistic: str
    final: bool
    comparability: str | None = None


class Comparison(BaseModel):
    metric: str
    role: ComparisonRole
    higher_is_better: bool | None = None
    run: float | None = None
    control: float | None = None
    delta: float | None = None
    delta_percent: float | None = None
    noise_percent: float | None = None
    tolerance: float | None = None
    sd: float | None = None
    df: int | None = None
    n_run: int
    n_control: int
    passes: bool | None = None
    change: Change | None = None
    tasks: int | None = None
    control_min: float | None = None
    control_max: float | None = None
    evaluation_score: EvaluationScore | None = Field(default=None, exclude_if=lambda value: value is None)


Count = Annotated[StrictInt, Field(ge=0)]
Identity = Annotated[str, Field(min_length=1)]
Seconds = Annotated[FiniteFloat, Field(ge=0)]
Fraction = Annotated[FiniteFloat, Field(ge=0, le=1)]


class FailureReason(StrEnum):
    PREEMPTED = "preempted"
    CANCELLED = "cancelled"
    OUT_OF_MEMORY = "out of memory"
    TIMEOUT = "timeout"
    CRASH = "crash"
    INFRASTRUCTURE = "infrastructure"
    UNKNOWN = "unknown"


class InferenceActivity(BaseModel):
    ready_seconds: Annotated[FiniteFloat, Field(gt=0)]
    idle_seconds: Seconds

    @model_validator(mode="after")
    def validate_elapsed(self):
        if self.idle_seconds > self.ready_seconds:
            raise ValueError("Idle time exceeds ready time")
        return self


class AttemptDiagnostics(BaseModel):
    failure: FailureReason | None = None
    error_line: str | None = None
    truncation: dict[Annotated[str, Field(pattern=r"^(0|[1-9][0-9]*)$")], Fraction] = Field(default_factory=dict)
    step_seconds: dict[Literal["rollout", "training", "weight sync", "waiting"], Seconds] = Field(default_factory=dict)
    rollout_archive: bool = False
    storage_bytes: Count | None = None
    inference_activity: InferenceActivity | None = None


_EMPTY_DIAGNOSTICS = AttemptDiagnostics()


class ControlHealth(BaseModel):
    model: Identity
    preset: Identity
    version: Identity | None = None
    pending: Count
    nightly_at: datetime | None = None
    nightly_result: Literal["submitted", "pending", "failed"] | None = None
    description: str | None = None
    summary: str | None = None


class GateResult(BaseModel):
    model_config = ConfigDict(strict=True)
    comparisons: list[Comparison]
    invariants: list[Invariant]
    verdict: Verdict
    effect: Effect | None
    reason: str | None
    attempt_ids: list[Identity]
    replicates: Annotated[StrictInt, Field(gt=0)]


class GradingLatency(TypedDict):
    count: Count
    mean: FiniteFloat | None
    p95: FiniteFloat | None
    max: FiniteFloat | None


class SuccessSummary(TypedDict):
    attempted: Count
    verified: Count
    passed: Count
    verification_coverage: FiniteFloat
    success_rate: FiniteFloat | None


class SubsetSummary(SuccessSummary):
    subset_id: str
    data_sources: list[str]
    verification_statuses: dict[str, Count]
    grading_failures: dict[str, Count]
    rollout_failures: dict[str, Count]
    grading_latency_seconds: GradingLatency


class TaskSummary(SuccessSummary):
    task_id: str
    subset_ids: list[str]


class GraderReport(BaseModel):
    """Stored training and evaluation counts by subset and task."""

    model_config = ConfigDict(strict=True, extra="ignore")
    training: dict[str, list[SubsetSummary]] = Field(default_factory=dict)
    training_tasks: dict[str, list[TaskSummary]] = Field(default_factory=dict)
    evaluation: dict[str, list[SubsetSummary]] = Field(default_factory=dict)
    evaluation_tasks: dict[str, list[TaskSummary]] = Field(default_factory=dict)
    evaluation_duration_seconds: dict[str, FiniteFloat] = Field(default_factory=dict, exclude_if=lambda value: not value)


def iris_window_seconds(started_at: str | None, completed_at: str | None) -> float | None:
    """Return the elapsed time of one native Iris launch."""
    if started_at is None or completed_at is None:
        return None
    try:
        start, finish = datetime.fromisoformat(started_at), datetime.fromisoformat(completed_at)
    except ValueError:
        return None
    if start.utcoffset() != timedelta(0) or finish.utcoffset() != timedelta(0):
        return None
    millis = int(finish.timestamp() * 1000) - int(start.timestamp() * 1000)
    return millis / 1000 if millis >= 0 else None


def iris_allocation(config: dict | None) -> object:
    """Read the Iris allocation from a composed launch."""
    iris = (config or {}).get("iris")
    return iris.get("allocation") if isinstance(iris, dict) else None


class AttemptCompute(BaseModel):
    """Compute consumed by one native attempt in its accelerator's units."""

    accelerator: Identity
    devices: Annotated[StrictInt, Field(gt=0)]
    reserved_gpu_hours: Annotated[FiniteFloat, Field(ge=0)] | None = None
    training_gpu_hours: Annotated[FiniteFloat, Field(ge=0)] | None = None
    step_gpu_hours: dict[Count, Annotated[FiniteFloat, Field(ge=0)]] = Field(default_factory=dict)

    @field_validator("step_gpu_hours")
    @classmethod
    def cumulative_hours(cls, values: dict[int, float]) -> dict[int, float]:
        if any(after < before for before, after in pairwise(values[step] for step in sorted(values))):
            raise ValueError("Cumulative GPU-hours must be non-decreasing")
        return values

    @classmethod
    def from_allocation(
        cls, allocation: object, *, reserved_seconds: float | None, training_seconds: float | None
    ) -> "AttemptCompute | None":
        if not isinstance(allocation, dict):
            return None
        accelerator = allocation.get("gpu_variant")
        nodes, per_node = allocation.get("num_nodes"), allocation.get("gpus_per_node")
        if not isinstance(accelerator, str) or not accelerator:
            return None
        if type(nodes) is not int or nodes <= 0 or type(per_node) is not int or per_node <= 0:
            return None
        devices = nodes * per_node
        return cls(
            accelerator=accelerator,
            devices=devices,
            reserved_gpu_hours=devices * reserved_seconds / 3600 if reserved_seconds is not None else None,
            training_gpu_hours=devices * training_seconds / 3600 if training_seconds is not None else None,
        )


class AttemptSummary(BaseModel):
    model_config = ConfigDict(strict=True, extra="ignore")
    run_id: Identity
    native_run_id: Identity | None = Field(default=None, exclude_if=lambda value: value is None)
    attempt_id: Identity
    label: Identity
    series: str | None = None
    model: Identity | None = None
    preset_version: Identity | None = None
    base_commit: Identity | None = Field(default=None, exclude_if=lambda value: value is None)
    base_preset_version: Identity | None = Field(default=None, exclude_if=lambda value: value is None)
    evaluation_data_identity: Identity | None = Field(default=None, exclude_if=lambda value: value is None)
    is_control: bool | None = Field(default=None, exclude_if=lambda value: value is None)
    user: Identity | None = None
    branch: str | None = None
    commit: Identity | None = None
    settings: list[str] = Field(default_factory=list)
    launch_config: dict[str, Any] | None = Field(default=None, exclude_if=lambda value: value is None)
    comparison_config: dict[str, Any] | None = Field(default=None, exclude_if=lambda value: value is None)
    dirty: bool | None = None
    pr_number: Annotated[StrictInt, Field(gt=0)] | None = None
    cluster: Identity | None = None
    issue: StrictInt | None = None
    iris_job_id: str | None = None
    wandb_url: str | None = None
    grafana_url: str | None = None
    evaluations: list[Comparison] = Field(default_factory=list)
    grader_report: GraderReport | None = None
    engine: dict[str, Any] | None = None
    gate_result: GateResult | None = None
    gate: str | None = None
    failed_facts: list[str] = Field(default_factory=list)
    run_date: str | None
    started_at: str | None
    completed_at: str | None
    elapsed_seconds: Annotated[FiniteFloat, Field(ge=0)] | None
    elapsed_excluding_eval_seconds: Annotated[FiniteFloat, Field(ge=0)] | None = None
    compute: AttemptCompute | None = Field(default=None, exclude_if=lambda value: value is None)
    diagnostics: AttemptDiagnostics = Field(
        default_factory=AttemptDiagnostics, exclude_if=lambda value: value == _EMPTY_DIAGNOSTICS
    )
    timing_scope: Identity
    status: Literal["running", "succeeded", "failed"]
    optimizer_steps: Count | None
    planned_updates: Count | None = None
    measured_updates: list[Count] | None = None
    source_revision: Identity
    data_identity: Identity | None
    initializer_identity: Identity
    artifact_uri: str | None
    evidence: list[str]

    @field_validator("diagnostics", mode="before")
    @classmethod
    def _legacy_diagnostics(cls, value):
        return {} if value is None else value

    @field_validator("run_date", "started_at", "completed_at")
    @classmethod
    def utc_timestamp(cls, value):
        if value is not None:
            parsed = datetime.fromisoformat(value)
            if parsed.utcoffset() != timedelta(0):
                raise ValueError("Run timestamps must explicitly use UTC")
        return value

    @model_validator(mode="after")
    def valid_outcome(self):
        if self.elapsed_seconds is not None and self.completed_at is None:
            raise ValueError("Terminal attempts require a completion timestamp")
        gate = self.gate_result
        if gate is not None and len(gate.attempt_ids) == gate.replicates and self.attempt_id in gate.attempt_ids:
            replicate = gate.attempt_ids.index(self.attempt_id)
            self.failed_facts = list(
                dict.fromkeys(
                    [
                        *self.failed_facts,
                        *(fact.name for fact in gate.invariants if not fact.holds and fact.replicate == replicate),
                    ]
                )
            )
        if self.failed_facts:
            self.status = "failed"
        return self


def is_main_control(record: AttemptSummary) -> bool:
    """Check that a control was launched from its recorded main commit."""
    return bool(
        record.is_control
        and record.branch == "main"
        and record.dirty is False
        and record.base_commit
        and record.commit
        and (
            record.commit == record.base_commit
            or (re.fullmatch(r"[0-9a-f]{7,40}", record.commit) and record.base_commit.startswith(record.commit))
        )
    )


def completed_controls(
    records: Iterable[AttemptSummary],
    *,
    model: str | None = None,
    preset: str | None = None,
    version: str | None = None,
    limit: int | None = None,
) -> list[AttemptSummary]:
    """Select the most recent completed control attempt from each matching native run."""
    ordered = sorted(
        (
            record
            for record in records
            if is_main_control(record)
            and record.status == "succeeded"
            and record.artifact_uri
            and record.completed_at
            and (model is None or record.model == model)
            and (preset is None or record.series == preset)
            and (version is None or record.preset_version == version)
        ),
        key=lambda record: (datetime.fromisoformat(record.completed_at or ""), record.run_id, record.attempt_id),
        reverse=True,
    )
    by_run: dict[tuple[str, str | None, str | None, str | None], AttemptSummary] = {}
    for record in ordered:
        identity = (record.native_run_id or record.run_id, record.model, record.series, record.preset_version)
        by_run.setdefault(identity, record)
    return list(by_run.values())[:limit]
