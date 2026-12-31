# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Validate gate results and retained progress records."""

import re
from collections.abc import Iterable
from datetime import datetime, timedelta
from enum import StrEnum
from itertools import pairwise
from typing import Annotated, Any, Literal, NamedTuple, TypedDict
from urllib.parse import urlencode

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    FiniteFloat,
    StrictInt,
    field_validator,
    model_validator,
)

GRADER_REPORTS_DIR = "grader_reports"
GRADER_REPORT_FILENAME = "grader_report.json"
CONTROL_COUNT = 5
GB200_H100_EQUIVALENT = 2.5
RL_PROGRESS_URL = "https://applets.marina.oa.dev/a/6c971887-1e22-45b1-9dcb-dd775829df57/"


class PresetDescription(NamedTuple):
    summary: str
    purpose: str


TRACKED_PRESETS: dict[tuple[str, str], PresetDescription] = {
    ("mochi", "big-mochi"): PresetDescription(
        "Long-running Mochi RL with checkpoint evaluation",
        "Trains Big Mochi with restartable checkpoints and tracks evaluation scores across training.",
    ),
    ("mochi", "learning-medium"): PresetDescription(
        "Mochi learning: EvalLite gain after 10 updates",
        "Trains Mochi for 10 updates on snowball-100k on one rack of 60 GB200s. "
        "Scores the EvalLite active set before and after training to compare the final family mean and score gain.",
    ),
    ("mochi", "speed-medium"): PresetDescription(
        "Mochi training speed: seconds per update, one GB200 rack",
        "Runs 10 Mochi updates on one rack of 60 GB200s with 32 prompts and eight answers per prompt. Measures median "
        "seconds over updates 2 through 10 to detect changes in training-loop speed. Nightly controls alternate with "
        "learning-medium.",
    ),
    ("snowball", "data-short"): PresetDescription(
        "Task screening: share of prompts with mixed pass/fail",
        "Samples 256 candidate prompts and generates four answers each with Snowball on 8 H100s. Measures how often a "
        "prompt gets both passing and failing answers to screen task selections for training.",
    ),
    ("snowball", "learning-medium"): PresetDescription(
        "Learning: EvalLite gain after 25 updates",
        "Trains Snowball for 25 updates on snowball-100k with 40 H100s and scores the EvalLite pool before and after "
        "training. Measures the family mean and gain per GPU-hour to compare objectives, optimizers, sampling, batch "
        "shapes or initial weights.",
    ),
    ("snowball", "speed-long"): PresetDescription(
        "Sustained speed: median seconds, updates 3 to 20",
        "Runs 20 asynchronous Snowball updates on 32 H100s with the speed-medium layout. Measures median seconds over "
        "updates 3 through 20 with a policy agreement guard. Use the longer window to measure grading, admission or "
        "throughput changes.",
    ),
    ("snowball", "speed-medium"): PresetDescription(
        "Training speed: seconds per update, 10 async updates",
        "Runs 10 asynchronous Snowball updates on 32 H100s with 128 prompts and four answers per prompt. "
        "Measures median seconds over updates 2 through 10 to check trainer and rollout speed. "
        "A guard measures policy agreement between the trainer and inference engines.",
    ),
    ("snowball", "speed-short"): PresetDescription(
        "Inference speed: tokens/s per GPU on 8 H100s",
        "Generates four 4,096-token answers for each of 512 prompts with Snowball (Grug 67B-A2B) on 8 H100s. Measures "
        "tokens per second per GPU to screen inference changes. A separate EvalLite pass guards quality.",
    ),
}


def attempt_url(run_id: str, attempt_id: str, *, applet_url: str = RL_PROGRESS_URL) -> str:
    """Link to the selected attempt on the RL progress applet."""
    return applet_url + "#" + urlencode({"run": run_id, "attempt": attempt_id})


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


Count = Annotated[StrictInt, Field(ge=0)]
StepKey = Annotated[
    Count, BeforeValidator(lambda value: int(value) if isinstance(value, str) and value.isdecimal() else value)
]
Identity = Annotated[str, Field(min_length=1)]
Seconds = Annotated[FiniteFloat, Field(ge=0)]
Fraction = Annotated[FiniteFloat, Field(ge=0, le=1)]
MIN_COVERAGE = 0.8


class EvalPoint(BaseModel):
    """One checkpoint score for an evaluation suite or a benchmark within it."""

    suite: Identity
    suite_name: Identity | None = Field(default=None, exclude_if=lambda value: value is None)
    panel: Literal["final"] | None = Field(default=None, exclude_if=lambda value: value is None)
    benchmark: Identity | None = None
    metric: Identity
    step: Count
    value: FiniteFloat | None
    n_scored: Count | None = None
    n_expected: Count | None = None
    truncated: Fraction | None = None
    eligible: bool | None = Field(default=None, exclude_if=lambda value: value is None)
    comparability: Identity | None = None
    record: Identity | None = None

    @property
    def key(self) -> str:
        return "/".join(part for part in (self.suite, self.benchmark, self.metric) if part)

    @property
    def complete(self) -> bool:
        if self.value is None:
            return False
        if self.eligible is not None:
            return self.eligible
        if self.n_scored is None or not self.n_expected:
            return True
        return self.n_scored >= self.n_expected * (1 if self.benchmark is None else MIN_COVERAGE)


class ResumePoint(BaseModel):
    attempt_id: Identity
    step: Count


class TrainingStep(BaseModel):
    """Training metrics written at an optimizer step by this attempt."""

    step: Count
    reward: FiniteFloat | None = Field(default=None, exclude_if=lambda value: value is None)
    update_seconds: Seconds | None = Field(default=None, exclude_if=lambda value: value is None)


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
    step_gpu_hours: dict[StepKey, Annotated[FiniteFloat, Field(ge=0)]] = Field(default_factory=dict)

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
    hublot_url: Annotated[str, Field(pattern=r"^https://iris\.oa\.dev/proxy/[^/?#]+/$")] | None = None
    wandb_url: str | None = None
    grafana_url: str | None = None
    evals: list[EvalPoint] = Field(default_factory=list, exclude_if=lambda value: not value)
    training_steps: list[TrainingStep] | None = Field(default=None, exclude_if=lambda value: value is None)
    result_step: Count | None = Field(default=None, exclude_if=lambda value: value is None)
    resumed_from: ResumePoint | None = Field(default=None, exclude_if=lambda value: value is None)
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

    @model_validator(mode="before")
    @classmethod
    def _legacy_evaluations(cls, value):
        if not isinstance(value, dict):
            return value
        record = dict(value)
        if record.get("evals") is None:
            record.pop("evals", None)
        diagnostics = record.get("diagnostics")
        truncation = diagnostics.get("truncation", {}) if isinstance(diagnostics, dict) else {}
        if not isinstance(truncation, dict):
            truncation = {}
        if isinstance(diagnostics, dict) and "truncation" in diagnostics:
            record["diagnostics"] = {key: fact for key, fact in diagnostics.items() if key != "truncation"}
        if "evaluations" in record:
            legacy = record.pop("evaluations")
            if not isinstance(legacy, list) or any(not isinstance(row, dict) for row in legacy):
                raise ValueError("Stored evaluations must be a list of comparisons")
            points = []
            for row in legacy:
                score = row.get("evaluation_score")
                if not isinstance(score, dict):
                    label = row.get("metric")
                    if not isinstance(label, str):
                        continue
                    name, _, metric = label.partition("/")
                    suite, _, step = name.rpartition("@")
                    if not suite or not step.isdecimal() or not metric:
                        continue
                    score = {"profile": suite, "statistic": metric, "step": int(step)}
                suite, statistic, step = score.get("profile"), score.get("statistic"), score.get("step")
                if not isinstance(statistic, str):
                    raise ValueError("Stored evaluation requires a statistic")
                if score.get("final") or ("final" not in score and step == record.get("optimizer_steps")):
                    record.setdefault("result_step", step)
                benchmark, _, metric = statistic.rpartition("/")
                points.append(
                    dict(
                        suite=suite,
                        benchmark=benchmark or None,
                        metric=metric,
                        step=step,
                        value=row.get("run"),
                        comparability=score.get("comparability"),
                        truncated=truncation.get(str(step)) if not benchmark else None,
                    )
                )
            if points:
                record.setdefault("evals", points)
        return record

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
