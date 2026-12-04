# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Attempt receipts, metrics, evaluation scores and traces shared by RL writers and readers.

Metrics are keyed by attempt, step and name. A resumed history contains only its
recorded checkpoint ancestors, bounded by each continuation's starting step.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, StrictInt, field_validator, model_validator
from rigging.filesystem.storage_path import prefix_join
from rltypes.grading import Outcome
from rltypes.task_errors import ErrorCategory, RetryDisposition

from finestore.layout import OnConflict
from finestore.reader import ReadView
from finestore.rl.rollouts import ROLLOUT_ATTEMPTS_TABLE, read_rollout_attempts
from finestore.rl.strata import TaskStrata
from finestore.schema import arrow_schema
from finestore.store import DataStore, DataTable

Identity = Annotated[str, Field(min_length=1)]
RL_WANDB_PROJECT = "marin-rl"

RUN_RECORDS_SUBDIRECTORY = "run-records"
METRICS_TABLE = "metrics"
ATTEMPTS_TABLE = "attempts"
EVALUATIONS_TABLE = "evaluations"
EVALUATION_TRACES_TABLE = "evaluation_traces"
EVAL_ONLY_STEP = -1
METRIC_ATTEMPT_IDS = "metric_attempt_ids"
METRIC_METADATA_KEYS = frozenset(("step", "attempt_id", METRIC_ATTEMPT_IDS))


class LaunchState(StrEnum):
    PREPARED = "prepared"
    SUBMITTED = "submitted"
    SUCCEEDED = "succeeded"
    FAILED = "failed"

    @property
    def is_terminal(self) -> bool:
        return self in (LaunchState.SUCCEEDED, LaunchState.FAILED)


class ExportedPolicy(BaseModel):
    policy_export_uri: str
    global_step: int
    tokenizer_uri: str | None
    tokenizer_revision: str | None
    checkpoint_root: str
    terminal_manifest_uri: str


class LaunchResult(BaseModel):
    state: LaunchState
    run_id: str | None = None
    attempt_id: str | None = None
    iris_job_id: str | None = None
    iris_job_state: str | None = None
    provenance: dict[str, Any] | None = None
    runtime_profile: str | None = None
    model: ExportedPolicy | None = None
    failure: str | None = None
    started_at: str | None = None
    finished_at: str | None = None


class LaunchReceipt(BaseModel):
    config: dict[str, Any]
    result: LaunchResult


class CheckpointReference(BaseModel):
    export_root: str
    attempt_id: str
    step: int


class RunIndexIdentity(BaseModel):
    """Configuration identity and provenance shared by an attempt's public links."""

    model_config = ConfigDict(frozen=True, extra="ignore")
    run_id: Identity
    model: Identity
    preset: Identity
    preset_version: Identity
    is_control: bool = False
    wandb_project: Identity = RL_WANDB_PROJECT
    user: Identity
    branch: str | None
    source_revision: Identity
    tree_hash: Identity | None = None
    base_commit: Identity | None = None
    base_preset_version: Identity | None = None
    dirty: bool
    pr_number: Annotated[StrictInt, Field(gt=0)] | None = None
    submitted_at: str | None = None

    @property
    def wandb_tags(self) -> list[str]:
        tags = [f"model:{self.model}", f"preset:{self.preset}", f"version:{self.preset_version}", f"user:{self.user}"]
        if self.branch is not None:
            tags.append(f"branch:{self.branch}")
        return tags


class RolloutMetadata(BaseModel):
    """Generation metadata shared by the rollout conversations of one run attempt."""

    tokenizer_uri: Identity
    tokenizer_revision: str | None = None
    tokenizer_fingerprint: Identity
    inference_backend: Identity


class AttemptRecord(BaseModel):
    """One native attempt with its receipt, startup facts and checkpoint parent."""

    model_config = ConfigDict(frozen=True)

    run_id: str
    attempt_id: str
    started_at: str | None = None
    iris_job_id: str | None = None
    vllm_version: str | None = None
    metrics_started_at: str | None = None
    evaluation_storage_version: Literal[1] | None = None
    rollout_metadata: RolloutMetadata | None = None
    resumed_step: int | None = None
    parent: CheckpointReference | None = None
    config: dict[str, Any] | None = None
    result: LaunchResult | None = None
    issue: int | None = None
    index: RunIndexIdentity | None = None
    interruption: Literal["coordinator_terminated"] | None = None
    elapsed_excluding_eval_seconds: Annotated[FiniteFloat, Field(ge=0)] | None = None

    @property
    def index_run_id(self) -> str:
        """Return the cross-system identity when this attempt has one."""
        return self.index.run_id if self.index is not None else self.run_id

    @property
    def native(self) -> LaunchReceipt:
        """Return the native receipt of an Iris-launched attempt."""
        if self.config is None:
            raise ValueError(f"Attempt {self.attempt_id} has no native launch receipt")
        result = self.result or LaunchResult(
            state=LaunchState.SUBMITTED if self.started_at is not None else LaunchState.PREPARED,
            run_id=self.run_id,
            attempt_id=self.attempt_id,
            iris_job_id=self.iris_job_id,
            started_at=self.started_at,
        )
        return LaunchReceipt(config=self.config, result=result)


class MetricRow(BaseModel):
    attempt_id: str
    step: int
    name: str
    value: float


class AttemptRow(BaseModel):
    attempt_id: str
    field: str
    value_json: str


_LEGACY_VERIFICATION_STATUS = {
    "verified": Outcome.GRADED.value,
    "error": Outcome.INFRA_ERROR.value,
}


def normalize_verification_status(value: str) -> str:
    """Normalize legacy persisted verification status strings to canonical Outcome values."""
    return _LEGACY_VERIFICATION_STATUS.get(value, value)


def normalize_verification_record(raw: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize both canonical GradeResult and legacy verification dicts on ingestion."""
    status = raw.get("status")
    return {
        **raw,
        "status": normalize_verification_status(status) if isinstance(status, str) else status,
        "reason": raw.get("reason") if "reason" in raw else raw.get("error"),
        "score": raw.get("score") if "score" in raw else raw.get("reward"),
    }


class EvaluationAnswerRow(BaseModel):
    ordinal: int
    native_uid: str
    optimization_reward: float
    verifier_score: float | None
    raw_verifier_score: float | None
    score_min: float | None
    score_max: float | None
    verification_status: str | None
    passed: bool
    outcome: str
    error_type: str | None
    error_treatment: str | None
    response_token_count: int | None = None
    rollout_id: str | None = None

    @field_validator("verification_status", mode="before")
    @classmethod
    def _normalize_legacy_status(cls, value: Any) -> Any:
        return normalize_verification_status(value) if isinstance(value, str) else value


class EvaluationTaskRow(BaseModel):
    attempt_id: str
    step: int
    evaluation: str
    panel_name: str | None
    panel_version: str | None
    task_id: str
    data_source: str | None
    strata: TaskStrata
    task_digest: str | None = None
    score: float | None
    outcome: str
    error_type: str | None
    answers: list[EvaluationAnswerRow]
    model: str | None = None
    model_source_identity: str | None = None
    starting_checkpoint_identity: str | None = None

    @model_validator(mode="before")
    @classmethod
    def read_legacy_agentic(cls, value: Any) -> Any:
        if isinstance(value, dict) and isinstance(value.get("agentic"), bool):
            strata = value.get("strata", {})
            if isinstance(strata, dict) and strata.get("agentic") is None:
                return {**value, "strata": {**strata, "agentic": value["agentic"]}}
        return value


class EvaluationTraceVerification(BaseModel):
    """The verifier verdict before score normalization."""

    status: str
    reason: str | None
    score: float | None
    passed: bool | None
    score_min: float
    score_max: float

    @model_validator(mode="before")
    @classmethod
    def _normalize_legacy_verification(cls, value: Any) -> Any:
        return normalize_verification_record(value) if isinstance(value, Mapping) else value


class EvaluationTraceFailure(BaseModel):
    """Task failure identity with only the structured retry fields."""

    exception_type: str
    category: ErrorCategory
    cause_type: str | None
    operation: str | None
    provider_status_code: int | None
    retry_disposition: RetryDisposition


class EvaluationTraceRow(BaseModel):
    """One evaluation answer or intermediate turn with optional transcript and verdict."""

    attempt_id: str
    step: int
    evaluation: str
    trace_index: int
    ordinal: int
    native_uid: str
    task_id: str | None
    data_source: str | None
    is_last_step: bool
    prompt_token_ids: list[int] | None
    response_token_ids: list[int] | None
    input_prompt: str | None
    output_response: str | None
    score: float
    token_rewards: list[float] | None
    stop_reason: str | None
    exception_type: str | None
    error_treatment: str | None
    failure: EvaluationTraceFailure | None = None
    env_class: str
    subset_id: str | None
    verification: EvaluationTraceVerification | None
    # Harness messages may contain tool calls, multimodal content, and provider-specific fields.
    messages_json: str | None


_TABLES: dict[str, tuple[type[BaseModel], tuple[str, ...]]] = {
    METRICS_TABLE: (MetricRow, ("attempt_id", "step", "name")),
    ATTEMPTS_TABLE: (AttemptRow, ("attempt_id", "field")),
    EVALUATIONS_TABLE: (EvaluationTaskRow, ("attempt_id", "step", "evaluation", "task_id")),
    EVALUATION_TRACES_TABLE: (EvaluationTraceRow, ("attempt_id", "step", "evaluation", "trace_index")),
}


@dataclass(frozen=True)
class LineageEntry:
    records_root: str
    record: AttemptRecord
    through_step: int | None


def run_records_root(export_root: str) -> str:
    return prefix_join(export_root, RUN_RECORDS_SUBDIRECTORY)


def register_run_tables(store: DataStore) -> dict[str, DataTable]:
    """Register the run tables with their shared schemas and primary keys."""
    return {
        name: store.table(name, primary_key=key, schema=arrow_schema(model), on_conflict=OnConflict.SUPERSEDE)
        for name, (model, key) in _TABLES.items()
    }


def update_attempt(store: DataStore, record: AttemptRecord, *, base: ReadView | None = None) -> None:
    """Commit an attempt update, guarding its table against concurrent writes when a base is supplied."""
    values = record.model_dump(mode="json", exclude_unset=True)
    values.pop("attempt_id")
    rows = [
        AttemptRow(attempt_id=record.attempt_id, field=name, value_json=json.dumps(value)).model_dump()
        for name, value in values.items()
    ]
    table = register_run_tables(store)[ATTEMPTS_TABLE]
    if base is None:
        table.extend(rows)
        store.flush()
    else:
        with store.transaction(base=base) as transaction:
            transaction.require_unchanged(ATTEMPTS_TABLE)
            transaction.table(ATTEMPTS_TABLE).extend(rows)


def write_attempt(export_root: str, record: AttemptRecord) -> None:
    """Commit one attempt update to its export root."""
    with DataStore.open(run_records_root(export_root)) as store:
        update_attempt(store, record)


def _records(rows: Iterable[dict[str, Any]]) -> dict[str, AttemptRecord]:
    records: dict[str, dict[str, Any]] = {}
    for row in rows:
        records.setdefault(row["attempt_id"], {})[row["field"]] = json.loads(row["value_json"])
    for values in records.values():
        if values.get("issue") == "opted_out":
            values["issue"] = None
    return {attempt_id: AttemptRecord(attempt_id=attempt_id, **values) for attempt_id, values in records.items()}


def _attempt(view: ReadView, attempt_id: str) -> AttemptRecord | None:
    return _records(view.iter_rows(ATTEMPTS_TABLE, where=[("attempt_id", "==", attempt_id)])).get(attempt_id)


def read_attempt(export_root: str, attempt_id: str) -> AttemptRecord | None:
    """Read one attempt, including its native receipt and startup facts."""
    return _attempt(ReadView(run_records_root(export_root)), attempt_id)


def read_attempts(export_root: str, *, view: ReadView | None = None) -> dict[str, AttemptRecord]:
    """Read attempts from an export root, using an existing pinned snapshot when supplied."""
    snapshot = view if view is not None else ReadView(run_records_root(export_root))
    return _records(snapshot.iter_rows(ATTEMPTS_TABLE))


def _lineage(export_root: str, attempt_id: str, views: dict[str, ReadView]) -> tuple[LineageEntry, ...]:
    history = []
    seen = set()
    through_step = None
    while True:
        records_root = run_records_root(export_root)
        identity = (records_root, attempt_id)
        if identity in seen:
            raise ValueError(f"Checkpoint ancestry contains a cycle at {identity}")
        seen.add(identity)
        if records_root not in views:
            views[records_root] = ReadView(records_root)
        record = _attempt(views[records_root], attempt_id)
        if record is None:
            return tuple(history)
        history.append(LineageEntry(records_root, record, through_step))
        if record.resumed_step is None or record.resumed_step == 0:
            return tuple(history)
        if record.parent is None:
            return tuple(history)
        bound = record.parent.step
        through_step = bound if through_step is None else min(through_step, bound)
        export_root, attempt_id = record.parent.export_root, record.parent.attempt_id


def attempt_lineage(export_root: str, attempt_id: str) -> tuple[LineageEntry, ...]:
    """Return newest-first checkpoint ancestry with inclusive through_step bounds."""
    return _lineage(export_root, attempt_id, {})


def read_attempt_metrics(export_root: str, attempt_id: str) -> dict[int, dict[str, Any]]:
    """Join bounded history by step, retaining each metric's source attempt.

    The step's attempt_id names its latest contributor; metric_attempt_ids
    identifies the writer of each numeric value in a joined step.
    """
    views: dict[str, ReadView] = {}
    history = _lineage(export_root, attempt_id, views)
    metrics: dict[int, dict[str, Any]] = {}
    for entry in reversed(history):
        for row in views[entry.records_root].iter_rows(
            METRICS_TABLE, where=[("attempt_id", "==", entry.record.attempt_id)]
        ):
            step = row["step"]
            if entry.through_step is not None and step > entry.through_step:
                continue
            values = metrics.setdefault(step, {"step": step, METRIC_ATTEMPT_IDS: {}})
            values["attempt_id"] = entry.record.attempt_id
            values[METRIC_ATTEMPT_IDS][row["name"]] = entry.record.attempt_id
            values[row["name"]] = row["value"]
    return dict(sorted(metrics.items()))


def write_evaluations(
    export_root: str, rows: Sequence[EvaluationTaskRow], *, traces: Iterable[EvaluationTraceRow] | None = None
) -> None:
    """Commit one evaluation's scores and optional full traces together."""
    if not rows and traces is None:
        return
    with DataStore.open(run_records_root(export_root)) as store:
        register_run_tables(store)
        with store.unbounded_transaction() as transaction:
            transaction.table(EVALUATIONS_TABLE).extend(row.model_dump() for row in rows)
            if traces is not None:
                transaction.table(EVALUATION_TRACES_TABLE).extend(row.model_dump() for row in traces)


def _evaluation_filters(attempt_id: str, evaluation: str | None, step: int | None) -> list[tuple[str, str, object]]:
    where: list[tuple[str, str, object]] = [("attempt_id", "==", attempt_id)]
    if evaluation is not None:
        where.append(("evaluation", "==", evaluation))
    if step is not None:
        where.append(("step", "==", step))
    return where


def read_evaluations(
    export_root: str, *, attempt_id: str, evaluation: str | None = None, step: int | None = None
) -> list[EvaluationTaskRow]:
    """Read one attempt's scores, optionally limited to a profile or step."""
    view = ReadView(run_records_root(export_root))
    where = _evaluation_filters(attempt_id, evaluation, step)
    return [EvaluationTaskRow.model_validate(row) for row in view.iter_rows(EVALUATIONS_TABLE, where=where)]


def iter_evaluation_traces(
    export_root: str, *, attempt_id: str, evaluation: str | None = None, step: int | None = None
) -> Iterator[EvaluationTraceRow]:
    """Yield evaluation traces ordered by step, profile and trace index."""
    view = ReadView(run_records_root(export_root))
    where = _evaluation_filters(attempt_id, evaluation, step)
    for row in view.iter_rows(EVALUATION_TRACES_TABLE, where=where):
        yield EvaluationTraceRow.model_validate(row)


def use_canonical_rollouts(view: ReadView) -> bool:
    """Return True when a run-records store holds canonical ``rollout_attempts`` without legacy ``evaluations``.

    Historical and live SkyRL runs that still write ``evaluations`` alongside v1 ``rollout_attempts``
    (which lack ``task_identity`` and ``error_treatment``) keep reading ``evaluations`` until SkyRL
    stops calling ``write_evaluations`` and historical roots are migrated by ``zephyr_migrate_rollouts``.
    """
    tables = set(view.table_names())
    return EVALUATIONS_TABLE not in tables and ROLLOUT_ATTEMPTS_TABLE in tables


def attempt_evidence_digest(export_root: str, attempt_id: str) -> str:
    """Hash the metrics and evaluations consumed for this attempt, including bounded ancestors."""
    metrics = read_attempt_metrics(export_root, attempt_id)
    view = ReadView(run_records_root(export_root))
    if use_canonical_rollouts(view):
        eval_records = [
            row.model_dump(mode="json")
            for row in sorted(
                read_rollout_attempts(view, attempt_id=attempt_id, phase="eval"),
                key=lambda row: (row.evaluation or "", row.evaluation_step or -1, row.task_id, row.rollout_id),
            )
        ]
    else:
        eval_records = [
            row.model_dump(mode="json")
            for row in sorted(
                read_evaluations(export_root, attempt_id=attempt_id),
                key=lambda row: (row.evaluation, row.step, row.task_id),
            )
        ]
    evidence = (metrics, eval_records)
    return hashlib.sha256(json.dumps(evidence, sort_keys=True).encode()).hexdigest()
