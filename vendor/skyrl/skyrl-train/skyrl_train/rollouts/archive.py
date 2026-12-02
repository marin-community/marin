"""Project completed native rollout groups into the FineStore log."""

from collections import defaultdict
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, replace
import json
from typing import Any

import numpy as np
from pydantic_core import to_json

from finestore.rl.rollouts import (
    RolloutArray,
    RolloutConversation,
    RolloutFailure,
    RolloutGrade,
    RolloutLog,
    RolloutOutput,
    RolloutRecord,
    RolloutTrainingRow,
    RolloutTurn,
)
from rigging.redaction import redact_string, redact_value
from rigging.task_errors import ErrorIdentity
from rolloutengine.models import ConversationRecord, RolloutStep
from skyrl_gym.task_records import StepReward
from taskcompendium.grading_result import GRADING_DURATION_SECONDS, GRADING_FAILURE, GradeResult, GradingFailure
from taskcompendium.runtime.grading import DIAGNOSTIC_OUTPUT_BYTES

from skyrl_train.json_serialization import to_jsonable
from skyrl_train.rollouts.training_record import TrainingRollout
from skyrl_train.task_inputs import TaskInput
from skyrl_train.trajectory_runners.trajectory_retention_config import redact_field_paths, redaction_covers
from skyrl_train.trajectory_runners.types import BatchMetadata, TrajectoryBatch, TrajectoryID

_GRADE_PROCESS_FIELDS = frozenset(
    (
        "stdout",
        "stderr",
        "exit_code",
        "exit_reason",
        "stdout_truncated",
        "stderr_truncated",
        GRADING_DURATION_SECONDS,
        GRADING_FAILURE,
    )
)
_GRADE_JSON_LIMIT = 32 * 1024
_GRADE_REASON_LIMIT = 2048
_OPTIMIZER_COLUMNS = frozenset(("prompt_token_ids", "response_ids", "loss_masks", "rewards"))
_TRAINING_CONTENT = frozenset(
    ("evidence_messages", "server_errors", "response_span_tags", "reasoning_span_violation_tokens")
)
_TRAINING_GRADES = frozenset(("verification_results", "verifier_tests"))
_TRAINING_FAILURES = frozenset(("error_identities", "exception_types", "server_errors"))


@dataclass(frozen=True)
class CompletedRollout:
    rollout: TrainingRollout
    task: TaskInput
    trajectory_id: TrajectoryID
    retry_index: int
    finished_at_ms: int
    group_graded: bool = False


def rollouts_for_rows(batch: TrajectoryBatch, completed: tuple[CompletedRollout, ...]) -> tuple[CompletedRollout, ...]:
    """Match whole-attempt or turn-wise optimizer rows to their completed attempt."""
    row_ids = batch.get("trajectory_ids")
    if row_ids is None:
        return completed
    by_trajectory = {item.trajectory_id.to_string(): item for item in completed}
    return tuple(by_trajectory[item.to_string()] for item in row_ids)


@dataclass
class RolloutArchive:
    export_path: str
    attempt_id: str
    run_id: str | None
    redact_fields: tuple[str, ...]
    log: RolloutLog = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.log = RolloutLog(self.export_path)

    def close(self) -> None:
        self.log.close()

    def write_group(
        self,
        completed: tuple[CompletedRollout, ...],
        metadata: BatchMetadata,
        sampling: Mapping[str, Any],
        group_id: str | None,
        batch: TrajectoryBatch | None,
    ) -> None:
        """Write every finished attempt, assigning optimizer rows to their final attempt."""
        if not completed:
            return
        hide_content = self.redacts("prompt") or self.redacts("response")
        hide_grades = self.redacts("verification_result") or self.redacts("verifier")
        hide_failure = any(self.redacts(path) for path in ("failure", "disposition"))
        redact_metrics = self.redacts("metrics")
        excluded = _OPTIMIZER_COLUMNS | {"rollout_metrics"}
        if hide_content:
            excluded |= _TRAINING_CONTENT
        if hide_grades or hide_content:
            excluded |= _TRAINING_GRADES
        if hide_failure:
            excluded |= _TRAINING_FAILURES
        if redact_metrics:
            excluded |= {"env_metrics", "verification_results"}
        training_rows = _training_rows(batch, completed, excluded=excluded, hide_content=hide_content)
        # Aggregate metric names can differ from their source names.
        group_metrics = None if batch is None or redact_metrics else _json(batch.get("rollout_metrics") or {})
        records = []
        for finished in completed:
            task = finished.task
            source = task.spec.task.source
            rollout = finished.rollout
            trajectory = finished.trajectory_id
            assert rollout.rollout_id is not None
            identity = task.metadata.evaluation_identity
            task_metadata = asdict(task.metadata)
            task_metadata["evaluation_identity"] = None if identity is None else identity.model_dump(mode="json")
            task_config = None
            if not self.redacts("task_config"):
                task_config = _task_config(task, hide_content=hide_content, hide_grades=hide_grades)
            records.append(
                RolloutRecord(
                    attempt_id=self.attempt_id,
                    rollout_id=rollout.rollout_id,
                    run_id=self.run_id,
                    phase=metadata.training_phase,
                    evaluation=metadata.evaluation,
                    policy_step=metadata.global_step,
                    group_id=group_id or trajectory.instance_id,
                    repetition_index=trajectory.repetition_id,
                    retry_index=finished.retry_index,
                    finished_at_ms=finished.finished_at_ms,
                    task_id=rollout.task_id,
                    harness=task.spec.harness,
                    data_source=task.metadata.data_source,
                    source_dataset=source.dataset,
                    source_revision=source.revision,
                    source_row=source.row,
                    task_digest=None if identity is None else identity.task_digest,
                    native_uid=task.metadata.uid,
                    task_metadata_json=_json(task_metadata),
                    task_config_json=task_config,
                    sampling_json=_json(sampling),
                    group_grader_json=None
                    if hide_grades or task.group_grader is None
                    else _json(
                        {"name": task.group_grader.name, "parameters": json.loads(task.group_grader.parameters_json)}
                    ),
                    stop_reason=rollout.stop_reason,
                    conversations=[
                        _conversation(
                            item, hide_content=hide_content, hide_grades=hide_grades, redact_metrics=redact_metrics
                        )
                        for item in rollout.conversations
                    ],
                    grades=[]
                    if hide_grades
                    else _rollout_grades(finished, hide_content=hide_content, redact_metrics=redact_metrics),
                    failure=None if hide_failure else _failure(rollout.failure),
                    outputs=[]
                    if hide_content or hide_grades or self.redacts("outputs")
                    else [RolloutOutput(path=path, data=data) for path, data in rollout.outputs.items()],
                    metrics_json=_metrics(rollout.metrics, self.redact_fields),
                    training_rows=training_rows.get(trajectory.to_string(), []),
                    group_metrics_json=group_metrics,
                )
            )
        self.log.write(records)

    def redacts(self, path: str) -> bool:
        return redaction_covers(self.redact_fields, path)


def _task_config(task: TaskInput, *, hide_content: bool, hide_grades: bool) -> str:
    config = task.spec.model_dump(mode="json")
    if hide_content:
        config["task"].pop("context", None)
    if hide_content or hide_grades:
        for key in ("grader", "resources"):
            config["task"].pop(key, None)
    return _json(config)


def _rollout_grades(finished: CompletedRollout, *, hide_content: bool, redact_metrics: bool) -> list[RolloutGrade]:
    rollout = finished.rollout
    if rollout.task_grade is None or rollout.task_grade is rollout.grade:
        return [_grade("task", rollout.grade, hide_content=hide_content, redact_metrics=redact_metrics)]
    return [
        _grade("task", rollout.task_grade, hide_content=hide_content, redact_metrics=redact_metrics),
        _grade(
            "group" if finished.group_graded else "rollout",
            rollout.grade,
            hide_content=hide_content,
            redact_metrics=redact_metrics,
        ),
    ]


def _json(value: object) -> str:
    return to_json(redact_value(to_jsonable(value)), inf_nan_mode="null").decode()


def _metrics(values: Mapping[str, Any], redact_fields: tuple[str, ...]) -> str | None:
    if "metrics" in redact_fields:
        return None
    record = {"metrics": to_jsonable(values)}
    redact_field_paths(record, redact_fields)
    return _json(record["metrics"])


def _bounded_json(value: object) -> str | None:
    if value is None:
        return None
    encoded = _json(value)
    return encoded if len(encoded.encode()) <= _GRADE_JSON_LIMIT else '{"truncated":true}'


def _grader_stream(value: object, truncated: object) -> tuple[str | None, bool | None]:
    if not isinstance(value, str):
        return None, None
    data = redact_string(value).encode("utf-8", errors="replace")
    return (
        data[:DIAGNOSTIC_OUTPUT_BYTES].decode("utf-8", errors="ignore"),
        bool(truncated) or len(data) > DIAGNOSTIC_OUTPUT_BYTES,
    )


def _grade(stage: str, grade: GradeResult, *, hide_content: bool, redact_metrics: bool) -> RolloutGrade:
    diagnostics = grade.diagnostics
    stdout, stdout_truncated = (
        (None, None) if hide_content else _grader_stream(diagnostics.get("stdout"), diagnostics.get("stdout_truncated"))
    )
    stderr, stderr_truncated = (
        (None, None) if hide_content else _grader_stream(diagnostics.get("stderr"), diagnostics.get("stderr_truncated"))
    )
    detail_reason = (grade.detail or {}).get("reason")
    reason_code = detail_reason if isinstance(detail_reason, str) else None
    reason = grade.error or reason_code
    failure = grade.failure
    reported_failure = diagnostics.get(GRADING_FAILURE)
    if failure is None and isinstance(reported_failure, str) and reported_failure in GradingFailure:
        failure = GradingFailure(reported_failure)
    projected = {key: val for key, val in diagnostics.items() if key not in _GRADE_PROCESS_FIELDS}
    if redact_metrics:
        projected.pop("genrm_metrics", None)
    return RolloutGrade(
        stage=stage,
        outcome=grade.status.value,
        score=grade.reward,
        score_min=grade.score_min,
        score_max=grade.score_max,
        passed=grade.passed,
        failure=failure,
        reason_code=None if hide_content or reason_code is None else redact_string(reason_code)[:_GRADE_REASON_LIMIT],
        reason=None if hide_content or reason is None else redact_string(reason)[:_GRADE_REASON_LIMIT],
        detail_json=None if hide_content else _bounded_json(grade.detail),
        diagnostics_json=None if hide_content else _bounded_json(projected),
        duration=diagnostics.get(GRADING_DURATION_SECONDS),
        exit_reason=diagnostics.get("exit_reason"),
        exit_code=diagnostics.get("exit_code"),
        stdout=stdout,
        stderr=stderr,
        stdout_truncated=stdout_truncated,
        stderr_truncated=stderr_truncated,
    )


def _failure(failure: ErrorIdentity | None) -> RolloutFailure | None:
    if failure is None:
        return None
    return RolloutFailure(
        exception_type=failure.exception_type,
        category=failure.category,
        cause_type=failure.cause_type,
        operation=failure.operation,
        provider_status_code=failure.provider_status_code,
        retry_disposition=failure.retry_disposition,
        diagnostics_json=_bounded_json(failure.diagnostics),
    )


def _columns(values: Mapping[str, Any]) -> tuple[str, list[RolloutArray]]:
    scalars, arrays = {}, []
    for name, value in values.items():
        if isinstance(value, np.ndarray):
            if value.dtype.hasobject:
                raise TypeError(f"Rollout column {name} contains object values")
            arrays.append(RolloutArray(name=name, dtype=value.dtype.str, shape=list(value.shape), data=value.tobytes()))
        else:
            scalars[name] = value
    return _json(scalars), arrays


def _turn(step: RolloutStep, *, hide_content: bool, hide_grades: bool, redact_metrics: bool) -> RolloutTurn:
    transition, data = step.transition, step.transition.data
    if redact_metrics:
        transition = replace(transition, metrics={})
    grades = []
    if isinstance(data, StepReward):
        if not hide_grades:
            grades = [
                _grade(stage, grade, hide_content=hide_content, redact_metrics=redact_metrics)
                for stage, grade in (("turn", data.grade), ("task", data.task_grade))
                if grade is not None
            ]
        transition = replace(transition, data=replace(data, grade=None, task_grade=None))
    metadata, arrays = _columns(step.turn.metadata) if not hide_content else (None, [])
    return RolloutTurn(
        response_end=step.response_end,
        stop_reason=step.turn.stop_reason,
        prompt_token_ids=None if hide_content else list(step.turn.prompt_token_ids),
        response_token_ids=None if hide_content else list(step.turn.response_token_ids),
        logprobs=None if hide_content or step.turn.logprobs is None else list(step.turn.logprobs),
        request_options_json=None if hide_content else _json(step.request_options),
        message_json=None if hide_content else _json(step.turn.message),
        text=None if hide_content else redact_string(step.turn.text),
        transition_json=None if hide_content else _json(transition),
        metadata_json=metadata,
        arrays=arrays,
        grades=grades,
    )


def _conversation(
    item: ConversationRecord, *, hide_content: bool, hide_grades: bool, redact_metrics: bool
) -> RolloutConversation:
    return RolloutConversation(
        messages_json=None if hide_content else _json(item.messages),
        initial_options_json=None if hide_content else _json(item.initial_options),
        prompt_token_ids=None if hide_content else list(item.prompt_token_ids),
        response_token_ids=None if hide_content else list(item.response_token_ids),
        loss_mask=None if hide_content else list(item.loss_mask),
        logprobs=None if hide_content or item.logprobs is None else list(item.logprobs),
        turns=[
            _turn(step, hide_content=hide_content, hide_grades=hide_grades, redact_metrics=redact_metrics)
            for step in item.steps
        ],
    )


def _training_rows(
    batch: TrajectoryBatch | None,
    completed: tuple[CompletedRollout, ...],
    *,
    excluded: frozenset[str],
    hide_content: bool,
) -> dict[str, list[RolloutTrainingRow]]:
    result: dict[str, list[RolloutTrainingRow]] = defaultdict(list)
    if batch is None:
        return result
    projected = rollouts_for_rows(batch, completed)
    for index, (finished, reward) in enumerate(zip(projected, batch["rewards"], strict=True)):
        values = {}
        for key, column in batch.items():
            if key in excluded or column is None:
                continue
            value = column[index] if isinstance(column, list) else column
            if value is not None and key == "verification_results":
                value = replace(
                    value,
                    diagnostics={
                        name: item for name, item in value.diagnostics.items() if name not in _GRADE_PROCESS_FIELDS
                    },
                )
            if isinstance(value, ErrorIdentity):
                value = value.model_dump(mode="json")
            if not hide_content or not isinstance(value, np.ndarray):
                values[key] = value
        fields_json, arrays = _columns(values)
        result[finished.trajectory_id.to_string()].append(
            RolloutTrainingRow(
                group_row=index,
                prompt_token_ids=None if hide_content else batch["prompt_token_ids"][index],
                response_token_ids=None if hide_content else batch["response_ids"][index],
                loss_mask=None if hide_content else batch["loss_masks"][index],
                reward=None if isinstance(reward, list) else reward,
                token_rewards=reward if isinstance(reward, list) else None,
                fields_json=fields_json,
                arrays=arrays,
            )
        )
    return result
