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
    RolloutArrayRef,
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
_OPTIMIZER_COLUMNS = frozenset(("prompt_token_ids", "response_ids", "loss_masks", "rewards", "rollout_metrics"))


@dataclass
class _ArchiveArrays:
    """Reuse identical buffers shared by model evidence and optimizer rows."""

    buffers: list[RolloutArray] = field(default_factory=list)
    indexes: dict[tuple[str, tuple[int, ...], bytes], int] = field(default_factory=dict)

    def add(self, name: str, value: np.ndarray) -> RolloutArrayRef:
        if value.dtype.hasobject:
            raise TypeError(f"Rollout column {name} contains object values")
        buffer = (value.dtype.str, value.shape, value.tobytes())
        index = self.indexes.get(buffer)
        if index is None:
            dtype, shape, data = buffer
            index = self.indexes[buffer] = len(self.buffers)
            self.buffers.append(RolloutArray(dtype=dtype, shape=list(shape), data=data))
        return RolloutArrayRef(name=name, index=index)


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
        arrays = defaultdict(_ArchiveArrays)
        training_rows = _training_rows(batch, completed, arrays)
        group_metrics = None if batch is None else _json(batch.get("rollout_metrics") or {})
        records = []
        for finished in completed:
            task = finished.task
            source = task.spec.task.source
            rollout = finished.rollout
            trajectory = finished.trajectory_id
            assert rollout.rollout_id is not None
            buffers = arrays[rollout.rollout_id]
            identity = task.metadata.evaluation_identity
            task_metadata = asdict(task.metadata)
            task_metadata["evaluation_identity"] = None if identity is None else identity.model_dump(mode="json")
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
                    task_config_json=_json(task.spec.model_dump(mode="json")),
                    sampling_json=_json(sampling),
                    group_grader_json=None
                    if task.group_grader is None
                    else _json(
                        {"name": task.group_grader.name, "parameters": json.loads(task.group_grader.parameters_json)}
                    ),
                    stop_reason=rollout.stop_reason,
                    conversations=[_conversation(item, buffers) for item in rollout.conversations],
                    grades=_rollout_grades(finished),
                    failure=_failure(rollout.failure),
                    outputs=[RolloutOutput(path=path, data=data) for path, data in rollout.outputs.items()],
                    metrics_json=_json(rollout.metrics),
                    training_rows=training_rows.get(rollout.rollout_id, []),
                    group_metrics_json=group_metrics,
                    arrays=buffers.buffers,
                )
            )
        self.log.write(records)


def _rollout_grades(finished: CompletedRollout) -> list[RolloutGrade]:
    rollout = finished.rollout
    if rollout.task_grade is None or rollout.task_grade is rollout.grade:
        return [_grade("task", rollout.grade)]
    return [
        _grade("task", rollout.task_grade),
        _grade(
            "group" if finished.group_graded else "rollout",
            rollout.grade,
        ),
    ]


def _json(value: object) -> str:
    return to_json(redact_value(to_jsonable(value)), inf_nan_mode="null").decode()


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


def _grade(stage: str, grade: GradeResult) -> RolloutGrade:
    diagnostics = grade.diagnostics
    stdout, stdout_truncated = _grader_stream(diagnostics.get("stdout"), diagnostics.get("stdout_truncated"))
    stderr, stderr_truncated = _grader_stream(diagnostics.get("stderr"), diagnostics.get("stderr_truncated"))
    detail_reason = (grade.detail or {}).get("reason")
    reason_code = detail_reason if isinstance(detail_reason, str) else None
    reason = grade.error or reason_code
    failure = grade.failure
    reported_failure = diagnostics.get(GRADING_FAILURE)
    if failure is None and isinstance(reported_failure, str) and reported_failure in GradingFailure:
        failure = GradingFailure(reported_failure)
    projected = {key: val for key, val in diagnostics.items() if key not in _GRADE_PROCESS_FIELDS}
    return RolloutGrade(
        stage=stage,
        outcome=grade.status.value,
        score=grade.reward,
        score_min=grade.score_min,
        score_max=grade.score_max,
        passed=grade.passed,
        failure=failure,
        reason_code=None if reason_code is None else redact_string(reason_code)[:_GRADE_REASON_LIMIT],
        reason=None if reason is None else redact_string(reason)[:_GRADE_REASON_LIMIT],
        detail_json=_bounded_json(grade.detail),
        diagnostics_json=_bounded_json(projected),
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


def _columns(values: Mapping[str, Any], buffers: _ArchiveArrays) -> tuple[str, list[RolloutArrayRef]]:
    scalars, arrays = {}, []
    for name, value in values.items():
        if isinstance(value, np.ndarray):
            arrays.append(buffers.add(name, value))
        else:
            scalars[name] = value
    return _json(scalars), arrays


def _turn(step: RolloutStep, tokens: tuple[int, ...], buffers: _ArchiveArrays) -> RolloutTurn:
    transition, data = step.transition, step.transition.data
    grades = []
    if isinstance(data, StepReward):
        grades = [
            _grade(stage, grade)
            for stage, grade in (("turn", data.grade), ("task", data.task_grade))
            if grade is not None
        ]
        transition = replace(transition, data=replace(data, grade=None, task_grade=None))
    metadata, arrays = _columns(step.turn.metadata, buffers)
    prompt = step.turn.prompt_token_ids
    prefix_length = len(prompt) if prompt == tokens[: len(prompt)] else None
    return RolloutTurn(
        response_end=step.response_end,
        stop_reason=step.turn.stop_reason,
        prompt_prefix_length=prefix_length,
        prompt_token_ids=None if prefix_length is not None else list(prompt),
        response_token_ids=list(step.turn.response_token_ids),
        logprobs=None if step.turn.logprobs is None else list(step.turn.logprobs),
        request_options_json=_json(step.request_options),
        message_json=_json(step.turn.message),
        text=redact_string(step.turn.text),
        transition_json=_json(transition),
        metadata_json=metadata,
        arrays=arrays,
        grades=grades,
    )


def _conversation(item: ConversationRecord, buffers: _ArchiveArrays) -> RolloutConversation:
    tokens = item.prompt_token_ids + item.response_token_ids
    return RolloutConversation(
        messages_json=_json(item.messages),
        initial_options_json=_json(item.initial_options),
        prompt_token_ids=list(item.prompt_token_ids),
        response_token_ids=list(item.response_token_ids),
        loss_mask=list(item.loss_mask),
        logprobs=None if item.logprobs is None else list(item.logprobs),
        turns=[_turn(step, tokens, buffers) for step in item.steps],
    )


def _training_rows(
    batch: TrajectoryBatch | None,
    completed: tuple[CompletedRollout, ...],
    buffers: defaultdict[str, _ArchiveArrays],
) -> dict[str, list[RolloutTrainingRow]]:
    result: dict[str, list[RolloutTrainingRow]] = defaultdict(list)
    if batch is None:
        return result
    projected = rollouts_for_rows(batch, completed)
    for index, (finished, reward) in enumerate(zip(projected, batch["rewards"], strict=True)):
        rollout_id = finished.rollout.rollout_id
        assert rollout_id is not None
        values = {}
        for key, column in batch.items():
            if key in _OPTIMIZER_COLUMNS or column is None:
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
            values[key] = value
        fields_json, arrays = _columns(values, buffers[rollout_id])
        result[rollout_id].append(
            RolloutTrainingRow(
                group_row=index,
                prompt_token_ids=batch["prompt_token_ids"][index],
                response_token_ids=batch["response_ids"][index],
                loss_mask=batch["loss_masks"][index],
                reward=None if isinstance(reward, list) else reward,
                token_rewards=reward if isinstance(reward, list) else None,
                fields_json=fields_json,
                arrays=arrays,
            )
        )
    return result
