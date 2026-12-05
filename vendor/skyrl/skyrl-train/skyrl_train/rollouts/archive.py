"""Project native rollout evidence into the FineStore exchange format."""

from collections.abc import Mapping
from dataclasses import dataclass

from pydantic import ValidationError

from finestore.layout import BlobTables, build_uri
from finestore.rl.rollouts import (
    RolloutArtifact,
    RolloutAttempt,
    RolloutConversation,
    RolloutFailure,
    RolloutGrade,
    RolloutLog,
    RolloutMetric,
    RolloutOutcome,
    RolloutRecord,
    RolloutTokenUsage,
    rollout_conversation,
    rollout_json,
    rollout_message,
    unanswered_request_record,
)
from finestore.rl.run_records import EVAL_ONLY_STEP, run_records_root
from rltypes.grading import GraderSource, GradeResult, GradeVerdict
from rltypes.rollouts import ConversationRecord, RolloutStep
from rltypes.task_errors import ErrorIdentity

from skyrl_train.inference_engines.base import UNSTAMPED_POLICY_STEP
from skyrl_train.json_serialization import to_jsonable
from skyrl_train.rollouts.training_record import TrainingRollout
from skyrl_train.task_inputs import TaskInput
from skyrl_train.trajectory_runners.types import BatchMetadata, TrajectoryID


@dataclass(frozen=True)
class CompletedRollout:
    rollout: TrainingRollout
    task: TaskInput
    trajectory_id: TrajectoryID
    group_id: str
    retry_index: int
    finished_at_ms: int
    error_treatment: str | None = None


class RolloutArchive:
    def __init__(self, export_path: str, attempt_id: str, run_id: str | None):
        self.attempt_id = attempt_id
        self.run_id = run_id
        self._log = RolloutLog(run_records_root(export_path))

    def close(self) -> None:
        self._log.close()

    def write_group(
        self,
        completed: tuple[CompletedRollout, ...],
        metadata: BatchMetadata,
        sampling: Mapping[str, object],
    ) -> None:
        sampling_json = _json(sampling)
        records = []
        blobs = {}
        for finished in completed:
            rollout = finished.rollout.rollout
            artifacts = []
            for index, (path, content) in enumerate(sorted(rollout.outputs.items())):
                name = f"rollout-artifacts/{self.attempt_id}/{rollout.rollout_id}/{index}"
                blobs[name] = content
                artifacts.append(
                    RolloutArtifact(path=path, uri=build_uri(BlobTables.DESCRIPTORS, name), size_bytes=len(content))
                )
            records.append(self._record(finished, metadata, sampling_json, artifacts))
        self._log.write(records, blobs)

    def _record(
        self,
        finished: CompletedRollout,
        metadata: BatchMetadata,
        sampling_json: str,
        artifacts: list[RolloutArtifact],
    ) -> RolloutRecord:
        training = finished.rollout
        graded = training.graded
        rollout = graded.rollout
        task = finished.task
        group_grader = task.group_grader
        evaluation_step = None
        if metadata.training_phase == "eval":
            evaluation_step = EVAL_ONLY_STEP if metadata.global_step is None else metadata.global_step
        grades = []
        if graded.grade_source is not None:
            grades.append(_grade(graded.grade, graded.grade_source))
        if training.grade_from_group:
            grades.append(_grade(training.grade, GraderSource.GROUP_GRADER))
        conversations = [
            _conversation(item, self.attempt_id, rollout.rollout_id, index)
            for index, item in enumerate(rollout.conversations)
        ]
        if (request := rollout.rejected_request) is not None:
            conversations.append(
                RolloutConversation(
                    attempt_id=self.attempt_id,
                    rollout_id=rollout.rollout_id,
                    conversation_index=len(conversations),
                    messages=[rollout_message(message) for message in request.messages],
                    unanswered_request=unanswered_request_record(request, context_rejected=True, encode_options=_json),
                )
            )
        attempt = RolloutAttempt(
            attempt_id=self.attempt_id,
            rollout_id=rollout.rollout_id,
            run_id=self.run_id,
            phase=metadata.training_phase,
            evaluation=metadata.evaluation,
            evaluation_step=evaluation_step,
            policy_step=metadata.global_step if metadata.training_phase == "train" else None,
            group_id=finished.group_id,
            repetition_index=finished.trajectory_id.repetition_id,
            retry_index=finished.retry_index,
            finished_at_ms=finished.finished_at_ms,
            task_id=training.task_id,
            native_uid=task.metadata.uid,
            data_source=task.metadata.data_source,
            task_identity=task.metadata.evaluation_identity,
            harness=task.spec.harness,
            input_row=task.input_row,
            sampling_json=sampling_json,
            stop_reason=rollout.stop_reason,
            usage=RolloutTokenUsage(
                prompt_tokens=len(training.conversation.prompt_token_ids),
                completion_tokens=len(training.conversation.response_token_ids),
            ),
            grades=grades,
            group_grader=None if group_grader is None else group_grader.name,
            outcome=RolloutOutcome(
                status=training.grade.status,
                reward=training.grade.reward,
                reason=training.grade.error,
            ),
            passed=training.grade.passed,
            failure=_failure(rollout.failure),
            error_treatment=finished.error_treatment,
            artifacts=artifacts,
            metrics=_metrics(rollout.metrics),
        )
        return RolloutRecord(attempt, tuple(conversations))


def _json(value: object) -> str:
    return rollout_json(to_jsonable(value))


def _metrics(values: Mapping[str, object]) -> list[RolloutMetric]:
    metrics = []
    for name, value in values.items():
        try:
            metrics.append(RolloutMetric.model_validate({"name": name, "value": value}))
        except ValidationError:
            # Harness metrics can include diagnostic values.
            continue
    return metrics


def _verdict(grade: GradeResult) -> GradeVerdict:
    if grade.passed is None:
        return GradeVerdict.NOT_REPORTED
    return GradeVerdict.PASS if grade.passed else GradeVerdict.FAIL


def _grade(grade: GradeResult, source: GraderSource) -> RolloutGrade:
    return RolloutGrade(
        source=source,
        status=grade.status,
        score=grade.reward,
        verdict=_verdict(grade),
        score_min=None if grade.reward is None else grade.score_min,
        score_max=None if grade.reward is None else grade.score_max,
        failure=grade.failure,
        reason=grade.error,
        detail_json=None if grade.detail is None else _json(grade.detail),
        diagnostics_json=_json(grade.diagnostics) if grade.diagnostics else None,
        duration_seconds=grade.duration_seconds,
        process=grade.process,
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
        diagnostics_json=_json(failure.diagnostics) if failure.diagnostics else None,
    )


def _turn_grades(step: RolloutStep) -> list[RolloutGrade]:
    transition = step.transition
    return [
        _grade(grade, source)
        for source, grade in (
            (GraderSource.HARNESS, transition.grade if transition.grade is not transition.task_grade else None),
            (GraderSource.EPISODE, transition.task_grade),
        )
        if grade is not None
    ]


def _turn_policy_steps(step: RolloutStep) -> list[int | None] | None:
    policy_steps = step.turn.policy_steps
    if policy_steps is None:
        return None
    return [None if policy_step == UNSTAMPED_POLICY_STEP else policy_step for policy_step in policy_steps]


def _conversation(item: ConversationRecord, attempt_id: str, rollout_id: str, index: int) -> RolloutConversation:
    return rollout_conversation(
        item,
        attempt_id=attempt_id,
        rollout_id=rollout_id,
        conversation_index=index,
        step_grades=_turn_grades,
        step_policy_steps=_turn_policy_steps,
        encode_options=_json,
    )
