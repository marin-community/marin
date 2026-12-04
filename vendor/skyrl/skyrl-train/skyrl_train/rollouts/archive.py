"""Project native rollout evidence into the FineStore exchange format."""

from collections.abc import Mapping
from dataclasses import dataclass

from pydantic import ValidationError

from finestore.layout import BlobTables, build_uri
from finestore.rl.rollouts import (
    RolloutArtifact,
    RolloutAttempt,
    RolloutFailure,
    RolloutLog,
    RolloutMetric,
    RolloutOutcome,
    RolloutRecord,
)
from finestore.rl.run_records import EVAL_ONLY_STEP, run_records_root
from rltypes.task_errors import ErrorIdentity
from rltypes.conversations import (
    CapturedStream,
    GradeFailure,
    GraderProcess,
    GraderSource,
    GradeStatus,
    GradeVerdict,
    RolloutConversation,
    RolloutGrade,
)
from rltypes.wire import rollout_json, rollout_message_from_dict
from rolloutengine.models import ConversationRecord, RolloutStep
from rolloutengine.records import (
    rollout_conversation,
    unanswered_request_record,
)
from skyrl_gym.task_records import StepReward, step_reward
from taskcompendium.grading_result import GRADING_DURATION_SECONDS, GRADING_FAILURE, GradeResult
from taskcompendium.runtime.grading import ProcessDiagnostics

from skyrl_train.inference_engines.base import UNSTAMPED_POLICY_STEP
from skyrl_train.json_serialization import to_jsonable
from skyrl_train.rollouts.training_record import TrainingRollout
from skyrl_train.task_inputs import TaskInput
from skyrl_train.trajectory_runners.types import BatchMetadata, RESPONSE_POLICY_STEPS_KEY, TrajectoryID

_PROCESS_FIELDS = frozenset(ProcessDiagnostics.model_fields)
_GRADE_FIELDS = _PROCESS_FIELDS | {GRADING_DURATION_SECONDS, GRADING_FAILURE}


@dataclass(frozen=True)
class CompletedRollout:
    rollout: TrainingRollout
    task: TaskInput
    trajectory_id: TrajectoryID
    group_id: str
    retry_index: int
    finished_at_ms: int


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
            rollout = finished.rollout
            assert rollout.rollout_id is not None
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
        rollout = finished.rollout
        assert rollout.rollout_id is not None
        task = finished.task
        group_grader = task.group_grader
        evaluation_step = None
        if metadata.training_phase == "eval":
            evaluation_step = EVAL_ONLY_STEP if metadata.global_step is None else metadata.global_step
        grades = []
        if rollout.task_grade is not None:
            grade_source, result = rollout.task_grade
            grades.append(_grade(result, GraderSource(grade_source.value)))
        if rollout.grade_from_group:
            grades.append(_grade(rollout.grade, GraderSource.GROUP_GRADER))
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
                    messages=[rollout_message_from_dict(message) for message in request.messages],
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
            task_id=rollout.task_id,
            native_uid=task.metadata.uid,
            harness=task.spec.harness,
            input_row=task.input_row,
            sampling_json=sampling_json,
            stop_reason=rollout.stop_reason,
            grades=grades,
            group_grader=None if group_grader is None else group_grader.name,
            outcome=RolloutOutcome(
                status=GradeStatus(rollout.grade.status.value),
                reward=rollout.grade.reward,
                reason=rollout.grade.error,
            ),
            failure=_failure(rollout.failure),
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


def _stream(value: str | None, truncated: bool) -> CapturedStream | None:
    return None if value is None else CapturedStream(text=value, truncated=truncated)


def _process(diagnostics: Mapping[str, object]) -> GraderProcess | None:
    if not _PROCESS_FIELDS.intersection(diagnostics):
        return None
    process = ProcessDiagnostics.model_validate(diagnostics)
    return GraderProcess(
        exit_reason=None if process.exit_reason is None else process.exit_reason.value,
        exit_code=process.exit_code,
        stdout=_stream(process.stdout, process.stdout_truncated),
        stderr=_stream(process.stderr, process.stderr_truncated),
    )


def _verdict(grade: GradeResult) -> GradeVerdict:
    if grade.passed is None:
        return GradeVerdict.NOT_REPORTED
    return GradeVerdict.PASS if grade.passed else GradeVerdict.FAIL


def _grade(grade: GradeResult, source: GraderSource) -> RolloutGrade:
    diagnostics = grade.diagnostics
    failure = None if grade.failure is None else GradeFailure(grade.failure.value)
    if failure is None:
        code = diagnostics.get(GRADING_FAILURE)
        if code in GradeFailure:
            failure = GradeFailure(code)
    extra = {key: value for key, value in diagnostics.items() if key not in _GRADE_FIELDS}
    return RolloutGrade(
        source=source,
        status=GradeStatus(grade.status.value),
        score=grade.reward,
        verdict=_verdict(grade),
        score_min=None if grade.reward is None else grade.score_min,
        score_max=None if grade.reward is None else grade.score_max,
        failure=failure,
        reason=grade.error,
        detail_json=None if grade.detail is None else _json(grade.detail),
        diagnostics_json=_json(extra) if extra else None,
        duration_seconds=diagnostics.get(GRADING_DURATION_SECONDS),
        process=_process(diagnostics),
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
    reward = step_reward(step.transition)
    return [
        _grade(grade, source)
        for source, grade in (
            (GraderSource.HARNESS, reward.grade if reward.grade is not reward.task_grade else None),
            (GraderSource.EPISODE, reward.task_grade),
        )
        if grade is not None
    ]


def _turn_policy_steps(step: RolloutStep) -> list[int | None] | None:
    policy_steps = step.turn.metadata.get(RESPONSE_POLICY_STEPS_KEY)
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
