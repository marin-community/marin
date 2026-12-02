"""Project native rollout evidence into the FineStore exchange format."""

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, field

from pydantic_core import to_json

from finestore.layout import BlobTables, build_uri
from finestore.rl.rollouts import (
    CapturedStream,
    GraderSource,
    GradeVerdict,
    GraderProcess,
    MessageRef,
    ModelGeneration,
    RolloutArtifact,
    RolloutConversation,
    RolloutFailure,
    RolloutGrade,
    RolloutGroupGrader,
    RolloutLog,
    RolloutMessage,
    RolloutRecord,
    RolloutTaskSource,
    TokenSpan,
)
from rigging.grading import GradeFailure
from rigging.redaction import redact_string, redact_value
from rigging.task_errors import ErrorIdentity
from rolloutengine.models import ConversationRecord
from skyrl_gym.task_records import StepReward
from taskcompendium.grading_result import GRADING_DURATION_SECONDS, GRADING_FAILURE, GradeResult
from taskcompendium.models import NoGrader
from taskcompendium.runtime.grading import DIAGNOSTIC_OUTPUT_BYTES, ProcessDiagnostics

from skyrl_train.json_serialization import to_jsonable
from skyrl_train.rollouts.training_record import TrainingRollout
from skyrl_train.task_inputs import TaskInput
from skyrl_train.trajectory_runners.types import BatchMetadata, TrajectoryID

_PROCESS_FIELDS = frozenset(ProcessDiagnostics.model_fields)
_GRADE_FIELDS = _PROCESS_FIELDS | {GRADING_DURATION_SECONDS, GRADING_FAILURE}
_VERDICTS = {True: GradeVerdict.PASS, False: GradeVerdict.FAIL, None: GradeVerdict.NOT_REPORTED}


@dataclass(frozen=True)
class CompletedRollout:
    rollout: TrainingRollout
    task: TaskInput
    trajectory_id: TrajectoryID
    group_id: str
    retry_index: int
    finished_at_ms: int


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
        sampling: Mapping[str, object],
    ) -> None:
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
            task = finished.task
            source = task.spec.task.source
            evaluation = task.metadata.evaluation_identity
            group_grader = task.group_grader
            task_grade = rollout.task_grade
            harness_grade = rollout.grade if task_grade is not None and rollout.grade is not task_grade else None
            grades = []
            for source_type, result in (
                (GraderSource.TASK_VERIFIER, None if isinstance(task.spec.task.grader, NoGrader) else task_grade),
                (GraderSource.HARNESS, harness_grade),
                (GraderSource.GROUP_GRADER, rollout.group_grade),
            ):
                if result is not None:
                    grades.append(_grade(result, source_type))
            conversations = []
            for index, item in enumerate(rollout.conversations):
                conversation, message_grades = _conversation(item, index)
                conversations.append(conversation)
                grades.extend(message_grades)
            records.append(
                RolloutRecord(
                    attempt_id=self.attempt_id,
                    rollout_id=rollout.rollout_id,
                    run_id=self.run_id,
                    phase=metadata.training_phase,
                    evaluation=metadata.evaluation,
                    policy_step=metadata.global_step,
                    group_id=finished.group_id,
                    repetition_index=finished.trajectory_id.repetition_id,
                    retry_index=finished.retry_index,
                    finished_at_ms=finished.finished_at_ms,
                    task_id=rollout.task_id,
                    native_uid=task.metadata.uid,
                    harness=task.spec.harness,
                    data_source=task.metadata.data_source,
                    task_digest=None if evaluation is None else evaluation.task_digest,
                    task_source=RolloutTaskSource(
                        dataset=source.dataset,
                        revision=source.revision,
                        row=source.row,
                        importer_revision=source.importer_revision,
                    ),
                    task_config_json=_json(task.spec.model_dump(mode="json")),
                    sampling_json=_json(sampling),
                    stop_reason=rollout.stop_reason,
                    conversations=conversations,
                    grades=grades,
                    group_grader=None
                    if group_grader is None
                    else RolloutGroupGrader(
                        name=group_grader.name, parameters_json=_json(json.loads(group_grader.parameters_json))
                    ),
                    failure=_failure(rollout.failure),
                    artifacts=artifacts,
                    metrics={
                        key: value
                        for key, value in rollout.metrics.items()
                        if isinstance(value, (float, int)) and math.isfinite(value)
                    },
                )
            )
        self.log.write(records, blobs)


def _json(value: object) -> str:
    return to_json(redact_value(to_jsonable(value)), inf_nan_mode="null").decode()


def _stream(value: object, truncated: object) -> CapturedStream | None:
    if not isinstance(value, str):
        return None
    data = redact_string(value).encode("utf-8", errors="replace")
    return CapturedStream(
        text=data[:DIAGNOSTIC_OUTPUT_BYTES].decode("utf-8", errors="ignore"),
        truncated=bool(truncated) or len(data) > DIAGNOSTIC_OUTPUT_BYTES,
    )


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


def _grade(grade: GradeResult, source: GraderSource, message_ref: MessageRef | None = None) -> RolloutGrade:
    diagnostics = grade.diagnostics
    failure = grade.failure or diagnostics.get(GRADING_FAILURE)
    extra = {key: value for key, value in diagnostics.items() if key not in _GRADE_FIELDS}
    return RolloutGrade(
        source=source,
        message_ref=message_ref,
        status=grade.status,
        scores=[] if grade.reward is None else [grade.reward],
        verdict=_VERDICTS[grade.passed],
        failure=GradeFailure(failure) if isinstance(failure, str) and failure in GradeFailure else None,
        message=None if grade.error is None else redact_string(grade.error),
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


def _message(
    message: Mapping[str, object], *, generation: ModelGeneration | None = None, generated_text: str | None = None
) -> RolloutMessage:
    role = message["role"]
    assert isinstance(role, str)
    payload = {key: value for key, value in message.items() if key != "role"}
    content = payload.get("content")
    text = None
    if isinstance(content, str):
        text = redact_string(content)
        del payload["content"]
    return RolloutMessage(
        role=role,
        text=text,
        generated_text=generated_text,
        generation=generation,
        payload_json=_json(payload) if payload else None,
    )


def _conversation(item: ConversationRecord, index: int) -> tuple[RolloutConversation, list[RolloutGrade]]:
    initial_messages = item.steps[0].messages[:-1] if item.steps else item.messages
    messages = [_message(message) for message in initial_messages]
    tokens: list[int] = []
    grades = []
    prompt_start = 0
    for step in item.steps:
        turn = step.turn
        previous = tokens[prompt_start:]
        prompt = turn.prompt_token_ids
        if list(prompt[: len(previous)]) != previous:
            prompt_start = len(tokens)
            previous = []
        tokens.extend(prompt[len(previous) :])
        response_start = len(tokens)
        tokens.extend(turn.response_token_ids)
        reward = step.transition.data
        if isinstance(reward, StepReward):
            ref = MessageRef(conversation_index=index, message_index=len(messages))
            if reward.grade is not None:
                grades.append(_grade(reward.grade, GraderSource.HARNESS, ref))
            if reward.task_grade is not None:
                grades.append(_grade(reward.task_grade, GraderSource.TASK_VERIFIER, ref))
        generation = ModelGeneration(
            prompt=TokenSpan(start=prompt_start, end=response_start),
            response=TokenSpan(start=response_start, end=len(tokens)),
            request_options_json=None if step.request_options == item.initial_options else _json(step.request_options),
            logprobs=None if turn.logprobs is None else list(turn.logprobs),
            stop_reason=turn.stop_reason,
        )
        messages.append(
            _message(
                turn.message,
                generation=generation,
                generated_text=None if turn.text == turn.message.get("content") else redact_string(turn.text),
            )
        )
        messages.extend(_message(message) for message in step.transition.observations)
    conversation = RolloutConversation(
        messages=messages,
        default_request_options_json=_json(item.initial_options),
        token_ids=tokens,
        unanswered_prompt_token_ids=None
        if item.unanswered_prompt_token_ids is None
        else list(item.unanswered_prompt_token_ids),
    )
    return conversation, grades
