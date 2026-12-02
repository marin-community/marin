"""Project native rollout evidence into the FineStore exchange format."""

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from hashlib import sha256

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
    UnansweredRequest,
)
from rigging.grading import GradeFailure
from rigging.redaction import redact_string, redact_value
from rigging.task_errors import ErrorIdentity
from rolloutengine.models import ConversationRecord
from skyrl_gym.task_records import StepReward
from taskcompendium.grading_result import GRADING_DURATION_SECONDS, GRADING_FAILURE, GradeResult
from taskcompendium.runtime.environment import host_variables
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
    _published_tasks: set[str] = field(default_factory=set, init=False, repr=False)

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
        sampling_json = _redacted_json(sampling)
        records = []
        blobs = {}
        task_configs = {}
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
            task_config = _task_config(finished.task)
            task_name = f"rollout-tasks/{sha256(task_config).hexdigest()}"
            if task_name not in self._published_tasks:
                task_configs[task_name] = task_config
            task_config_uri = build_uri(BlobTables.DESCRIPTORS, task_name)
            records.append(self._record(finished, metadata, sampling_json, task_config_uri, artifacts))
        self.log.write(records, {**blobs, **task_configs})
        self._published_tasks.update(task_configs)

    def _record(
        self,
        finished: CompletedRollout,
        metadata: BatchMetadata,
        sampling_json: str,
        task_config_uri: str,
        artifacts: list[RolloutArtifact],
    ) -> RolloutRecord:
        rollout = finished.rollout
        assert rollout.rollout_id is not None
        task = finished.task
        source = task.spec.task.source
        evaluation = task.metadata.evaluation_identity
        group_grader = task.group_grader
        grades = []
        for source_type, result in (
            (GraderSource.TASK_VERIFIER, rollout.task_grade),
            (GraderSource.GROUP_GRADER, rollout.group_grade),
        ):
            if result is not None:
                grades.append(_grade(result, source_type))
        conversations = []
        for index, item in enumerate(rollout.conversations):
            conversation, message_grades = _conversation(item, index)
            conversations.append(conversation)
            grades.extend(message_grades)
        return RolloutRecord(
            attempt_id=self.attempt_id,
            rollout_id=rollout.rollout_id,
            run_id=self.run_id,
            phase=metadata.training_phase,
            evaluation=metadata.evaluation,
            step=metadata.global_step,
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
            task_config_uri=task_config_uri,
            sampling_json=sampling_json,
            stop_reason=rollout.stop_reason,
            conversations=conversations,
            grades=grades,
            group_grader=None
            if group_grader is None
            else RolloutGroupGrader(
                name=group_grader.name, parameters_json=_redacted_json(json.loads(group_grader.parameters_json))
            ),
            failure=_failure(rollout.failure),
            artifacts=artifacts,
            metrics={
                key: value
                for key, value in rollout.metrics.items()
                if isinstance(value, (float, int)) and math.isfinite(value)
            },
        )


def _redacted_json(value: object) -> str:
    return to_json(redact_value(to_jsonable(value)), inf_nan_mode="null").decode()


def _task_config(task: TaskInput) -> bytes:
    original = task.spec.model_dump(mode="json")
    published = redact_value(original)
    _restore_task_inputs(original, published)
    return to_json(published, inf_nan_mode="null")


def _restore_task_inputs(original: object, published: object) -> None:
    if isinstance(original, dict) and isinstance(published, dict):
        if original.get("kind") == "inline_file" and "content_base64" in original:
            # Resource and build-context file contents are byte encodings.
            published["content_base64"] = original["content_base64"]
        for key, value in original.items():
            redacted = published[key]
            if key in {"env", "environment_variables"} and isinstance(value, dict) and isinstance(redacted, dict):
                for name, expression in value.items():
                    if isinstance(expression, str) and any(
                        expression == f"${{{variable}}}" for variable in host_variables({name: expression})
                    ):
                        redacted[name] = expression
            else:
                _restore_task_inputs(value, redacted)
    elif isinstance(original, list) and isinstance(published, list):
        for value, redacted in zip(original, published, strict=True):
            _restore_task_inputs(value, redacted)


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
        detail_json=None if grade.detail is None else _redacted_json(grade.detail),
        diagnostics_json=_redacted_json(extra) if extra else None,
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
        diagnostics_json=_redacted_json(failure.diagnostics) if failure.diagnostics else None,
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
        payload_json=_redacted_json(payload) if payload else None,
    )


def _append_prompt(tokens: list[int], prompt: tuple[int, ...], start: int) -> TokenSpan:
    previous = tokens[start:]
    if list(prompt[: len(previous)]) != previous:
        start = len(tokens)
        previous = []
    tokens.extend(prompt[len(previous) :])
    return TokenSpan(start=start, end=len(tokens))


def _turn_grades(reward: object, ref: MessageRef) -> list[RolloutGrade]:
    if not isinstance(reward, StepReward):
        return []
    return [
        _grade(grade, source, ref)
        for source, grade in (
            (GraderSource.HARNESS, reward.grade if reward.grade is not reward.task_grade else None),
            (GraderSource.EPISODE, reward.task_grade),
        )
        if grade is not None
    ]


def _conversation(item: ConversationRecord, index: int) -> tuple[RolloutConversation, list[RolloutGrade]]:
    initial_messages = item.steps[0].messages[:-1] if item.steps else item.messages
    messages = [_message(message) for message in initial_messages]
    tokens: list[int] = []
    grades = []
    prompt_start = 0
    for step in item.steps:
        turn = step.turn
        prompt = _append_prompt(tokens, turn.prompt_token_ids, prompt_start)
        prompt_start = prompt.start
        tokens.extend(turn.response_token_ids)
        grades.extend(_turn_grades(step.transition.data, MessageRef(conversation_index=index, message_index=len(messages))))
        generation = ModelGeneration(
            prompt=prompt,
            response=TokenSpan(start=prompt.end, end=len(tokens)),
            request_options_json=None
            if step.request_options == item.initial_options
            else _redacted_json(step.request_options),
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
    unanswered = None
    if request := item.unanswered_request:
        unanswered = UnansweredRequest(
            message_count=len(request.messages),
            prompt=None
            if request.prompt_token_ids is None
            else _append_prompt(tokens, request.prompt_token_ids, prompt_start),
            request_options_json=_redacted_json(request.options),
        )
    conversation = RolloutConversation(
        messages=messages,
        default_request_options_json=_redacted_json(item.initial_options),
        token_ids=tokens,
        unanswered_request=unanswered,
    )
    return conversation, grades
