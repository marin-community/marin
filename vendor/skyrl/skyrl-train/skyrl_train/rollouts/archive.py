"""Project native rollout evidence into the FineStore exchange format."""

from collections.abc import Mapping
from dataclasses import dataclass

from pydantic import TypeAdapter, ValidationError
from pydantic_core import to_json

from finestore.layout import BlobTables, build_uri
from finestore.rl.rollouts import (
    CapturedStream,
    ChatMessage,
    GradeFailure,
    GradeStatus,
    GraderSource,
    GradeVerdict,
    GraderProcess,
    ModelGeneration,
    RolloutArtifact,
    RolloutAttempt,
    RolloutConversation,
    RolloutFailure,
    RolloutGrade,
    RolloutLog,
    RolloutMessage,
    RolloutMetric,
    RolloutOutcome,
    RolloutRecord,
    RolloutToolCall,
    TokenSpan,
    UnansweredRequest,
)
from finestore.rl.run_records import EVAL_ONLY_STEP, run_records_root
from rigging.task_errors import ErrorIdentity
from rolloutengine.models import ConversationRecord
from skyrl_gym.task_records import StepReward, step_reward
from taskcompendium.grading_result import GRADING_DURATION_SECONDS, GRADING_FAILURE, GradeResult
from taskcompendium.runtime.grading import DIAGNOSTIC_OUTPUT_BYTES, ProcessDiagnostics

from skyrl_train.json_serialization import to_jsonable
from skyrl_train.rollouts.training_record import TrainingRollout
from skyrl_train.task_inputs import TaskInput
from skyrl_train.trajectory_runners.types import BatchMetadata, TrajectoryID

_PROCESS_FIELDS = frozenset(ProcessDiagnostics.model_fields)
_GRADE_FIELDS = _PROCESS_FIELDS | {GRADING_DURATION_SECONDS, GRADING_FAILURE}
_OBJECT = TypeAdapter(dict[str, object])
_TOOL_CALLS = TypeAdapter(list[dict[str, object]])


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
        step = metadata.global_step
        if step is None and metadata.training_phase == "eval":
            step = EVAL_ONLY_STEP
        grades = []
        if rollout.task_grade is not None:
            grade_source, result = rollout.task_grade
            grades.append(_grade(result, GraderSource(grade_source.value)))
        if rollout.group_grade is not None:
            grades.append(_grade(rollout.group_grade, GraderSource.GROUP_GRADER))
        conversations = [
            _conversation(item, self.attempt_id, rollout.rollout_id, index)
            for index, item in enumerate(rollout.conversations)
        ]
        if (request := rollout.rejected_request) is not None:
            tokens = request.prompt_token_ids
            options = _json(request.options)
            conversations.append(
                RolloutConversation(
                    attempt_id=self.attempt_id,
                    rollout_id=rollout.rollout_id,
                    conversation_index=len(conversations),
                    messages=[_message(message) for message in request.messages],
                    default_request_options_json=options,
                    token_ids=list(tokens or ()),
                    unanswered_request=UnansweredRequest(
                        message_count=len(request.messages),
                        prompt_token_span=None if tokens is None else TokenSpan(start=0, end=len(tokens)),
                        context_rejected=True,
                    ),
                )
            )
        attempt = RolloutAttempt(
            attempt_id=self.attempt_id,
            rollout_id=rollout.rollout_id,
            run_id=self.run_id,
            phase=metadata.training_phase,
            evaluation=metadata.evaluation,
            step=step,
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
    return to_json(to_jsonable(value), inf_nan_mode="null").decode()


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
    if value is None:
        return None
    data = value.encode("utf-8", errors="replace")
    return CapturedStream(
        text=data[:DIAGNOSTIC_OUTPUT_BYTES].decode("utf-8", errors="ignore"),
        truncated=truncated or len(data) > DIAGNOSTIC_OUTPUT_BYTES,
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
        scores=[] if grade.reward is None else [grade.reward],
        verdict=_verdict(grade),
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


def _tool_call(fields: dict[str, object]) -> RolloutToolCall:
    fields = dict(fields)
    call_id = fields.pop("id")
    function = dict(_OBJECT.validate_python(fields.pop("function"), strict=True))
    name = function.pop("name")
    arguments = function.pop("arguments")
    return RolloutToolCall.model_validate(
        {
            "id": call_id,
            "name": name,
            "arguments_json": _json(arguments),
            "attributes_json": _json(fields) if fields else None,
            "function_attributes_json": _json(function) if function else None,
        },
        strict=True,
    )


def _chat_message(message: Mapping[str, object]) -> ChatMessage:
    attributes = dict(message)
    role = attributes.pop("role")
    content_json = _json(attributes.pop("content")) if "content" in attributes else None
    tool_call_id = attributes.get("tool_call_id")
    if tool_call_id is not None:
        del attributes["tool_call_id"]
    calls = attributes.get("tool_calls")
    tool_calls = None
    if calls is not None:
        del attributes["tool_calls"]
        tool_calls = [_tool_call(call) for call in _TOOL_CALLS.validate_python(calls, strict=True)]
    return ChatMessage.model_validate(
        {
            "role": role,
            "content_json": content_json,
            "tool_calls": tool_calls,
            "tool_call_id": tool_call_id,
            "attributes_json": _json(attributes) if attributes else None,
        },
        strict=True,
    )


def _message(message: Mapping[str, object], generation: ModelGeneration | None = None) -> RolloutMessage:
    try:
        chat = _chat_message(message)
    except (KeyError, ValidationError):
        return RolloutMessage(invalid_message_json=_json(message), generation=generation)
    return RolloutMessage(message=chat, generation=generation)


def _append_prompt(tokens: list[int], prompt: tuple[int, ...], start: int) -> TokenSpan:
    previous = tokens[start:]
    if list(prompt[: len(previous)]) != previous:
        start = len(tokens)
        previous = []
    tokens.extend(prompt[len(previous) :])
    return TokenSpan(start=start, end=len(tokens))


def _turn_grades(reward: StepReward) -> list[RolloutGrade]:
    return [
        _grade(grade, source)
        for source, grade in (
            (GraderSource.HARNESS, reward.grade if reward.grade is not reward.task_grade else None),
            (GraderSource.EPISODE, reward.task_grade),
        )
        if grade is not None
    ]


def _conversation(item: ConversationRecord, attempt_id: str, rollout_id: str, index: int) -> RolloutConversation:
    initial_messages = item.steps[0].messages[:-1] if item.steps else item.messages
    messages = [_message(message) for message in initial_messages]
    tokens: list[int] = []
    prompt_start = 0
    for step in item.steps:
        turn = step.turn
        prompt = _append_prompt(tokens, turn.prompt_token_ids, prompt_start)
        prompt_start = prompt.start
        tokens.extend(turn.response_token_ids)
        generation = ModelGeneration(
            prompt_token_span=prompt,
            response_token_span=TokenSpan(start=prompt.end, end=len(tokens)),
            request_options_json=None
            if step.request_options == item.initial_options
            else _json(step.request_options),
            logprobs=None if turn.logprobs is None else list(turn.logprobs),
            stop_reason=turn.stop_reason,
            response_text=None if turn.text == turn.message.get("content") else turn.text,
            grades=_turn_grades(step_reward(step.transition)),
        )
        messages.append(_message(turn.message, generation))
        messages.extend(_message(message) for message in step.transition.observations)
    unanswered = None
    if request := item.unanswered_request:
        unanswered = UnansweredRequest(
            message_count=len(request.messages),
            prompt_token_span=None
            if request.prompt_token_ids is None
            else _append_prompt(tokens, request.prompt_token_ids, prompt_start),
            request_options_json=None if request.options == item.initial_options else _json(request.options),
        )
    return RolloutConversation(
        attempt_id=attempt_id,
        rollout_id=rollout_id,
        conversation_index=index,
        messages=messages,
        default_request_options_json=_json(item.initial_options),
        token_ids=tokens,
        unanswered_request=unanswered,
    )
