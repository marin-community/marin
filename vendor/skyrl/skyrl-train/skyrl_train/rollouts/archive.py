"""Project native rollout evidence into the FineStore exchange format."""

import asyncio
import json
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass

from pydantic import TypeAdapter, ValidationError
from pydantic_core import PydanticSerializationError, to_json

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
    UnansweredRequest,
)
from finestore.rl.run_records import EVAL_ONLY_STEP, run_records_root
from rigging.task_errors import ErrorIdentity
from rolloutengine.models import ConversationRecord, ModelRequest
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
_OBJECT = TypeAdapter(dict[str, object])
_TOOL_CALLS = TypeAdapter(list[dict[str, object]])
_ARCHIVE_BATCH_DELAY = 0.01
_MAX_GROUPS_PER_COMMIT = 16


@dataclass(frozen=True)
class CompletedRollout:
    rollout: TrainingRollout
    task: TaskInput
    trajectory_id: TrajectoryID
    group_id: str
    retry_index: int
    finished_at_ms: int


@dataclass(frozen=True)
class _PendingGroup:
    completed: tuple[CompletedRollout, ...]
    metadata: BatchMetadata
    sampling: Mapping[str, object]
    committed: asyncio.Future[None]


class RolloutArchive:
    def __init__(self, export_path: str, attempt_id: str, run_id: str | None):
        self.attempt_id = attempt_id
        self.run_id = run_id
        self._log = RolloutLog(run_records_root(export_path))
        self._pending: deque[_PendingGroup] = deque()
        self._flush_task: asyncio.Task[None] | None = None
        self._closing = False
        self._abandoned_write_error: Exception | None = None

    async def close(self) -> None:
        """Drain submitted groups and surface write errors that had no remaining waiter."""
        self._closing = True
        if self._flush_task is not None:
            await asyncio.shield(self._flush_task)
        await asyncio.to_thread(self._log.close)
        if self._abandoned_write_error is not None:
            raise self._abandoned_write_error

    async def write_group(
        self,
        completed: tuple[CompletedRollout, ...],
        metadata: BatchMetadata,
        sampling: Mapping[str, object],
    ) -> None:
        """Wait for the archive commit for a nonempty group."""
        if not completed:
            return
        if self._closing:
            raise RuntimeError("Rollout archive is closing")
        committed = asyncio.get_running_loop().create_future()
        self._pending.append(_PendingGroup(completed, metadata, sampling, committed))
        if self._flush_task is None:
            self._flush_task = asyncio.create_task(self._flush())
        await committed

    async def _flush(self) -> None:
        await asyncio.sleep(_ARCHIVE_BATCH_DELAY)
        while self._pending:
            groups = [self._pending.popleft() for _ in range(min(len(self._pending), _MAX_GROUPS_PER_COMMIT))]
            try:
                await asyncio.to_thread(self._write_groups, groups)
            except Exception as error:
                if all(group.committed.cancelled() for group in groups):
                    self._abandoned_write_error = error
                for group in groups:
                    if not group.committed.cancelled():
                        group.committed.set_exception(error)
            else:
                for group in groups:
                    if not group.committed.cancelled():
                        group.committed.set_result(None)
        self._flush_task = None

    def _write_groups(self, groups: list[_PendingGroup]) -> None:
        records = []
        blobs = {}
        for group in groups:
            sampling_json = _json(group.sampling)
            for finished in group.completed:
                rollout = finished.rollout
                assert rollout.rollout_id is not None
                artifacts = []
                for index, (path, content) in enumerate(sorted(rollout.outputs.items())):
                    name = f"rollout-artifacts/{self.attempt_id}/{rollout.rollout_id}/{index}"
                    blobs[name] = content
                    artifacts.append(
                        RolloutArtifact(path=path, uri=build_uri(BlobTables.DESCRIPTORS, name), size_bytes=len(content))
                    )
                records.append(self._record(finished, group.metadata, sampling_json, artifacts))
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
                    messages=[_message(message) for message in request.messages],
                    unanswered_request=_unanswered_request(request, context_rejected=True),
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
    payload = to_jsonable(value)
    try:
        return to_json(payload, inf_nan_mode="null").decode()
    except PydanticSerializationError:
        # Provider JSON can contain escaped lone surrogates, which have no UTF-8 encoding.
        return json.dumps(payload, ensure_ascii=True, allow_nan=False, separators=(",", ":"))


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
    content = content_json = None
    if "content" in attributes:
        match attributes.pop("content"):
            case str(value):
                # Arrow strings require UTF-8. Preserve malformed provider text in the raw message instead.
                value.encode("utf-8")
                content = value
            case value:
                content_json = _json(value)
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
            "content": content,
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
    except (KeyError, UnicodeEncodeError, ValidationError):
        return RolloutMessage(invalid_message_json=_json(message), generation=generation)
    return RolloutMessage(message=chat, generation=generation)


def _turn_grades(reward: StepReward) -> list[RolloutGrade]:
    return [
        _grade(grade, source)
        for source, grade in (
            (GraderSource.HARNESS, reward.grade if reward.grade is not reward.task_grade else None),
            (GraderSource.EPISODE, reward.task_grade),
        )
        if grade is not None
    ]


def _unanswered_request(request: ModelRequest, *, context_rejected: bool = False) -> UnansweredRequest:
    return UnansweredRequest(
        prompt_token_ids=None if request.prompt_token_ids is None else list(request.prompt_token_ids),
        request_options_json=_json(request.options),
        context_rejected=context_rejected,
    )


def _conversation(item: ConversationRecord, attempt_id: str, rollout_id: str, index: int) -> RolloutConversation:
    initial_messages = item.messages[: item.steps[0].message_index] if item.steps else item.messages
    messages = [_message(message) for message in initial_messages]
    for step in item.steps:
        turn = step.turn
        policy_steps = turn.metadata.get(RESPONSE_POLICY_STEPS_KEY)
        generation = ModelGeneration(
            prompt_token_ids=list(turn.prompt_token_ids),
            response_token_ids=list(turn.response_token_ids),
            request_options_json=_json(step.request_options),
            logprobs=None if turn.logprobs is None else list(turn.logprobs),
            response_policy_steps=(
                None
                if policy_steps is None
                else [None if step == UNSTAMPED_POLICY_STEP else step for step in policy_steps]
            ),
            stop_reason=turn.stop_reason,
            response_text=None if turn.text == turn.message.get("content") else turn.text,
            grades=_turn_grades(step_reward(step.transition)),
        )
        messages.append(_message(turn.message, generation))
        messages.extend(_message(message) for message in step.transition.observations)
    return RolloutConversation(
        attempt_id=attempt_id,
        rollout_id=rollout_id,
        conversation_index=index,
        messages=messages,
        unanswered_request=None if item.unanswered_request is None else _unanswered_request(item.unanswered_request),
    )
