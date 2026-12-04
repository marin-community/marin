# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""FineStore exchange format for native RL conversations and their attempts."""

import json
from collections.abc import Generator, Iterator, Mapping, Sequence
from contextlib import closing
from dataclasses import dataclass
from enum import StrEnum
from itertools import groupby
from operator import itemgetter
from typing import Literal

from pydantic import BaseModel, Field, FiniteFloat
from rigging.task_errors import ErrorCategory, RetryDisposition

from finestore.layout import OnConflict
from finestore.reader import ReadView
from finestore.schema import arrow_schema
from finestore.store import DataStore

ROLLOUT_ATTEMPTS_TABLE = "rollout_attempts"
ROLLOUT_CONVERSATIONS_TABLE = "rollout_conversations"
ROLLOUT_ATTEMPT_KEY = ("attempt_id", "rollout_id")
ROLLOUT_CONVERSATION_KEY = (*ROLLOUT_ATTEMPT_KEY, "conversation_index")
RolloutPhase = Literal["train", "eval"]


class GradeStatus(StrEnum):
    GRADED = "graded"
    SUBMISSION_FAILURE = "submission_failure"
    INVALID_TASK = "invalid_task"
    INFRA_ERROR = "infra_error"
    UNAVAILABLE = "unavailable"


class GradeFailure(StrEnum):
    TIMEOUT = "timeout"
    MISSING_REWARD = "missing_reward"
    EMPTY_REWARD = "empty_reward"
    INVALID_REWARD = "invalid_reward"
    EXECUTION = "execution"
    GRADER_EXIT = "grader_exit"
    GRADER_TIMEOUT = "grader_timeout"


class GradeVerdict(StrEnum):
    PASS = "pass"
    FAIL = "fail"
    NOT_REPORTED = "not_reported"


class CapturedStream(BaseModel):
    text: str
    truncated: bool


class GraderProcess(BaseModel):
    """The grader process outcome and the bounded evidence from each stream."""

    exit_reason: Literal["exited", "timed_out"] | None = None
    exit_code: int | None = None
    stdout: CapturedStream | None = None
    stderr: CapturedStream | None = None


class GraderSource(StrEnum):
    """The stage that produced a grading result or prevented grading."""

    OUTPUT_CAPTURE = "output_capture"
    SUBMISSION_VALIDATION = "submission_validation"
    TASK_GRADING = "task_grading"
    HARNESS = "harness"
    EPISODE = "episode"
    GROUP_GRADER = "group_grader"


class RolloutGrade(BaseModel):
    """One grader's outputs for a rollout or a specific model response."""

    source: GraderSource
    status: GradeStatus
    score: float | None
    verdict: GradeVerdict
    score_min: float | None = None
    score_max: float | None = None
    failure: GradeFailure | None = None
    reason: str | None = None
    detail_json: str | None = None
    diagnostics_json: str | None = None
    duration_seconds: float | None = None
    process: GraderProcess | None = None


class ModelGeneration(BaseModel):
    """Token and request evidence for a model response."""

    prompt_token_ids: list[int]
    response_token_ids: list[int]
    request_options_json: str
    logprobs: list[float] | None = None
    response_policy_steps: list[int | None] | None = None
    """Policy step for each response token when stamped by the engine."""
    stop_reason: str
    response_text: str | None = None
    """Transport text when it differs from the message's string content."""
    grades: list[RolloutGrade] = Field(default_factory=list)
    reward: float | None = None
    """The step reward the harness attached to this turn, when it supplies one."""
    reward_components_json: str | None = None
    """The harness's named reward components for this turn."""


class RolloutToolCall(BaseModel):
    id: str
    name: str
    arguments_json: str
    attributes_json: str | None = None
    function_attributes_json: str | None = None


class ChatMessage(BaseModel):
    role: str = Field(min_length=1)
    content: str | None = None
    content_json: str | None = None
    """The wire value for content other than text, including explicit null."""
    tool_calls: list[RolloutToolCall] | None = None
    tool_call_id: str | None = None
    attributes_json: str | None = None


class RolloutMessage(BaseModel):
    """One transcript entry, including the original payload if the message is malformed."""

    message: ChatMessage | None = None
    invalid_message_json: str | None = None
    generation: ModelGeneration | None = None


class UnansweredRequest(BaseModel):
    """A model request that produced no usable turn, with exact prompt tokens when known."""

    prompt_token_ids: list[int] | None = None
    request_options_json: str
    context_rejected: bool = False


class RolloutConversation(BaseModel):
    """One recorded conversation, keyed by its position within the rollout."""

    attempt_id: str
    rollout_id: str
    conversation_index: int
    messages: list[RolloutMessage]
    unanswered_request: UnansweredRequest | None = None


class RolloutFailure(BaseModel):
    exception_type: str
    category: ErrorCategory
    cause_type: str | None = None
    operation: str | None = None
    provider_status_code: int | None = None
    retry_disposition: RetryDisposition
    diagnostics_json: str | None = None


class RolloutArtifact(BaseModel):
    """A task output file. Resolve the URI against the containing FineStore."""

    path: str
    uri: str
    size_bytes: int


class TaskInputRow(BaseModel):
    """The input artifact and its zero-based row position before filtering."""

    uri: str
    index: int
    identity: str | None = None


class RolloutOutcome(BaseModel):
    """The worker's assessment after applying rollout validity rules and group grading."""

    status: GradeStatus
    reward: float | None
    reason: str | None = None


class RolloutMetric(BaseModel):
    name: str
    value: FiniteFloat = Field(strict=True)


class RolloutAttempt(BaseModel):
    """Task, grading, and execution data shared by one rollout's conversations."""

    schema_version: Literal[1] = 1
    attempt_id: str
    rollout_id: str
    run_id: str | None = None
    phase: RolloutPhase
    evaluation: str | None = None
    evaluation_step: int | None = None
    """Trainer step of the evaluation checkpoint, or -1 for standalone evaluations."""
    policy_step: int | None = None
    """Policy step at the time a training rollout was leased."""
    group_id: str
    repetition_index: int
    retry_index: int
    finished_at_ms: int
    task_id: str
    native_uid: str
    harness: str
    input_row: TaskInputRow | None = None
    sampling_json: str
    chat_template_kwargs_json: str | None = None
    """Runner-level chat template arguments merged into every request's options."""
    stop_reason: str
    grades: list[RolloutGrade] = Field(default_factory=list)
    group_grader: str | None = None
    outcome: RolloutOutcome
    failure: RolloutFailure | None = None
    artifacts: list[RolloutArtifact] = Field(default_factory=list)
    metrics: list[RolloutMetric] = Field(default_factory=list)


@dataclass(frozen=True)
class RolloutRecord:
    """A rollout assembled from its attempt and ordered conversation rows."""

    attempt: RolloutAttempt
    conversations: tuple[RolloutConversation, ...]


_ATTEMPT_SCHEMA = arrow_schema(RolloutAttempt)
_CONVERSATION_SCHEMA = arrow_schema(RolloutConversation)


class RolloutLog:
    """Publish attempts, conversations, and captured files in one commit."""

    def __init__(self, records_uri: str):
        self._store = DataStore.open(records_uri)
        self._store.table(
            ROLLOUT_ATTEMPTS_TABLE,
            primary_key=ROLLOUT_ATTEMPT_KEY,
            schema=_ATTEMPT_SCHEMA,
            on_conflict=OnConflict.SUPERSEDE,
        )
        self._store.table(
            ROLLOUT_CONVERSATIONS_TABLE,
            primary_key=ROLLOUT_CONVERSATION_KEY,
            schema=_CONVERSATION_SCHEMA,
            on_conflict=OnConflict.SUPERSEDE,
        )

    def write(self, records: Sequence[RolloutRecord], artifacts: Mapping[str, bytes]) -> None:
        if not records:
            return
        with self._store.unbounded_transaction() as transaction:
            for name, content in artifacts.items():
                transaction.write_object(name, content)
            transaction.table(ROLLOUT_ATTEMPTS_TABLE).extend(record.attempt.model_dump() for record in records)
            transaction.table(ROLLOUT_CONVERSATIONS_TABLE).extend(
                conversation.model_dump() for record in records for conversation in record.conversations
            )

    def close(self) -> None:
        self._store.close()


def chat_template_arguments(attempt: RolloutAttempt, generation: ModelGeneration) -> dict[str, object]:
    """The chat template arguments a turn's request carried: the runner's merged with the task's."""
    runner: dict[str, object] = json.loads(attempt.chat_template_kwargs_json or "{}")
    options = json.loads(generation.request_options_json)
    task: dict[str, object] = options.get("chat_template_kwargs", {})
    return {**runner, **task}


def wire_messages(conversation: RolloutConversation) -> list[dict[str, object]]:
    """Rebuild the chat-server messages a transcript's turns answered, in order.

    Tool-call arguments decode from their JSON form, structured message content returns to its wire
    value, and the remaining recorded attributes restore, so a consumer can re-render each turn's
    prompt with the recorded chat template arguments and tool schemas. A malformed entry restores
    its original payload, which never had a validated chat form.
    """
    return [_wire_message(entry) for entry in conversation.messages]


def _wire_message(entry: RolloutMessage) -> dict[str, object]:
    if entry.message is None:
        original: dict[str, object] = json.loads(entry.invalid_message_json or "{}")
        return original
    message = entry.message
    if message.attributes_json is not None:
        rebuilt: dict[str, object] = dict(json.loads(message.attributes_json))
    else:
        rebuilt = {}
    rebuilt["role"] = message.role
    if message.content_json is not None:
        rebuilt["content"] = json.loads(message.content_json)
    elif message.content is not None:
        rebuilt["content"] = message.content
    if message.tool_calls is not None:
        rebuilt["tool_calls"] = [_wire_tool_call(call) for call in message.tool_calls]
    if message.tool_call_id is not None:
        rebuilt["tool_call_id"] = message.tool_call_id
    return rebuilt


def _wire_tool_call(call: RolloutToolCall) -> dict[str, object]:
    rebuilt: dict[str, object] = {} if call.attributes_json is None else dict(json.loads(call.attributes_json))
    function: dict[str, object] = (
        {} if call.function_attributes_json is None else dict(json.loads(call.function_attributes_json))
    )
    function["name"] = call.name
    function["arguments"] = json.loads(call.arguments_json)
    rebuilt["id"] = call.id
    rebuilt["function"] = function
    return rebuilt


def _conversation_rows(view: ReadView, attempt_id: str, rollout_id: str | None = None) -> Generator[dict]:
    where: list[tuple[str, str, object]] = [("attempt_id", "==", attempt_id)]
    if rollout_id is not None:
        where.append(("rollout_id", "==", rollout_id))
    return view.iter_rows(ROLLOUT_CONVERSATIONS_TABLE, where=where)


def iter_rollout_conversations(
    records_uri: str, *, attempt_id: str, rollout_id: str | None = None
) -> Iterator[RolloutConversation]:
    """Read conversation rows in rollout and conversation order."""
    for row in _conversation_rows(ReadView(records_uri), attempt_id, rollout_id):
        yield RolloutConversation.model_validate(row)


def read_rollout_conversation(
    records_uri: str, *, attempt_id: str, rollout_id: str, conversation_index: int
) -> RolloutConversation | None:
    """Look up one conversation without loading its siblings."""
    row = ReadView(records_uri).point(
        ROLLOUT_CONVERSATIONS_TABLE, attempt_id=attempt_id, rollout_id=rollout_id, conversation_index=conversation_index
    )
    return None if row is None else RolloutConversation.model_validate(row)


def iter_rollouts(
    records_uri: str,
    *,
    attempt_id: str,
    group_id: str | None = None,
    phase: RolloutPhase | None = None,
    evaluation: str | None = None,
    evaluation_step: int | None = None,
    policy_step: int | None = None,
) -> Iterator[RolloutRecord]:
    """Scan rollout records from one pinned FineStore view."""
    where: list[tuple[str, str, object]] = [("attempt_id", "==", attempt_id)]
    for column, value in (
        ("group_id", group_id),
        ("phase", phase),
        ("evaluation", evaluation),
        ("evaluation_step", evaluation_step),
        ("policy_step", policy_step),
    ):
        if value is not None:
            where.append((column, "==", value))
    view = ReadView(records_uri)
    with closing(view.iter_rows(ROLLOUT_ATTEMPTS_TABLE, where=where)) as attempts:
        if len(where) > 1:
            for row in attempts:
                yield _assemble_rollout(view, RolloutAttempt.model_validate(row))
            return
        if (row := next(attempts, None)) is None:
            return
        with closing(_conversation_rows(view, attempt_id)) as rows:
            conversations = groupby(rows, key=itemgetter("rollout_id"))
            current = next(conversations, None)
            while row is not None:
                attempt = RolloutAttempt.model_validate(row)
                while current is not None and current[0] < attempt.rollout_id:
                    current = next(conversations, None)
                transcript = ()
                if current is not None and current[0] == attempt.rollout_id:
                    transcript = tuple(RolloutConversation.model_validate(chat) for chat in current[1])
                yield RolloutRecord(attempt, transcript)
                row = next(attempts, None)


def read_rollout(records_uri: str, *, attempt_id: str, rollout_id: str) -> RolloutRecord | None:
    """Read one physical rollout within a run attempt, or return None if absent."""
    view = ReadView(records_uri)
    row = view.point(ROLLOUT_ATTEMPTS_TABLE, attempt_id=attempt_id, rollout_id=rollout_id)
    return None if row is None else _assemble_rollout(view, RolloutAttempt.model_validate(row))


def read_rollout_group(records_uri: str, *, attempt_id: str, group_id: str) -> list[RolloutRecord]:
    """Read a group's physical attempts in sample and retry order."""
    view = ReadView(records_uri)
    where = [("attempt_id", "==", attempt_id), ("group_id", "==", group_id)]
    attempts = (RolloutAttempt.model_validate(row) for row in view.iter_rows(ROLLOUT_ATTEMPTS_TABLE, where=where))
    return [
        _assemble_rollout(view, attempt)
        for attempt in sorted(attempts, key=lambda row: (row.repetition_index, row.retry_index))
    ]


def _assemble_rollout(view: ReadView, attempt: RolloutAttempt) -> RolloutRecord:
    conversations = tuple(
        RolloutConversation.model_validate(row)
        for row in _conversation_rows(view, attempt.attempt_id, attempt.rollout_id)
    )
    return RolloutRecord(attempt, conversations)
