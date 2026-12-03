# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The serialized exchange format for completed native RL rollouts."""

from collections.abc import Iterator, Mapping, Sequence
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field
from rigging.task_errors import ErrorCategory, RetryDisposition

from finestore.layout import OnConflict
from finestore.reader import ReadView
from finestore.schema import arrow_schema
from finestore.store import DataStore

ROLLOUTS_TABLE = "rollouts"
ROLLOUTS_KEY = ("attempt_id", "rollout_id")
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
    """The producer of the result. Task grading includes answer extraction."""

    SUBMISSION_VALIDATION = "submission_validation"
    TASK_GRADING = "task_grading"
    HARNESS = "harness"
    EPISODE = "episode"
    GROUP_GRADER = "group_grader"


class MessageRef(BaseModel):
    """Zero-based positions in the rollout's conversations and the selected conversation's messages."""

    conversation_index: int
    message_index: int


class RolloutGrade(BaseModel):
    """One grader's outputs for a rollout or a specific model response."""

    source: GraderSource
    message_ref: MessageRef | None = None
    status: GradeStatus
    scores: list[float]
    verdict: GradeVerdict
    failure: GradeFailure | None = None
    message: str | None = None
    detail_json: str | None = None
    diagnostics_json: str | None = None
    duration_seconds: float | None = None
    process: GraderProcess | None = None


class TokenSpan(BaseModel):
    """Zero-based half-open offsets into the enclosing conversation's token IDs."""

    start: int
    end: int


class ModelGeneration(BaseModel):
    """Token and request evidence for a model response."""

    prompt: TokenSpan
    response: TokenSpan
    request_options_json: str | None = None
    logprobs: list[float] | None = None
    stop_reason: str
    response_text: str | None = None
    """Transport text when it differs from the message's string content."""


class RolloutToolCall(BaseModel):
    id: str
    name: str
    arguments_json: str
    attributes_json: str | None = None
    function_attributes_json: str | None = None


class ChatMessage(BaseModel):
    role: str
    content_json: str | None = None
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

    message_count: int
    prompt: TokenSpan | None = None
    request_options_json: str | None = None
    context_rejected: bool = False


class RolloutConversation(BaseModel):
    """An ordered transcript and the tokens referenced by its model generations."""

    messages: list[RolloutMessage]
    default_request_options_json: str
    token_ids: list[int]
    unanswered_request: UnansweredRequest | None = None

    def tokens(self, span: TokenSpan) -> list[int]:
        return self.token_ids[span.start : span.end]

    def request_options_json(self, request: ModelGeneration | UnansweredRequest) -> str:
        """Return the request's JSON options or the conversation defaults."""
        options = request.request_options_json
        return self.default_request_options_json if options is None else options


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
    value: float


class RolloutRecord(BaseModel):
    """One physical rollout attempt and its evidence, with the train or eval step that scheduled it."""

    schema_version: Literal[1] = 1
    attempt_id: str
    rollout_id: str
    run_id: str | None = None
    phase: RolloutPhase
    evaluation: str | None = None
    step: int | None = None
    group_id: str
    repetition_index: int
    retry_index: int
    finished_at_ms: int
    task_id: str
    native_uid: str
    harness: str
    input_row: TaskInputRow | None = None
    sampling_json: str
    stop_reason: str
    conversations: list[RolloutConversation]
    grades: list[RolloutGrade] = Field(default_factory=list)
    group_grader: str | None = None
    outcome: RolloutOutcome
    failure: RolloutFailure | None = None
    artifacts: list[RolloutArtifact] = Field(default_factory=list)
    metrics: list[RolloutMetric] = Field(default_factory=list)


_ROLLOUT_SCHEMA = arrow_schema(RolloutRecord)


class RolloutLog:
    """Publish rollout records and their named artifacts in one FineStore commit."""

    def __init__(self, records_uri: str):
        self._store = DataStore.open(records_uri)
        self._store.table(
            ROLLOUTS_TABLE,
            primary_key=ROLLOUTS_KEY,
            schema=_ROLLOUT_SCHEMA,
            on_conflict=OnConflict.SUPERSEDE,
        )

    def write(self, records: Sequence[RolloutRecord], artifacts: Mapping[str, bytes]) -> None:
        if not records:
            return
        with self._store.unbounded_transaction() as transaction:
            for name, content in artifacts.items():
                transaction.write_object(name, content)
            transaction.table(ROLLOUTS_TABLE).extend(record.model_dump() for record in records)

    def close(self) -> None:
        self._store.close()


def iter_rollouts(
    records_uri: str,
    *,
    attempt_id: str,
    group_id: str | None = None,
    phase: RolloutPhase | None = None,
    evaluation: str | None = None,
    step: int | None = None,
) -> Iterator[RolloutRecord]:
    """Scan rollout records from one pinned FineStore view."""
    where: list[tuple[str, str, object]] = [("attempt_id", "==", attempt_id)]
    for column, value in (
        ("group_id", group_id),
        ("phase", phase),
        ("evaluation", evaluation),
        ("step", step),
    ):
        if value is not None:
            where.append((column, "==", value))
    view = ReadView(records_uri)
    for row in view.iter_rows(ROLLOUTS_TABLE, where=where):
        yield RolloutRecord.model_validate(row)


def read_rollout(records_uri: str, *, attempt_id: str, rollout_id: str) -> RolloutRecord | None:
    """Read one physical rollout within a run attempt, or return None if absent."""
    row = ReadView(records_uri).point(ROLLOUTS_TABLE, attempt_id=attempt_id, rollout_id=rollout_id)
    return None if row is None else RolloutRecord.model_validate(row)


def read_rollout_group(records_uri: str, *, attempt_id: str, group_id: str) -> list[RolloutRecord]:
    """Read a group's physical attempts in sample and retry order."""
    return sorted(
        iter_rollouts(records_uri, attempt_id=attempt_id, group_id=group_id),
        key=lambda row: (row.repetition_index, row.retry_index),
    )
