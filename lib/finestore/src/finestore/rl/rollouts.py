# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""FineStore physical Parquet schemas and memory-to-Parquet codec for RL and eval rollouts."""

import json
import math
import re
from collections.abc import Callable, Generator, Iterable, Iterator, Mapping, Sequence
from contextlib import closing
from dataclasses import dataclass
from itertools import groupby
from operator import itemgetter
from typing import Any, Literal, Protocol

import pyarrow as pa
from pydantic import BaseModel, Field, FiniteFloat, ValidationError, field_validator
from pydantic_core import PydanticSerializationError, to_json
from rltypes.grading import GradeResult, GraderProcess, GraderSource, GradeVerdict, GradingFailure, Outcome
from rltypes.rollouts import (
    ChatMessage as RolloutChatMessage,
)
from rltypes.rollouts import (
    ConversationRecord,
    ModelRequest,
    ModelTurn,
    RolloutStep,
    TokenUsage,
    ToolCall,
)
from rltypes.task_errors import ErrorCategory, ErrorIdentity, RetryDisposition

from finestore.layout import OnConflict, TableMetadata
from finestore.reader import ReadView
from finestore.rl.strata import TaskEvaluationIdentity
from finestore.schema import arrow_schema
from finestore.store import DataStore, Transaction

ROLLOUT_ATTEMPTS_TABLE = "rollout_attempts"
ROLLOUT_CONVERSATIONS_TABLE = "rollout_conversations"
ROLLOUT_ATTEMPT_KEY = ("attempt_id", "rollout_id")
ROLLOUT_CONVERSATION_KEY = (*ROLLOUT_ATTEMPT_KEY, "conversation_index")
ROLLOUT_ARTIFACTS_PREFIX = "rollout-artifacts"
LEGACY_ROLLOUT_TABLES = frozenset(
    {"evaluations", "evaluation_attempts", "samples", "steps", "rollouts_v1", "evaluation_traces"}
)
_EVALUATION_RUN_OBJECT = "evaluation/run.json"
RolloutPhase = Literal["train", "eval"]


class RolloutView(Protocol):
    """Read-only archive surface satisfied by ReadView, LegacyReadView, and LooseSamplesView."""

    root: str

    def table_names(self) -> tuple[str, ...]: ...

    def list_shards(self, table: str) -> Sequence[Any]: ...

    def scan(
        self,
        table: str,
        *,
        columns: Sequence[str] | None = None,
        where: list[tuple[str, str, object]] | None = None,
    ) -> pa.Table | None: ...

    def iter_rows(
        self,
        table: str,
        *,
        columns: Sequence[str] | None = None,
        where: list[tuple[str, str, object]] | None = None,
    ) -> Generator[dict, None, None]: ...

    def point(self, table: str, **keys: Any) -> dict | None: ...

    def read_blob(self, name: str) -> bytes | None: ...

    def read_blobs(self, names: Sequence[str]) -> dict[str, bytes]: ...

    def blob_metadata(self, name: str) -> dict[str, object] | None: ...

    def resolve(self, uri: str) -> bytes | None: ...

    def is_sealed(self) -> bool: ...


class UnmigratedRolloutStorageError(ValueError):
    """Raised when a FineStore archive holds unmigrated legacy evaluation or RL rollout tables."""


def require_rollout_storage(view: ReadView) -> None:
    """Reject unmigrated legacy evaluation or RL roots instead of silently returning empty or v1 rows."""
    tables = set(view.table_names())
    cmd = f"uv run experiments/evaluation/migrations/zephyr_migrate_rollouts.py --run --in-place --root {view.root}"
    if legacy := sorted(tables & LEGACY_ROLLOUT_TABLES):
        raise UnmigratedRolloutStorageError(
            f"Unmigrated legacy storage tables {legacy} found in {view.root}; run `{cmd}` first."
        )
    if ROLLOUT_ATTEMPTS_TABLE not in tables and view.blob_metadata(_EVALUATION_RUN_OBJECT) is not None:
        raise UnmigratedRolloutStorageError(
            f"Unmigrated evaluation archive {view.root} (missing {ROLLOUT_ATTEMPTS_TABLE}); run `{cmd}` first."
        )


def _legacy_read():
    # Local import breaks the circular dependency with legacy_read, which imports RolloutAttempt/RolloutConversation.
    from finestore.rl import legacy_read  # noqa: PLC0415

    return legacy_read


def open_rollout_view(root: str) -> RolloutView:
    """Open a read-only rollout view supporting canonical v2, format-v1, and legacy loose-parquet roots."""
    return _legacy_read().open_legacy_compatible_view(root)


def has_rollout_storage(view: RolloutView) -> bool:
    """Return True if ``view`` contains canonical or legacy-convertible rollout storage."""
    return ROLLOUT_ATTEMPTS_TABLE in view.table_names() or _legacy_read().has_legacy_rollout_storage(view)


def rollout_evaluations(view: RolloutView) -> tuple[int, tuple[str, ...]]:
    """Return ``(shard_count, sorted_unique_evaluations)`` for one rollout view."""
    legacy_read = _legacy_read()
    if legacy_read.has_legacy_rollout_storage(view):
        return legacy_read.legacy_rollout_evaluations(view)
    if ROLLOUT_ATTEMPTS_TABLE not in view.table_names():
        return 0, ()
    shard_count = len(view.list_shards(ROLLOUT_ATTEMPTS_TABLE))
    if not shard_count:
        return 0, ()
    table = view.scan(ROLLOUT_ATTEMPTS_TABLE, columns=["evaluation"])
    if table is None or not table.num_rows:
        return shard_count, ()
    tasks = tuple(sorted({value for value in table.column("evaluation").to_pylist() if value is not None}))
    return shard_count, tasks


def _coerce_arrow_map(value: Any) -> Any:
    if isinstance(value, list):
        return {k: v for k, v in value if v is not None}
    return value


class ScoredChoice(BaseModel):
    """One scored candidate option in a likelihood or multiple-choice rollout."""

    label: str
    text: str
    loglikelihood: float | None = None
    is_greedy: bool | None = None
    is_target: bool = False
    is_selected: bool = False


class RolloutGrade(BaseModel):
    """One grader's outputs for a rollout or a specific model response."""

    source: GraderSource
    status: Outcome
    score: float | None
    verdict: GradeVerdict
    score_min: float | None = None
    score_max: float | None = None
    failure: GradingFailure | None = None
    reason: str | None = None
    method: str | None = None
    metric: str | None = None
    filter: str | None = None
    extracted: str | None = None
    metric_weights: dict[str, float] | None = None
    """Per-metric weights for ``SummaryKind.WEIGHTED_MEAN`` reductions."""
    detail_json: str | None = None
    diagnostics_json: str | None = None
    duration_seconds: float | None = None
    process: GraderProcess | None = None

    @field_validator("metric_weights", mode="before")
    @classmethod
    def _coerce_metric_weights(cls, value: Any) -> Any:
        return _coerce_arrow_map(value)


class RolloutTokenUsage(BaseModel):
    prompt_tokens: int
    completion_tokens: int


class ModelGeneration(BaseModel):
    """Token and request evidence for a model response."""

    prompt_token_ids: list[int] | None = None
    response_token_ids: list[int] | None = None
    request_options_json: str | None = None
    logprobs: list[float] | None = None
    response_policy_steps: list[int | None] | None = None
    """Policy step for each response token when stamped by the engine."""
    stop_reason: str | None = None
    response_text: str | None = None
    """Transport text when it differs from the message's string content."""
    reasoning: str | None = None
    """Provider-reported reasoning text kept outside the wire message."""
    refusal: str | None = None
    """Provider-reported refusal text, if any."""
    model: str | None = None
    """Served model identifier when it varies across turns."""
    cost_usd: float | None = None
    usage: RolloutTokenUsage | None = None
    grades: list[RolloutGrade] = Field(default_factory=list)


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
    reasoning_content: str | None = None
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
    """One recorded conversation row, keyed by its position within the rollout."""

    attempt_id: str
    rollout_id: str
    conversation_index: int
    messages: list[RolloutMessage]
    unanswered_request: UnansweredRequest | None = None

    def generated_messages(self) -> tuple[RolloutMessage, ...]:
        """All entries in this conversation that were produced by a model generation."""
        return tuple(entry for entry in self.messages if entry.generation is not None)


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
    """The input corpus/artifact and the row that produced this rollout."""

    uri: str
    index: int | None = None
    identity: str | None = None


class RolloutOutcome(BaseModel):
    """The worker's assessment after applying rollout validity rules and group grading."""

    status: Outcome
    reward: float | None
    reason: str | None = None


class RolloutMetric(BaseModel):
    name: str
    value: FiniteFloat = Field(strict=True)


class RolloutAttempt(BaseModel):
    """Task, grading, and execution data shared by one rollout's conversations."""

    schema_version: Literal[1, 2] = 2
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
    seed: int | None = None
    finished_at_ms: int | None = None
    duration_seconds: float | None = None
    task_id: str
    native_uid: str
    data_source: str | None = None
    task_identity: TaskEvaluationIdentity | None = None
    groups: dict[str, str] | None = None
    harness: str
    input_row: TaskInputRow | None = None
    sampling_json: str | None = None
    stop_reason: str | None = None
    usage: RolloutTokenUsage | None = None
    grades: list[RolloutGrade] = Field(default_factory=list)
    group_grader: str | None = None
    outcome: RolloutOutcome
    """Settled rollout status and primary scalar score (``outcome.reward``) written by every producer."""
    passed: bool | None = None
    """Settled binary pass verdict for binary primary metrics; ``None`` for continuous or ungraded rollouts."""
    target_text: str | None = None
    choices: list[ScoredChoice] | None = None
    failure: RolloutFailure | None = None
    error_treatment: str | None = None
    reused_from: str | None = None
    artifacts: list[RolloutArtifact] = Field(default_factory=list)
    metrics: list[RolloutMetric] = Field(default_factory=list)

    @field_validator("groups", mode="before")
    @classmethod
    def _coerce_groups(cls, value: Any) -> Any:
        return _coerce_arrow_map(value)


@dataclass(frozen=True)
class RolloutRecord:
    """A rollout assembled from its attempt and ordered conversation rows."""

    attempt: RolloutAttempt
    conversations: tuple[RolloutConversation, ...]


_LONE_SURROGATE = re.compile("[\ud800-\udfff]")


def _utf8(text: str) -> str:
    return _LONE_SURROGATE.sub("\ufffd", text)


def _sanitize_json_value(value: object) -> object:
    if isinstance(value, str):
        return _utf8(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {_utf8(k) if isinstance(k, str) else k: _sanitize_json_value(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_sanitize_json_value(v) for v in value]
    return value


def rollout_json(value: object) -> str:
    """Encode a JSON payload for Arrow storage with non-finite floats as null and invalid UTF-8 replaced."""
    try:
        return to_json(value, inf_nan_mode="null", fallback=None).decode("utf-8")
    except PydanticSerializationError:
        return to_json(_sanitize_json_value(value), inf_nan_mode="null", fallback=None).decode("utf-8")


def rollout_grade(
    grade: GradeResult,
    source: GraderSource,
    *,
    method: str | None = None,
    metric: str | None = None,
    filter_name: str | None = None,
    extracted: str | None = None,
    metric_weights: dict[str, float] | None = None,
    extra_diagnostics: Mapping[str, Any] | None = None,
    encode_json: Callable[[object], str] = rollout_json,
) -> RolloutGrade:
    """Convert an in-memory ``GradeResult`` into a FineStore ``RolloutGrade``."""
    verdict = (
        GradeVerdict.NOT_REPORTED if grade.passed is None else (GradeVerdict.PASS if grade.passed else GradeVerdict.FAIL)
    )
    diagnostics = dict(grade.diagnostics)
    if extra_diagnostics:
        diagnostics.update(extra_diagnostics)
    return RolloutGrade(
        source=source,
        status=grade.status,
        score=grade.reward,
        verdict=verdict,
        score_min=None if grade.reward is None else grade.score_min,
        score_max=None if grade.reward is None else grade.score_max,
        failure=grade.failure,
        reason=grade.error,
        method=method,
        metric=metric,
        filter=filter_name,
        extracted=extracted,
        metric_weights=metric_weights,
        detail_json=None if grade.detail is None else encode_json(grade.detail),
        diagnostics_json=encode_json(diagnostics) if diagnostics else None,
        duration_seconds=grade.duration_seconds,
        process=grade.process,
    )


def rollout_failure(
    failure: ErrorIdentity | None,
    *,
    extra_diagnostics: Mapping[str, Any] | None = None,
    encode_json: Callable[[object], str] = rollout_json,
) -> RolloutFailure | None:
    """Convert an in-memory ``ErrorIdentity`` into a FineStore ``RolloutFailure``."""
    if failure is None:
        return None
    diagnostics = dict(failure.diagnostics)
    if extra_diagnostics:
        diagnostics.update(extra_diagnostics)
    return RolloutFailure(
        exception_type=failure.exception_type,
        category=failure.category,
        cause_type=failure.cause_type,
        operation=failure.operation,
        provider_status_code=failure.provider_status_code,
        retry_disposition=failure.retry_disposition,
        diagnostics_json=encode_json(diagnostics) if diagnostics else None,
    )


def _rollout_tool_call(call: ToolCall) -> RolloutToolCall:
    attributes = dict(call.extra)
    if call.type is not None:
        attributes["type"] = call.type
    return RolloutToolCall(
        id=_utf8(call.id),
        name=_utf8(call.name),
        arguments_json=rollout_json(call.arguments),
        attributes_json=rollout_json(attributes) if attributes else None,
        function_attributes_json=rollout_json(call.function_extra) if call.function_extra else None,
    )


def rollout_message(
    message: RolloutChatMessage,
    generation: ModelGeneration | None = None,
) -> RolloutMessage:
    """Convert a typed ChatMessage into a FineStore RolloutMessage, keeping schema-invalid payloads raw."""
    try:
        extra = dict(message.extra)
        content = content_json = None
        if isinstance(message.content, str):
            content = _utf8(message.content)
        elif message.content is not None:
            content_json = rollout_json(message.content)
        elif "content" in extra:
            content_json = rollout_json(extra.pop("content"))
        chat = ChatMessage(
            role=_utf8(message.role),
            content=content,
            content_json=content_json,
            reasoning_content=_utf8(message.reasoning_content) if message.reasoning_content is not None else None,
            tool_calls=None if message.tool_calls is None else [_rollout_tool_call(call) for call in message.tool_calls],
            tool_call_id=_utf8(message.tool_call_id) if message.tool_call_id is not None else None,
            attributes_json=rollout_json(extra) if extra else None,
        )
    except ValidationError:
        return RolloutMessage(invalid_message_json=rollout_json(message.to_wire()), generation=generation)
    return RolloutMessage(message=chat, generation=generation)


def rollout_message_to_chat(entry: RolloutMessage) -> RolloutChatMessage:
    """Reconstruct a typed ChatMessage from a stored RolloutMessage."""
    if entry.invalid_message_json is not None:
        raw = json.loads(entry.invalid_message_json)
        return (
            RolloutChatMessage.from_wire_or_raw(raw)
            if isinstance(raw, Mapping)
            else RolloutChatMessage(role="", content=raw)
        )
    assert entry.message is not None
    chat = entry.message
    extra = json.loads(chat.attributes_json) if chat.attributes_json else {}
    content: Any = chat.content
    if content is None and chat.content_json is not None:
        content = json.loads(chat.content_json)
        if content is None:
            extra["content"] = None
    tool_calls: tuple[ToolCall, ...] | None = None
    if chat.tool_calls is not None:
        calls: list[ToolCall] = []
        for call in chat.tool_calls:
            call_extra: dict[str, Any] = json.loads(call.attributes_json) if call.attributes_json else {}
            call_type = call_extra.pop("type", None)
            if call_type is not None and not isinstance(call_type, str):
                call_extra["type"] = call_type
                call_type = None
            function_extra: dict[str, Any] = (
                json.loads(call.function_attributes_json) if call.function_attributes_json else {}
            )
            calls.append(
                ToolCall(
                    id=call.id,
                    name=call.name,
                    arguments=json.loads(call.arguments_json),
                    type=call_type,
                    extra=call_extra,
                    function_extra=function_extra,
                )
            )
        tool_calls = tuple(calls)
    return RolloutChatMessage(
        role=chat.role,
        content=content,
        reasoning_content=chat.reasoning_content,
        tool_calls=tool_calls,
        tool_call_id=chat.tool_call_id,
        extra=extra,
    )


def rollout_message_from_dict(
    message: Mapping[str, object],
    generation: ModelGeneration | None = None,
) -> RolloutMessage:
    """Convert an OpenAI-style wire chat message dict into a RolloutMessage, keeping malformed payloads raw."""
    try:
        chat = RolloutChatMessage.from_wire(message)
    except (KeyError, TypeError, ValueError):
        return RolloutMessage(invalid_message_json=rollout_json(message), generation=generation)
    return rollout_message(chat, generation)


def rollout_message_to_dict(entry: RolloutMessage) -> dict[str, Any]:
    """Reconstruct an OpenAI-style wire chat message dict from a RolloutMessage."""
    if entry.invalid_message_json is not None:
        return json.loads(entry.invalid_message_json)
    return rollout_message_to_chat(entry).to_wire()


def unanswered_request_record(
    request: ModelRequest,
    *,
    context_rejected: bool = False,
    encode_options: Callable[[object], str] = rollout_json,
) -> UnansweredRequest:
    return UnansweredRequest(
        prompt_token_ids=None if request.prompt_token_ids is None else list(request.prompt_token_ids),
        request_options_json=encode_options(request.options),
        context_rejected=context_rejected,
    )


def rollout_conversation(
    item: ConversationRecord,
    *,
    attempt_id: str,
    rollout_id: str,
    conversation_index: int,
    step_grades: Callable[[RolloutStep], list[RolloutGrade]] | None = None,
    step_policy_steps: Callable[[RolloutStep], list[int | None] | None] | None = None,
    encode_options: Callable[[object], str] = rollout_json,
) -> RolloutConversation:
    """Convert an in-memory ConversationRecord into a FineStore RolloutConversation row."""
    initial_messages = item.messages[: item.steps[0].message_index] if item.steps else item.messages
    messages = [rollout_message(message) for message in initial_messages]
    for step in item.steps:
        turn = step.turn
        usage = (
            None
            if turn.usage is None
            else RolloutTokenUsage(
                prompt_tokens=turn.usage.prompt_tokens,
                completion_tokens=turn.usage.completion_tokens,
            )
        )
        generation = ModelGeneration(
            prompt_token_ids=list(turn.prompt_token_ids),
            response_token_ids=list(turn.response_token_ids),
            request_options_json=encode_options(step.request_options),
            logprobs=None if turn.logprobs is None else list(turn.logprobs),
            response_policy_steps=None if step_policy_steps is None else step_policy_steps(step),
            stop_reason=turn.stop_reason,
            response_text=None if turn.text == turn.message.content else turn.text,
            reasoning=turn.reasoning,
            refusal=turn.refusal,
            usage=usage,
            grades=[] if step_grades is None else step_grades(step),
        )
        messages.append(rollout_message(turn.message, generation))
        messages.extend(rollout_message(message) for message in step.transition.observations)
    unanswered = (
        None
        if item.unanswered_request is None
        else unanswered_request_record(item.unanswered_request, encode_options=encode_options)
    )
    return RolloutConversation(
        attempt_id=attempt_id,
        rollout_id=rollout_id,
        conversation_index=conversation_index,
        messages=messages,
        unanswered_request=unanswered,
    )


def model_turn_from_message(entry: RolloutMessage) -> ModelTurn:
    """Reconstruct a ModelTurn from a stored RolloutMessage."""
    generation = entry.generation
    if generation is None:
        raise ValueError("RolloutMessage has no ModelGeneration")
    message = rollout_message_to_chat(entry)
    content = message.content
    text = (
        generation.response_text
        if generation.response_text is not None
        else (content if isinstance(content, str) else "")
    )
    usage = (
        TokenUsage(generation.usage.prompt_tokens, generation.usage.completion_tokens)
        if generation.usage is not None
        else None
    )
    return ModelTurn(
        message=message,
        prompt_token_ids=tuple(generation.prompt_token_ids or ()),
        response_token_ids=tuple(generation.response_token_ids or ()),
        logprobs=tuple(generation.logprobs) if generation.logprobs is not None else None,
        stop_reason=generation.stop_reason or "",
        text=text,
        reasoning=generation.reasoning,
        refusal=generation.refusal,
        usage=usage,
    )


_ATTEMPT_SCHEMA = arrow_schema(RolloutAttempt)
_CONVERSATION_SCHEMA = arrow_schema(RolloutConversation)


def register_rollout_tables(store: DataStore) -> None:
    """Register canonical rollout_attempts and rollout_conversations tables on an open FineStore."""
    store.table(
        ROLLOUT_ATTEMPTS_TABLE,
        primary_key=ROLLOUT_ATTEMPT_KEY,
        schema=_ATTEMPT_SCHEMA,
        on_conflict=OnConflict.SUPERSEDE,
    )
    store.table(
        ROLLOUT_CONVERSATIONS_TABLE,
        primary_key=ROLLOUT_CONVERSATION_KEY,
        schema=_CONVERSATION_SCHEMA,
        on_conflict=OnConflict.SUPERSEDE,
    )


def create_rollout_tables(transaction: Transaction) -> None:
    """Create empty canonical rollout tables in ``transaction`` so they appear in the manifest immediately."""
    transaction.create_table(
        ROLLOUT_ATTEMPTS_TABLE,
        metadata=TableMetadata(primary_key=ROLLOUT_ATTEMPT_KEY, on_conflict=OnConflict.SUPERSEDE),
        schema=_ATTEMPT_SCHEMA,
    )
    transaction.create_table(
        ROLLOUT_CONVERSATIONS_TABLE,
        metadata=TableMetadata(primary_key=ROLLOUT_CONVERSATION_KEY, on_conflict=OnConflict.SUPERSEDE),
        schema=_CONVERSATION_SCHEMA,
    )


class RolloutLog:
    """Publish attempts, conversations, and captured files in one commit."""

    def __init__(self, records_uri: str):
        self._store = DataStore.open(records_uri)
        register_rollout_tables(self._store)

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


def _attempt_filters(
    *,
    attempt_id: str | None = None,
    group_id: str | None = None,
    phase: RolloutPhase | None = None,
    evaluation: str | None = None,
    evaluation_step: int | None = None,
    policy_step: int | None = None,
    task_id: str | None = None,
) -> list[tuple[str, str, object]] | None:
    where: list[tuple[str, str, object]] = []
    for column, value in (
        ("attempt_id", attempt_id),
        ("group_id", group_id),
        ("phase", phase),
        ("evaluation", evaluation),
        ("evaluation_step", evaluation_step),
        ("policy_step", policy_step),
        ("task_id", task_id),
    ):
        if value is not None:
            where.append((column, "==", value))
    return where or None


def _conversation_rows(view: RolloutView, attempt_id: str, rollout_id: str | None = None) -> Generator[dict]:
    where: list[tuple[str, str, object]] = [("attempt_id", "==", attempt_id)]
    if rollout_id is not None:
        where.append(("rollout_id", "==", rollout_id))
    return view.iter_rows(ROLLOUT_CONVERSATIONS_TABLE, where=where)


def read_rollout_attempt(view: RolloutView, *, attempt_id: str, rollout_id: str) -> RolloutAttempt | None:
    """Look up one rollout attempt by primary key from one pinned view."""
    legacy_read = _legacy_read()
    if legacy_read.has_legacy_rollout_storage(view):
        matches = legacy_read.read_legacy_attempts(view, attempt_id=attempt_id, rollout_id=rollout_id)
        return matches[0] if matches else None
    row = view.point(ROLLOUT_ATTEMPTS_TABLE, attempt_id=attempt_id, rollout_id=rollout_id)
    return None if row is None else RolloutAttempt.model_validate(row)


def read_rollout_attempts(
    view: RolloutView,
    *,
    attempt_id: str | None = None,
    group_id: str | None = None,
    phase: RolloutPhase | None = None,
    evaluation: str | None = None,
    evaluation_step: int | None = None,
    policy_step: int | None = None,
    task_id: str | None = None,
) -> Iterator[RolloutAttempt]:
    """Scan rollout attempt metadata from one pinned FineStore view without loading conversations."""
    legacy_read = _legacy_read()
    if legacy_read.has_legacy_rollout_storage(view):
        yield from legacy_read.read_legacy_attempts(
            view,
            attempt_id=attempt_id,
            group_id=group_id,
            phase=phase,
            evaluation=evaluation,
            evaluation_step=evaluation_step,
            policy_step=policy_step,
            task_id=task_id,
        )
        return
    where = _attempt_filters(
        attempt_id=attempt_id,
        group_id=group_id,
        phase=phase,
        evaluation=evaluation,
        evaluation_step=evaluation_step,
        policy_step=policy_step,
        task_id=task_id,
    )
    for row in view.iter_rows(ROLLOUT_ATTEMPTS_TABLE, where=where):
        yield RolloutAttempt.model_validate(row)


def rollout_trial_key(attempt: RolloutAttempt) -> tuple[str, int, str, int]:
    """Return ``(evaluation or "", evaluation_step or -1, group_id, repetition_index)``."""
    return (
        attempt.evaluation or "",
        attempt.evaluation_step if attempt.evaluation_step is not None else -1,
        attempt.group_id,
        attempt.repetition_index,
    )


def select_latest_attempts(attempts: Iterable[RolloutAttempt]) -> list[RolloutAttempt]:
    """Keep the highest ``retry_index`` row for each logical trial key."""
    latest: dict[tuple[str, int, str, int], RolloutAttempt] = {}
    for attempt in attempts:
        key = rollout_trial_key(attempt)
        if key not in latest or attempt.retry_index > latest[key].retry_index:
            latest[key] = attempt
    return list(latest.values())


def latest_rollout_attempts(
    view: RolloutView,
    *,
    attempt_id: str | None = None,
    group_id: str | None = None,
    phase: RolloutPhase | None = None,
    evaluation: str | None = None,
    evaluation_step: int | None = None,
    policy_step: int | None = None,
    task_id: str | None = None,
) -> list[RolloutAttempt]:
    """Return the latest retry per logical trial from ``rollout_attempts``."""
    return select_latest_attempts(
        read_rollout_attempts(
            view,
            attempt_id=attempt_id,
            group_id=group_id,
            phase=phase,
            evaluation=evaluation,
            evaluation_step=evaluation_step,
            policy_step=policy_step,
            task_id=task_id,
        )
    )


def iter_rollout_attempts(
    records_uri: str,
    *,
    attempt_id: str | None = None,
    group_id: str | None = None,
    phase: RolloutPhase | None = None,
    evaluation: str | None = None,
    evaluation_step: int | None = None,
    policy_step: int | None = None,
    task_id: str | None = None,
) -> Iterator[RolloutAttempt]:
    """Scan rollout attempt metadata without loading conversation transcripts."""
    yield from read_rollout_attempts(
        open_rollout_view(records_uri),
        attempt_id=attempt_id,
        group_id=group_id,
        phase=phase,
        evaluation=evaluation,
        evaluation_step=evaluation_step,
        policy_step=policy_step,
        task_id=task_id,
    )


def read_rollout_conversations(
    view: RolloutView, *, attempt_id: str, rollout_id: str | None = None
) -> Iterator[RolloutConversation]:
    """Read conversation rows from one pinned FineStore view in rollout and conversation order."""
    legacy_read = _legacy_read()
    if legacy_read.has_legacy_rollout_storage(view):
        yield from legacy_read.read_legacy_conversations(view, attempt_id=attempt_id, rollout_id=rollout_id)
        return
    for row in _conversation_rows(view, attempt_id, rollout_id):
        yield RolloutConversation.model_validate(row)


def iter_rollout_conversations(
    records_uri: str, *, attempt_id: str, rollout_id: str | None = None
) -> Iterator[RolloutConversation]:
    """Read conversation rows in rollout and conversation order."""
    yield from read_rollout_conversations(open_rollout_view(records_uri), attempt_id=attempt_id, rollout_id=rollout_id)


def read_rollout_conversation(
    records_uri: str, *, attempt_id: str, rollout_id: str, conversation_index: int
) -> RolloutConversation | None:
    """Look up one conversation without loading its siblings."""
    legacy_read = _legacy_read()
    view = open_rollout_view(records_uri)
    if legacy_read.has_legacy_rollout_storage(view):
        for conv in legacy_read.read_legacy_conversations(view, attempt_id=attempt_id, rollout_id=rollout_id):
            if conv.conversation_index == conversation_index:
                return conv
        return None
    row = view.point(
        ROLLOUT_CONVERSATIONS_TABLE, attempt_id=attempt_id, rollout_id=rollout_id, conversation_index=conversation_index
    )
    return None if row is None else RolloutConversation.model_validate(row)


def iter_rollouts(
    records_uri: str,
    *,
    attempt_id: str | None = None,
    group_id: str | None = None,
    phase: RolloutPhase | None = None,
    evaluation: str | None = None,
    evaluation_step: int | None = None,
    policy_step: int | None = None,
    task_id: str | None = None,
) -> Iterator[RolloutRecord]:
    """Scan rollout records from one pinned FineStore view."""
    view = open_rollout_view(records_uri)
    if _legacy_read().has_legacy_rollout_storage(view):
        for attempt in read_rollout_attempts(
            view,
            attempt_id=attempt_id,
            group_id=group_id,
            phase=phase,
            evaluation=evaluation,
            evaluation_step=evaluation_step,
            policy_step=policy_step,
            task_id=task_id,
        ):
            yield _assemble_rollout(view, attempt)
        return
    where = _attempt_filters(
        attempt_id=attempt_id,
        group_id=group_id,
        phase=phase,
        evaluation=evaluation,
        evaluation_step=evaluation_step,
        policy_step=policy_step,
        task_id=task_id,
    )
    with closing(view.iter_rows(ROLLOUT_ATTEMPTS_TABLE, where=where)) as attempts:
        if attempt_id is None or (where is not None and len(where) > 1):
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
    view = open_rollout_view(records_uri)
    attempt = read_rollout_attempt(view, attempt_id=attempt_id, rollout_id=rollout_id)
    return None if attempt is None else _assemble_rollout(view, attempt)


def read_rollout_group(records_uri: str, *, attempt_id: str, group_id: str) -> list[RolloutRecord]:
    """Read a group's physical attempts in sample and retry order."""
    view = open_rollout_view(records_uri)
    attempts = read_rollout_attempts(view, attempt_id=attempt_id, group_id=group_id)
    return [
        _assemble_rollout(view, attempt)
        for attempt in sorted(attempts, key=lambda row: (row.repetition_index, row.retry_index))
    ]


def _assemble_rollout(view: RolloutView, attempt: RolloutAttempt) -> RolloutRecord:
    conversations = tuple(read_rollout_conversations(view, attempt_id=attempt.attempt_id, rollout_id=attempt.rollout_id))
    return RolloutRecord(attempt, conversations)
