# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""FineStore exchange format for native RL conversations and their attempts."""

from collections.abc import Generator, Iterator, Mapping, Sequence
from contextlib import closing
from dataclasses import dataclass
from itertools import groupby
from operator import itemgetter
from typing import Literal

from pydantic import BaseModel, Field, FiniteFloat
from rltypes.conversations import RolloutConversation
from rltypes.grading import Outcome, RolloutGrade
from rltypes.task_errors import ErrorCategory, RetryDisposition

from finestore.layout import OnConflict
from finestore.reader import ReadView
from finestore.schema import arrow_schema
from finestore.store import DataStore

ROLLOUT_ATTEMPTS_TABLE = "rollout_attempts"
ROLLOUT_CONVERSATIONS_TABLE = "rollout_conversations"
ROLLOUT_ATTEMPT_KEY = ("attempt_id", "rollout_id")
ROLLOUT_CONVERSATION_KEY = (*ROLLOUT_ATTEMPT_KEY, "conversation_index")
RolloutPhase = Literal["train", "eval"]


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

    status: Outcome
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
