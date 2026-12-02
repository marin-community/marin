# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The serialized exchange format for completed native RL rollouts."""

from collections.abc import Iterator, Mapping, Sequence
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field, field_validator
from rigging.task_errors import ErrorCategory, RetryDisposition

from finestore.layout import OnConflict
from finestore.reader import ReadView
from finestore.rl.run_records import run_records_root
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


class GradeVerdict(StrEnum):
    PASS = "pass"
    FAIL = "fail"
    NOT_REPORTED = "not_reported"


class GradeFailure(StrEnum):
    TIMEOUT = "timeout"
    MISSING_REWARD = "missing_reward"
    EMPTY_REWARD = "empty_reward"
    INVALID_REWARD = "invalid_reward"
    EXECUTION = "execution"
    GRADER_EXIT = "grader_exit"
    GRADER_TIMEOUT = "grader_timeout"


class CapturedStream(BaseModel):
    text: str
    truncated: bool


class GraderProcess(BaseModel):
    """The grader process outcome and the bounded evidence from each stream."""

    exit_reason: Literal["exited", "timed_out"] | None = None
    exit_code: int | None = None
    stdout: CapturedStream | None = None
    stderr: CapturedStream | None = None


class RolloutGrade(BaseModel):
    """A grader's raw outputs. An empty scores list means no score was reported."""

    status: GradeStatus
    scores: list[float]
    verdict: GradeVerdict
    failure: GradeFailure | None = None
    message: str | None = None
    detail_json: str | None = None
    diagnostics_json: str | None = None
    duration_seconds: float | None = None
    process: GraderProcess | None = None


class RolloutMessage(BaseModel):
    """One chat message. Structured content and tool fields are in payload_json."""

    role: str
    text: str | None = None
    payload_json: str | None = None


class RolloutTurn(BaseModel):
    """A model call and its result, with half-open ranges in the conversation token stream."""

    prompt_start: int
    response_start: int
    response_end: int
    request_options_json: str | None = None
    response: RolloutMessage
    raw_text: str | None = None
    logprobs: list[float] | None = None
    stop_reason: str
    observations: list[RolloutMessage]
    grade: RolloutGrade | None = None
    task_grade: RolloutGrade | None = None


class RolloutConversation(BaseModel):
    """A conversation holds each served token once when consecutive prompts extend a prefix."""

    initial_messages: list[RolloutMessage]
    initial_request_options_json: str
    token_ids: list[int]
    turns: list[RolloutTurn]
    unanswered_prompt_token_ids: list[int] | None = None

    def turn_prompt(self, index: int) -> list[int]:
        turn = self.turns[index]
        return self.token_ids[turn.prompt_start : turn.response_start]

    def turn_response(self, index: int) -> list[int]:
        turn = self.turns[index]
        return self.token_ids[turn.response_start : turn.response_end]

    def turn_options(self, index: int) -> str:
        options = self.turns[index].request_options_json
        return self.initial_request_options_json if options is None else options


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


class RolloutTaskSource(BaseModel):
    dataset: str
    revision: str
    row: str
    importer_revision: str


class RolloutGroupGrader(BaseModel):
    name: str
    parameters_json: str


class RolloutRecord(BaseModel):
    """One physical rollout attempt and the evidence it produced."""

    schema_version: Literal[1] = 1
    attempt_id: str
    rollout_id: str
    run_id: str | None = None
    phase: RolloutPhase
    evaluation: str | None = None
    policy_step: int | None = None
    group_id: str
    repetition_index: int
    retry_index: int
    finished_at_ms: int
    task_id: str
    native_uid: str
    harness: str
    data_source: str | None = None
    task_digest: str | None = None
    task_source: RolloutTaskSource
    task_config_json: str
    sampling_json: str
    stop_reason: str
    conversations: list[RolloutConversation]
    task_grade: RolloutGrade | None = None
    harness_grade: RolloutGrade | None = None
    group_grader: RolloutGroupGrader | None = None
    group_grade: RolloutGrade | None = None
    failure: RolloutFailure | None = None
    artifacts: list[RolloutArtifact] = Field(default_factory=list)
    metrics: dict[str, float] = Field(default_factory=dict)

    @field_validator("metrics", mode="before")
    @classmethod
    def parquet_map(cls, value):
        return dict(value or {})


_ROLLOUT_SCHEMA = arrow_schema(RolloutRecord)


class RolloutLog:
    """Publish rollout records and their named artifacts in one FineStore commit."""

    def __init__(self, export_root: str):
        self._store = DataStore.open(run_records_root(export_root))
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
    export_root: str,
    *,
    attempt_id: str,
    group_id: str | None = None,
    phase: RolloutPhase | None = None,
    evaluation: str | None = None,
    policy_step: int | None = None,
) -> Iterator[RolloutRecord]:
    """Scan rollout records from one pinned FineStore view."""
    where: list[tuple[str, str, object]] = [("attempt_id", "==", attempt_id)]
    for column, value in (
        ("group_id", group_id),
        ("phase", phase),
        ("evaluation", evaluation),
        ("policy_step", policy_step),
    ):
        if value is not None:
            where.append((column, "==", value))
    view = ReadView(run_records_root(export_root))
    for row in view.iter_rows(ROLLOUTS_TABLE, where=where):
        yield RolloutRecord.model_validate(row)


def read_rollout(export_root: str, *, attempt_id: str, rollout_id: str) -> RolloutRecord | None:
    """Read one physical rollout within a run attempt by its stable key."""
    row = ReadView(run_records_root(export_root)).point(ROLLOUTS_TABLE, attempt_id=attempt_id, rollout_id=rollout_id)
    return None if row is None else RolloutRecord.model_validate(row)
