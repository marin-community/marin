# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Versioned records of completed task rollouts in a native RL run."""

from collections.abc import Iterator, Sequence
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from finestore.layout import OnConflict
from finestore.reader import ReadView
from finestore.rl.run_records import run_records_root
from finestore.schema import arrow_schema
from finestore.store import DataStore

ROLLOUTS_TABLE = "rollouts"
ROLLOUTS_KEY = ("attempt_id", "rollout_id")


class RolloutGrade(BaseModel):
    """The result of one grader, including its bounded process output."""

    stage: str
    outcome: str
    score: float | None
    score_min: float
    score_max: float
    passed: bool | None
    failure: str | None
    reason_code: str | None
    reason: str | None
    detail_json: str | None
    diagnostics_json: str | None
    duration: float | None
    exit_reason: str | None
    exit_code: int | None
    stdout: str | None
    stderr: str | None
    stdout_truncated: bool | None
    stderr_truncated: bool | None


class RolloutArray(BaseModel):
    """A numeric array in contiguous C order, with its original dtype and shape."""

    dtype: str
    shape: list[int]
    data: bytes


class RolloutArrayRef(BaseModel):
    """A named array pointing to the byte payload on the enclosing rollout."""

    name: str
    index: int


class RolloutTurn(BaseModel):
    response_end: int
    stop_reason: str
    prompt_prefix_length: int | None = None
    prompt_token_ids: list[int] | None
    response_token_ids: list[int] | None
    logprobs: list[float] | None
    request_options_json: str | None
    message_json: str | None
    text: str | None
    transition_json: str | None
    metadata_json: str | None
    arrays: list[RolloutArrayRef]
    grades: list[RolloutGrade]


class RolloutConversation(BaseModel):
    messages_json: str | None
    initial_options_json: str | None
    prompt_token_ids: list[int] | None
    response_token_ids: list[int] | None
    loss_mask: list[int] | None
    logprobs: list[float] | None
    turns: list[RolloutTurn]

    def turn_prompt(self, index: int) -> list[int] | None:
        """Recover the exact served prompt, including tokens added by the harness."""
        turn = self.turns[index]
        if turn.prompt_prefix_length is None:
            return turn.prompt_token_ids
        assert self.prompt_token_ids is not None and self.response_token_ids is not None
        return (self.prompt_token_ids + self.response_token_ids)[: turn.prompt_prefix_length]


class RolloutFailure(BaseModel):
    exception_type: str
    category: str
    cause_type: str | None
    operation: str | None
    provider_status_code: int | None
    retry_disposition: str
    diagnostics_json: str | None


class RolloutOutput(BaseModel):
    path: str
    data: bytes


class RolloutTrainingRow(BaseModel):
    """One optimizer input row derived from the rollout, before batch assembly."""

    group_row: int
    prompt_token_ids: list[int] | None
    response_token_ids: list[int] | None
    loss_mask: list[int] | None
    reward: float | None
    token_rewards: list[float] | None
    fields_json: str
    arrays: list[RolloutArrayRef]


class RolloutRecord(BaseModel):
    """The experiment and optimizer evidence from one physical attempt."""

    model_config = ConfigDict(ser_json_bytes="base64", val_json_bytes="base64")

    schema_version: Literal[1] = 1
    attempt_id: str
    rollout_id: str
    run_id: str | None
    phase: str
    evaluation: str | None
    policy_step: int | None
    group_id: str
    repetition_index: int
    retry_index: int
    finished_at_ms: int
    task_id: str
    harness: str
    data_source: str | None
    source_dataset: str
    source_revision: str
    source_row: str
    task_digest: str | None
    native_uid: str
    task_metadata_json: str
    task_config_json: str | None
    sampling_json: str
    group_grader_json: str | None
    stop_reason: str
    conversations: list[RolloutConversation]
    grades: list[RolloutGrade]
    failure: RolloutFailure | None
    outputs: list[RolloutOutput]
    metrics_json: str | None
    training_rows: list[RolloutTrainingRow] = Field(default_factory=list)
    group_metrics_json: str | None = None
    arrays: list[RolloutArray] = Field(default_factory=list)


_ROLLOUT_SCHEMA = arrow_schema(RolloutRecord)


class RolloutSummary(BaseModel):
    rollout_id: str
    phase: str
    policy_step: int | None
    group_id: str
    repetition_index: int
    retry_index: int
    task_id: str
    stop_reason: str


class RolloutLog:
    """One FineStore writer for a rollout worker's lifetime."""

    def __init__(self, export_root: str):
        self._store = DataStore.open(run_records_root(export_root))
        self._table = self._store.table(
            ROLLOUTS_TABLE,
            primary_key=ROLLOUTS_KEY,
            schema=_ROLLOUT_SCHEMA,
            on_conflict=OnConflict.SUPERSEDE,
        )

    def write(self, records: Sequence[RolloutRecord]) -> None:
        """Publish completed attempts before exposing their group to the trainer."""
        if records:
            self._table.extend(record.model_dump() for record in records)
            self._store.flush()

    def close(self) -> None:
        self._store.close()


def iter_rollout_summaries(export_root: str, *, attempt_id: str, phase: str | None = None) -> Iterator[RolloutSummary]:
    """Scan identity and status columns without loading transcripts or numeric arrays."""
    view = ReadView(run_records_root(export_root))
    where: list[tuple[str, str, object]] = [("attempt_id", "==", attempt_id)]
    if phase is not None:
        where.append(("phase", "==", phase))
    for row in view.iter_rows(ROLLOUTS_TABLE, columns=tuple(RolloutSummary.model_fields), where=where):
        yield RolloutSummary.model_validate(row)


def iter_rollouts(
    export_root: str,
    *,
    attempt_id: str | None = None,
    group_id: str | None = None,
    phase: str | None = None,
    evaluation: str | None = None,
    policy_step: int | None = None,
) -> Iterator[RolloutRecord]:
    """Scan complete rollout records with optional filters from a pinned FineStore view."""
    where: list[tuple[str, str, object]] = []
    for column, value in (
        ("attempt_id", attempt_id),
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
