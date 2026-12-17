# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Rollout fates, flagged token traces and optimizer-update health in an RL run's records store.

The tables sit beside the metrics and rollout archive under ``<export_root>/run-records``.
Fates are keyed by ``(attempt_id, rollout_id)``, traces by the same key and update health
by ``(attempt_id, step)``. Readers return nothing for a run that wrote none of them.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from enum import StrEnum

import pyarrow as pa
from pydantic import BaseModel

from finestore.layout import OnConflict
from finestore.reader import ReadView
from finestore.rl.run_records import run_records_root
from finestore.schema import arrow_schema
from finestore.store import DataStore

ROLLOUT_FATES_TABLE = "rollout_fates"
TOKEN_TRACES_TABLE = "token_traces"
UPDATE_HEALTH_TABLE = "update_health"


class Fate(StrEnum):
    TRAINED = "trained"
    DROPPED = "dropped"
    NO_SIGNAL = "no_signal"


class FateReason(StrEnum):
    SANDBOX_ERROR = "sandbox_error"
    TOOL_ERROR = "tool_error"
    GRADER_ERROR = "grader_error"
    TIMEOUT = "timeout"
    STALE = "stale"
    FULLY_MASKED = "fully_masked"
    BELOW_MINIMUM_GROUP_SIZE = "below_minimum_group_size"
    DUPLICATE_UID = "duplicate_uid"
    DYNAMIC_SAMPLING = "dynamic_sampling"
    PROMPT_TOO_LONG = "prompt_too_long"
    CANCELLED = "cancelled"
    NONFINITE = "nonfinite"
    OTHER = "other"
    ALL_PASS = "all_pass"
    ALL_FAIL = "all_fail"
    ALL_EQUAL = "all_equal"


class TimeoutKind(StrEnum):
    MODEL_TURN = "model_turn"
    TOOL_TURN = "tool_turn"
    TOTAL_TURN = "total_turn"
    ATTEMPT = "attempt"
    SANDBOX_START = "sandbox_start"
    GRADER = "grader"


class NonfiniteField(StrEnum):
    """Token values in the order the update computes them, then the gradient."""

    BEHAVIOR_LOGPROB = "behavior_logprob"
    ADVANTAGE = "advantage"
    TRAINER_LOGPROB = "trainer_logprob"
    LOSS = "loss"
    GRAD = "grad"


class TraceFlag(StrEnum):
    NONFINITE = "nonfinite"
    OUTSIDE_CAP = "outside_cap"
    SAMPLE = "sample"


class RolloutScores(BaseModel):
    """A consumed rollout's learner-side summary over its finite loss tokens; null for rejected rollouts.

    The truncation and clip counts are also null for every rollout of an update rejected as nonfinite.
    """

    advantage: float | None = None
    logp_behavior_sum: float | None = None
    logp_trainer_sum: float | None = None
    log_ratio_mean: float | None = None
    log_ratio_abs_max: float | None = None
    log_ratio_abs_p99: float | None = None
    tis_cap: float | None = None
    tis_truncated_tokens: int | None = None
    band_masked_tokens: int | None = None
    clip_low: float | None = None
    clip_high: float | None = None
    clipped_low_tokens: int | None = None
    clipped_high_tokens: int | None = None
    nonfinite_tokens: int | None = None
    first_nonfinite_token: int | None = None
    first_nonfinite_field: NonfiniteField | None = None


class RolloutFateRow(RolloutScores):
    """One rollout's terminal outcome. Fields that only a consumed rollout has default to null."""

    attempt_id: str
    run_id: str
    execution_uid: str | None
    rollout_id: str
    prompt_uid: str
    task_id: str | None
    source: str | None
    family: str | None
    lease_policy_step: int
    consume_step: int | None = None
    lag: int | None = None
    response_policy_step_min: int | None = None
    response_policy_step_max: int | None = None
    fate: Fate
    fate_reason: FateReason | None
    stop_reason: str | None
    timeout_kind: TimeoutKind | None
    failure_category: str | None
    failure_exception_type: str | None
    failure_operation: str | None
    reward_raw: float | None = None
    reward_shaped: float | None = None
    group_size: int
    group_reward_min: float | None = None
    group_reward_max: float | None = None
    # Population standard deviation (ddof 0) of the group's baseline-eligible rewards.
    group_reward_std: float | None = None
    response_tokens: int
    loss_tokens: int | None = None
    masked_tokens: int | None = None
    turns: int | None = None
    loop_hits: list[str]


class TokenTraceRow(BaseModel):
    """Per-response-token values of one flagged rollout; trainer scores are null where the loss mask is zero."""

    attempt_id: str
    rollout_id: str
    consume_step: int
    flags: list[TraceFlag]
    token_ids: list[int]
    turn_index: list[int]
    behavior_logprob: list[float]
    trainer_logprob: list[float | None]
    advantage: list[float]
    loss_mask: list[float]
    nonfinite_field: list[NonfiniteField | None] | None


class NonfiniteCounts(BaseModel):
    """One update's nonfinite loss-token values per field, and parameter arrays with a nonfinite gradient norm."""

    behavior_logprob: int = 0
    advantage: int = 0
    trainer_logprob: int = 0
    loss: int = 0
    grad: int = 0


class UpdateHealthRow(BaseModel):
    """One optimizer step's loss, gradient and correction summary."""

    attempt_id: str
    step: int
    loss: float
    raw_grad_norm: float
    skipped: bool
    skip_reason: str | None
    grad_clip_threshold: float | None
    grad_clipped: bool
    tis_truncated_fraction: float | None
    clip_low_fraction: float | None
    clip_high_fraction: float | None
    entropy: float | None
    nonfinite: NonfiniteCounts
    trained_rollouts: int
    trained_loss_tokens: int


_TABLES: dict[str, tuple[type[BaseModel], tuple[str, ...]]] = {
    ROLLOUT_FATES_TABLE: (RolloutFateRow, ("attempt_id", "rollout_id")),
    TOKEN_TRACES_TABLE: (TokenTraceRow, ("attempt_id", "rollout_id")),
    UPDATE_HEALTH_TABLE: (UpdateHealthRow, ("attempt_id", "step")),
}
_TRACE_LIST_TYPES = {
    "token_ids": pa.int32(),
    "turn_index": pa.int32(),
    "behavior_logprob": pa.float32(),
    "trainer_logprob": pa.float32(),
    "advantage": pa.float32(),
    "loss_mask": pa.float32(),
}


def _schema(table: str) -> pa.Schema:
    schema = arrow_schema(_TABLES[table][0])
    if table != TOKEN_TRACES_TABLE:
        return schema
    for name, value_type in _TRACE_LIST_TYPES.items():
        schema = schema.set(schema.get_field_index(name), pa.field(name, pa.list_(value_type)))
    return schema


def register_diagnostic_tables(store: DataStore) -> None:
    """Register the three diagnostic tables with their primary keys."""
    for name, (_, key) in _TABLES.items():
        store.table(name, primary_key=key, schema=_schema(name), on_conflict=OnConflict.SUPERSEDE)


def write_run_diagnostics(
    store: DataStore,
    *,
    fates: Sequence[RolloutFateRow],
    traces: Sequence[TokenTraceRow],
    health: UpdateHealthRow,
) -> None:
    """Commit one step's fates, traces and update health together to a store with the tables registered."""
    with store.unbounded_transaction() as transaction:
        transaction.table(ROLLOUT_FATES_TABLE).extend(row.model_dump() for row in fates)
        # A trace holds only flat lists; a shallow dict skips copying its long token lists again.
        transaction.table(TOKEN_TRACES_TABLE).extend(dict(row) for row in traces)
        transaction.table(UPDATE_HEALTH_TABLE).extend([health.model_dump()])


def _rows(export_root: str, table: str, attempt_id: str, step: tuple[str, int] | None) -> Iterator[dict]:
    where: list[tuple[str, str, object]] = [("attempt_id", "==", attempt_id)]
    if step is not None:
        where.append((step[0], "==", step[1]))
    return ReadView(run_records_root(export_root)).iter_rows(table, where=where)


def read_rollout_fates(export_root: str, *, attempt_id: str, consume_step: int | None = None) -> list[RolloutFateRow]:
    """Read one attempt's fates, optionally only the rollouts one step consumed."""
    step = None if consume_step is None else ("consume_step", consume_step)
    return [RolloutFateRow.model_validate(row) for row in _rows(export_root, ROLLOUT_FATES_TABLE, attempt_id, step)]


def iter_token_traces(export_root: str, *, attempt_id: str, consume_step: int | None = None) -> Iterator[TokenTraceRow]:
    """Yield one attempt's flagged token traces, optionally only one step's."""
    step = None if consume_step is None else ("consume_step", consume_step)
    for row in _rows(export_root, TOKEN_TRACES_TABLE, attempt_id, step):
        yield TokenTraceRow.model_validate(row)


def read_update_health(export_root: str, *, attempt_id: str) -> list[UpdateHealthRow]:
    """Read one attempt's update health rows in step order."""
    rows = [UpdateHealthRow.model_validate(row) for row in _rows(export_root, UPDATE_HEALTH_TABLE, attempt_id, None)]
    return sorted(rows, key=lambda row: row.step)
