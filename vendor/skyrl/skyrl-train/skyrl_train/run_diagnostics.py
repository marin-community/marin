"""Build rollout fate, token trace and update health records from SkyRL batches and learner scores."""

from __future__ import annotations

import asyncio
import hashlib
import threading
from collections import defaultdict
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from functools import cached_property
from typing import NamedTuple

import numpy as np
from finestore.rl.run_diagnostics import (
    Fate,
    FateReason,
    NonfiniteCounts,
    NonfiniteField,
    RolloutFateRow,
    RolloutScores,
    TimeoutKind,
    TokenTraceRow,
    TraceFlag,
    UpdateHealthRow,
    register_diagnostic_tables,
    write_run_diagnostics,
)
from loguru import logger
from omegaconf import DictConfig
from rigging.task_errors import (
    AGENT_SETUP_TIMEOUT_ERROR,
    AGENT_TIMEOUT_ERROR,
    CONTEXT_LENGTH_EXCEEDED_ERROR,
    ENVIRONMENT_START_TIMEOUT_ERROR,
    REWARD_FILE_EMPTY_ERROR,
    REWARD_FILE_NOT_FOUND_ERROR,
    TRIAL_TIMEOUT_ERROR,
    VERIFIER_OUTPUT_PARSE_ERROR,
    VERIFIER_RUNTIME_ERROR,
    VERIFIER_TIMEOUT_ERROR,
)
from rolloutengine.models import TOTAL_TURN_TIMEOUT_STOP_REASON, RolloutOperation

from skyrl_train.config.objective_spec import CorrectionAction, TokenRule, off_policy_correction
from skyrl_train.config.rollout_validation import FAMILY_COLUMN
from skyrl_train.group_admission import AdmissionRejection
from skyrl_train.inference_engines.base import UNSTAMPED_POLICY_STEP
from skyrl_train.rollout_diagnostics import (
    CONSUMED_DISPOSITION,
    GroupDisposition,
    RowFailure,
    prompt_data_source,
    row_failure,
)
from skyrl_train.rollouts.buffer import RolloutGroup, RowFacts
from skyrl_train.utils.tracking import RecordsTarget

# Each of the nonfinite and outside-cap flags traces at most this many rollouts per step.
TRACE_CAP = 32
SAMPLE_PERCENT = 1
LOOP_FAMILY_DETECTOR = "loop_family"

_REJECTION_REASONS = {
    # Dynamic sampling discards a group without an admission rejection.
    None: FateReason.DYNAMIC_SAMPLING,
    AdmissionRejection.STALE: FateReason.STALE,
    AdmissionRejection.FULLY_MASKED: FateReason.FULLY_MASKED,
    AdmissionRejection.BELOW_MINIMUM_GROUP_SIZE: FateReason.BELOW_MINIMUM_GROUP_SIZE,
    AdmissionRejection.DUPLICATE_UID: FateReason.DUPLICATE_UID,
}
_EXCEPTION_REASONS = {
    CONTEXT_LENGTH_EXCEEDED_ERROR: FateReason.PROMPT_TOO_LONG,
    asyncio.CancelledError.__name__: FateReason.CANCELLED,
    VERIFIER_RUNTIME_ERROR: FateReason.GRADER_ERROR,
    VERIFIER_OUTPUT_PARSE_ERROR: FateReason.GRADER_ERROR,
    REWARD_FILE_EMPTY_ERROR: FateReason.GRADER_ERROR,
    REWARD_FILE_NOT_FOUND_ERROR: FateReason.GRADER_ERROR,
}
_OPERATION_REASONS = {
    RolloutOperation.GRADE: FateReason.GRADER_ERROR,
    RolloutOperation.ADVANCE: FateReason.TOOL_ERROR,
    RolloutOperation.START: FateReason.SANDBOX_ERROR,
    RolloutOperation.PREPARE: FateReason.SANDBOX_ERROR,
}
_TIMEOUT_KINDS = {
    AGENT_SETUP_TIMEOUT_ERROR: TimeoutKind.SANDBOX_START,
    TRIAL_TIMEOUT_ERROR: TimeoutKind.ATTEMPT,
    ENVIRONMENT_START_TIMEOUT_ERROR: TimeoutKind.SANDBOX_START,
    VERIFIER_TIMEOUT_ERROR: TimeoutKind.GRADER,
}
_AGENT_TIMEOUT_KINDS = {RolloutOperation.MODEL: TimeoutKind.MODEL_TURN, RolloutOperation.ADVANCE: TimeoutKind.TOOL_TURN}
_TOKEN_FIELDS = tuple(field for field in NonfiniteField if field is not NonfiniteField.GRAD)


def timeout_kind(failure: RowFailure | None, stop_reason: str | None) -> TimeoutKind | None:
    if stop_reason == TOTAL_TURN_TIMEOUT_STOP_REASON:
        return TimeoutKind.TOTAL_TURN
    if failure is None:
        return None
    if failure.exception_type == AGENT_TIMEOUT_ERROR:
        return _AGENT_TIMEOUT_KINDS.get(failure.operation)
    return _TIMEOUT_KINDS.get(failure.exception_type)


def failure_reason(failure: RowFailure | None, stop_reason: str | None) -> FateReason | None:
    """Return why a failed rollout carries no loss, or None when it did not fail."""
    if timeout_kind(failure, stop_reason) is not None:
        return FateReason.TIMEOUT
    if failure is None:
        return None
    if failure.exception_type in _EXCEPTION_REASONS:
        return _EXCEPTION_REASONS[failure.exception_type]
    return _OPERATION_REASONS.get(failure.operation, FateReason.OTHER)


def rollout_fate(
    *, has_loss_tokens: bool, failure: FateReason | None, rejection: FateReason | None
) -> tuple[Fate, FateReason | None]:
    """Prefer a masked rollout's own failure, then its group's rejection; the learner decides the rest."""
    if not has_loss_tokens and failure is not None:
        return Fate.DROPPED, failure
    if rejection is not None:
        return Fate.DROPPED, rejection
    if not has_loss_tokens:
        return Fate.DROPPED, FateReason.FULLY_MASKED
    return Fate.TRAINED, None


def no_signal_reason(facts: RowFacts) -> FateReason:
    """Name a group's verdicts over its baseline-eligible rollouts, for when all its advantages are zero."""
    passes = np.asarray(facts.passes)[~facts.exclude_from_baseline]
    if passes.size and passes.all():
        return FateReason.ALL_PASS
    return FateReason.ALL_FAIL if not passes.any() else FateReason.ALL_EQUAL


def _fate_row(run: RecordsTarget, failure: RowFailure | None, stop_reason: str | None, **fields) -> RolloutFateRow:
    return RolloutFateRow(
        attempt_id=run.attempt_id,
        run_id=run.run_id,
        execution_uid=run.execution_uid,
        stop_reason=stop_reason,
        timeout_kind=timeout_kind(failure, stop_reason),
        failure_category=failure.category if failure else None,
        failure_exception_type=failure.exception_type if failure else None,
        failure_operation=failure.operation if failure else None,
        **fields,
    )


class ConsumedFates(NamedTuple):
    """An admitted batch's fates in training-row order, and the reason each row has if its group has no signal."""

    rows: tuple[RolloutFateRow, ...]
    no_signal_reasons: tuple[FateReason, ...]


def consumed_fates(
    groups: Sequence[RolloutGroup], facts: Sequence[RowFacts], *, run: RecordsTarget, consume_step: int
) -> ConsumedFates:
    """Return one row per rollout of an admitted batch, without learner fields."""
    rows, reasons = [], []
    for group, group_facts in zip(groups, facts, strict=True):
        batch = group.trajectory_batch
        rollout_ids = batch.get("rollout_ids")
        if rollout_ids is None or None in rollout_ids:
            raise ValueError(f"Rollout fates require archived rollout IDs in group {group.uid}")
        steps = batch.get("rollout_policy_steps")
        spans = batch.get("response_turn_spans")
        eligible = np.asarray(group_facts.rewards.optimization)[~group_facts.exclude_from_baseline]
        reasons.extend([no_signal_reason(group_facts)] * len(rollout_ids))
        for index, rollout_id in enumerate(rollout_ids):
            stop_reason = group_facts.stop_reasons[index] if group_facts.stop_reasons is not None else None
            failure = row_failure(batch, index)
            loss_tokens = int(group_facts.loss_tokens[index])
            response_tokens = int(group_facts.response_len[index])
            fate, reason = rollout_fate(
                has_loss_tokens=loss_tokens > 0, failure=failure_reason(failure, stop_reason), rejection=None
            )
            stamped = None if steps is None else np.asarray(steps[index])
            stamped = None if stamped is None else stamped[stamped != UNSTAMPED_POLICY_STEP]
            rows.append(
                _fate_row(
                    run,
                    failure,
                    stop_reason,
                    rollout_id=rollout_id,
                    prompt_uid=group.uid,
                    task_id=batch["task_ids"][index] if batch.get("task_ids") is not None else None,
                    source=prompt_data_source(group.prompt),
                    family=group.prompt.get(FAMILY_COLUMN),
                    lease_policy_step=group.policy_step,
                    consume_step=consume_step,
                    lag=consume_step - group.policy_step,
                    response_policy_step_min=int(stamped.min()) if stamped is not None and stamped.size else None,
                    response_policy_step_max=int(stamped.max()) if stamped is not None and stamped.size else None,
                    fate=fate,
                    fate_reason=reason,
                    reward_raw=float(group_facts.rewards.outcome[index]),
                    reward_shaped=float(group_facts.rewards.optimization[index]),
                    group_size=len(rollout_ids),
                    group_reward_min=float(eligible.min()) if eligible.size else None,
                    group_reward_max=float(eligible.max()) if eligible.size else None,
                    group_reward_std=float(eligible.std()) if eligible.size else None,
                    response_tokens=response_tokens,
                    loss_tokens=loss_tokens,
                    masked_tokens=response_tokens - loss_tokens,
                    turns=len(spans[index]) if spans is not None else None,
                    loop_hits=[LOOP_FAMILY_DETECTOR] if group_facts.loop_family_hits[index] else [],
                )
            )
    return ConsumedFates(tuple(rows), tuple(reasons))


def rejected_fates(dispositions: Sequence[GroupDisposition], *, run: RecordsTarget) -> list[RolloutFateRow]:
    """Return one row per summarized rollout of each group the buffer did not consume."""
    rows = []
    for disposition in dispositions:
        if disposition.disposition == CONSUMED_DISPOSITION:
            continue
        rejection = _REJECTION_REASONS.get(disposition.primary_rejection, FateReason.OTHER)
        for summary in disposition.trajectories:
            if summary.rollout_id is None:
                raise ValueError(f"Rollout fates require archived rollout IDs in group {disposition.uid}")
            failure = None
            if summary.exception_type is not None:
                failure = RowFailure(summary.exception_type, summary.failure_category, summary.failure_operation)
            fate, reason = rollout_fate(
                has_loss_tokens=summary.has_loss_tokens,
                failure=failure_reason(failure, summary.stop_reason),
                rejection=rejection,
            )
            rows.append(
                _fate_row(
                    run,
                    failure,
                    summary.stop_reason,
                    rollout_id=summary.rollout_id,
                    prompt_uid=disposition.uid,
                    task_id=summary.task_id,
                    source=summary.source,
                    family=disposition.family,
                    lease_policy_step=disposition.policy_step,
                    fate=fate,
                    fate_reason=reason,
                    group_size=disposition.trajectory_count,
                    response_tokens=summary.response_tokens,
                    loop_hits=[],
                )
            )
    return rows


@dataclass(frozen=True)
class RatioBounds:
    """The truncation cap and PPO clip range an update applies, in ratio space."""

    tis_cap: float | None
    clip_low: float
    clip_high: float

    @classmethod
    def from_algorithm(cls, algorithm: DictConfig) -> RatioBounds:
        rules = off_policy_correction(algorithm).rules
        truncate = (
            rule.high for rule in rules if isinstance(rule, TokenRule) and rule.action is CorrectionAction.TRUNCATE
        )
        return cls(next(truncate, None), 1 - algorithm.eps_clip_low, 1 + algorithm.eps_clip_high)


class TokenDecisions(NamedTuple):
    """Which loss tokens an update's off-policy correction truncated or masked and its PPO bounds clipped."""

    truncated: np.ndarray
    masked: np.ndarray
    clipped_low: np.ndarray
    clipped_high: np.ndarray


@dataclass(frozen=True)
class ScoredRollout:
    """One response's token channels with the learner's outputs for its positive loss-mask tokens.

    ``nonfinite_loss`` is None when every loss term was finite. ``decisions`` is None for an update rejected before
    its correction and clipping decisions were computed.
    """

    group: str
    token_ids: np.ndarray
    loss_mask: np.ndarray
    behavior_logprobs: np.ndarray
    advantages: np.ndarray
    trainer_logprobs: np.ndarray
    nonfinite_loss: np.ndarray | None
    decisions: TokenDecisions | None
    turn_spans: Sequence[tuple[int, int]]

    @property
    def scored(self) -> np.ndarray:
        return self.loss_mask > 0

    @cached_property
    def nonfinite_fields(self) -> np.ndarray:
        """Return [field, loss token] flags in NonfiniteField order, excluding the gradient."""
        valid = self.scored
        loss = np.zeros(len(self.trainer_logprobs), bool) if self.nonfinite_loss is None else self.nonfinite_loss
        return np.stack(
            (
                ~np.isfinite(self.behavior_logprobs[valid]),
                ~np.isfinite(self.advantages[valid]),
                ~np.isfinite(self.trainer_logprobs),
                loss,
            )
        )

    @property
    def silent(self) -> bool:
        """Whether every finite advantage on its loss tokens is zero."""
        advantages = self.advantages[self.scored]
        return not np.any(advantages[np.isfinite(advantages)])

    def learner_fate(self, *, silent_group: bool, rejected: bool) -> Fate:
        """Return what an update made of this rollout's loss tokens: its own faults first, then its group's."""
        if not self.trainer_logprobs.size or self.nonfinite_fields.any():
            return Fate.DROPPED
        if silent_group:
            return Fate.NO_SIGNAL
        return Fate.DROPPED if rejected else Fate.TRAINED


def rollout_scores(rollout: ScoredRollout, bounds: RatioBounds) -> RolloutScores:
    """Summarize unclipped trainer-minus-behavior log ratios, decisions and nonfinite tokens of one rollout."""
    bad = rollout.nonfinite_fields
    tokens = bad.any(axis=0)
    finite = ~tokens
    valid = rollout.scored
    behavior = rollout.behavior_logprobs[valid][finite].astype(np.float64)
    trainer = rollout.trainer_logprobs[finite].astype(np.float64)
    advantages = rollout.advantages[valid][finite]
    first = int(np.argmax(tokens)) if tokens.any() else None
    decisions = rollout.decisions
    counts = [None] * 4 if decisions is None else [int(np.count_nonzero(mask)) for mask in decisions]
    log_ratio = trainer - behavior
    return RolloutScores(
        advantage=float(advantages.mean()) if advantages.size else None,
        logp_behavior_sum=float(behavior.sum()),
        logp_trainer_sum=float(trainer.sum()),
        log_ratio_mean=float(log_ratio.mean()) if log_ratio.size else None,
        log_ratio_abs_max=float(np.abs(log_ratio).max()) if log_ratio.size else None,
        log_ratio_abs_p99=float(np.percentile(np.abs(log_ratio), 99)) if log_ratio.size else None,
        tis_truncated_tokens=counts[0],
        band_masked_tokens=counts[1],
        clipped_low_tokens=counts[2],
        clipped_high_tokens=counts[3],
        nonfinite_tokens=int(tokens.sum()),
        first_nonfinite_token=None if first is None else int(np.flatnonzero(valid)[first]),
        first_nonfinite_field=None if first is None else _TOKEN_FIELDS[int(np.argmax(bad[:, first]))],
        **asdict(bounds),
    )


def _sampled(rollout_id: str) -> bool:
    return int.from_bytes(hashlib.sha256(rollout_id.encode()).digest()[:8], "big") % 100 < SAMPLE_PERCENT


def _corrected(row: RolloutFateRow) -> int:
    return (row.tis_truncated_tokens or 0) + (row.band_masked_tokens or 0)


def trace_flags(rows: Sequence[RolloutFateRow]) -> dict[str, list[TraceFlag]]:
    """Select one step's rollouts for token traces: two capped flags and a deterministic sample."""
    flags: dict[str, list[TraceFlag]] = defaultdict(list)
    nonfinite = sorted((row for row in rows if row.nonfinite_tokens), key=lambda row: row.first_nonfinite_token)
    for row in nonfinite[:TRACE_CAP]:
        flags[row.rollout_id].append(TraceFlag.NONFINITE)
    for row in sorted((row for row in rows if _corrected(row)), key=_corrected, reverse=True)[:TRACE_CAP]:
        flags[row.rollout_id].append(TraceFlag.OUTSIDE_CAP)
    for row in rows:
        if row.loss_tokens and _sampled(row.rollout_id):
            flags[row.rollout_id].append(TraceFlag.SAMPLE)
    return dict(flags)


def token_trace(row: RolloutFateRow, rollout: ScoredRollout, flags: list[TraceFlag]) -> TokenTraceRow:
    valid = rollout.scored
    trainer = np.full(len(valid), None, object)
    trainer[valid] = rollout.trainer_logprobs.tolist()
    turn_index = np.zeros(len(valid), np.int32)
    for start, _ in rollout.turn_spans[1:]:
        turn_index[start:] += 1
    nonfinite = None
    if row.nonfinite_tokens:
        bad = rollout.nonfinite_fields
        tokens = bad.any(axis=0)
        nonfinite = np.full(len(valid), None, object)
        nonfinite[np.flatnonzero(valid)[tokens]] = [_TOKEN_FIELDS[index] for index in np.argmax(bad[:, tokens], axis=0)]
        nonfinite = nonfinite.tolist()
    return TokenTraceRow(
        attempt_id=row.attempt_id,
        rollout_id=row.rollout_id,
        consume_step=row.consume_step,
        flags=flags,
        token_ids=rollout.token_ids.tolist(),
        turn_index=turn_index.tolist(),
        behavior_logprob=rollout.behavior_logprobs.tolist(),
        trainer_logprob=trainer.tolist(),
        advantage=rollout.advantages.tolist(),
        loss_mask=rollout.loss_mask.tolist(),
        nonfinite_field=nonfinite,
    )


StepRecords = tuple[list[RolloutFateRow], list[TokenTraceRow], UpdateHealthRow]


class UpdateTotals(NamedTuple):
    """An update's scalar learner outputs."""

    step: int
    loss: float
    grad_norm: float
    entropy: float
    nonfinite_grad: int
    grad_clip_threshold: float | None
    rejected: bool


def step_records(
    consumed: ConsumedFates | None,
    rejected: Sequence[RolloutFateRow],
    rollouts: Sequence[ScoredRollout],
    *,
    run: RecordsTarget,
    bounds: RatioBounds,
    totals: UpdateTotals,
) -> StepRecords:
    """Decide one update's consumed fates, select their token traces and summarize the update's health.

    A rollout with a nonfinite token is dropped as nonfinite. Otherwise a rollout whose group has only zero
    advantages has no signal, and every other rollout of a rejected update is dropped as nonfinite. Without consumed
    fates the step still records its health.
    """
    silent: dict[str, bool] = {}
    for rollout in rollouts:
        silent[rollout.group] = silent.get(rollout.group, True) and rollout.silent
    outcomes = [
        rollout.learner_fate(silent_group=silent[rollout.group], rejected=totals.rejected) for rollout in rollouts
    ]
    rows = list(rejected)
    traces = []
    if consumed is not None:
        if len(consumed.rows) != len(rollouts):
            raise ValueError(
                f"Expected one scored rollout per consumed fate, got {len(rollouts)} for {len(consumed.rows)}"
            )
        scored = []
        for fate, reason, rollout, outcome in zip(
            consumed.rows, consumed.no_signal_reasons, rollouts, outcomes, strict=True
        ):
            update = rollout_scores(rollout, bounds).model_dump()
            if fate.fate is Fate.TRAINED and outcome is not Fate.TRAINED:
                update |= {
                    "fate": outcome,
                    "fate_reason": reason if outcome is Fate.NO_SIGNAL else FateReason.NONFINITE,
                }
            scored.append(RolloutFateRow.model_validate(fate.model_dump() | update))
        flags = trace_flags(scored)
        traces = [
            token_trace(row, rollout, flags[row.rollout_id])
            for row, rollout in zip(scored, rollouts, strict=True)
            if row.rollout_id in flags
        ]
        rows += scored
    return rows, traces, _update_health(rollouts, outcomes, run=run, totals=totals)


def _update_health(
    rollouts: Sequence[ScoredRollout], outcomes: Sequence[Fate], *, run: RecordsTarget, totals: UpdateTotals
) -> UpdateHealthRow:
    tokens = sum(len(rollout.trainer_logprobs) for rollout in rollouts)
    trained = [rollout for rollout, outcome in zip(rollouts, outcomes, strict=True) if outcome is Fate.TRAINED]
    decisions = [rollout.decisions for rollout in rollouts]

    def fraction(name: str) -> float | None:
        if not tokens or any(decision is None for decision in decisions):
            return None
        return sum(int(np.count_nonzero(getattr(decision, name))) for decision in decisions if decision) / tokens

    counts = np.sum([rollout.nonfinite_fields.sum(axis=1) for rollout in rollouts], axis=0, dtype=np.int64)
    threshold = totals.grad_clip_threshold
    return UpdateHealthRow(
        attempt_id=run.attempt_id,
        step=totals.step,
        loss=totals.loss,
        raw_grad_norm=totals.grad_norm,
        skipped=False,
        skip_reason=None,
        grad_clip_threshold=threshold,
        grad_clipped=threshold is not None and totals.grad_norm > threshold,
        tis_truncated_fraction=fraction("truncated"),
        clip_low_fraction=fraction("clipped_low"),
        clip_high_fraction=fraction("clipped_high"),
        entropy=totals.entropy,
        nonfinite=NonfiniteCounts(
            **dict(zip(_TOKEN_FIELDS, map(int, counts), strict=True)), grad=totals.nonfinite_grad
        ),
        trained_rollouts=len(trained),
        trained_loss_tokens=sum(len(rollout.trainer_logprobs) for rollout in trained),
    )


@contextmanager
def best_effort(what: str, step: int) -> Iterator[None]:
    """Log a warning instead of failing the training step when diagnostics cannot be recorded."""
    try:
        yield
    except Exception:
        logger.opt(exception=True).warning("Run diagnostics: {} failed at step {}", what, step)


class DiagnosticsWriter:
    """Build and commit run diagnostics on a background thread, so recording never delays a training step.

    At most one write is in flight. A step whose records arrive while the previous write still runs is skipped
    with a warning. The thread is a daemon: a hung write cannot keep the process alive.
    """

    def __init__(self, run: RecordsTarget) -> None:
        register_diagnostic_tables(run.store)
        self.run = run
        self._thread: threading.Thread | None = None

    def submit(self, step: int, build: Callable[[], StepRecords]) -> bool:
        """Start building and writing one step's records; return False when the previous write still runs."""
        if self._thread is not None and self._thread.is_alive():
            logger.warning("Run diagnostics: skipped step {} because the previous write is still running", step)
            return False
        self._thread = threading.Thread(target=self._write, args=(step, build), name="run-diagnostics", daemon=True)
        self._thread.start()
        return True

    def _write(self, step: int, build: Callable[[], StepRecords]) -> None:
        with best_effort("recording", step):
            fates, traces, health = build()
            write_run_diagnostics(self.run.store, fates=fates, traces=traces, health=health)

    def wait(self, timeout: float) -> bool:
        """Wait up to ``timeout`` seconds for the write in flight; return whether none is still running."""
        if self._thread is not None:
            self._thread.join(timeout)
        return self._thread is None or not self._thread.is_alive()
