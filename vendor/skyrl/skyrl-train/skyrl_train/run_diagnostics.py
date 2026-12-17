"""Build rollout fate, token trace and update health records from SkyRL batches and learner scores."""

from __future__ import annotations

import hashlib
import math
from collections import defaultdict, deque
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import cached_property
from typing import NamedTuple

import numpy as np
from finestore.rl.run_diagnostics import (
    Fate,
    FateReason,
    NonfiniteCounts,
    NonfiniteField,
    RolloutFateRow,
    TimeoutKind,
    TokenTraceRow,
    TraceFlag,
    UpdateHealthRow,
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
    ErrorIdentity,
)
from rolloutengine.models import TOTAL_TURN_TIMEOUT_STOP_REASON, RolloutOperation

from skyrl_train.config.objective_spec import CorrectionAction, TokenRule, off_policy_correction
from skyrl_train.config.rollout_validation import FAMILY_COLUMN
from skyrl_train.group_admission import AdmissionRejection
from skyrl_train.inference_engines.base import UNSTAMPED_POLICY_STEP
from skyrl_train.rollout_diagnostics import (
    CONSUMED_DISPOSITION,
    GroupDisposition,
    TrajectorySummary,
    prompt_data_source,
    row_failure,
)
from skyrl_train.rollouts.buffer import RolloutGroup, RowFacts
from skyrl_train.utils.advantage_estimators import has_no_reward_variance
from skyrl_train.utils.tracking import RecordsTarget

TOP_RATIO_TRACES = 8
OUTSIDE_CAP_TRACES = 32
SAMPLE_PERCENT = 1
GRAD_NORM_WINDOW = 32
GRAD_NORM_MIN_HISTORY = 8
# Scales the median absolute deviation to a normal standard deviation.
MAD_TO_STD = 1.4826
LOOP_FAMILY_DETECTOR = "loop_family"

_REJECTION_REASONS = {
    AdmissionRejection.STALE: FateReason.STALE,
    AdmissionRejection.FULLY_MASKED: FateReason.FULLY_MASKED,
    AdmissionRejection.BELOW_MINIMUM_GROUP_SIZE: FateReason.BELOW_MIN_GROUP,
    AdmissionRejection.DUPLICATE_UID: FateReason.DUPLICATE,
}
_EXCEPTION_REASONS = {
    CONTEXT_LENGTH_EXCEEDED_ERROR: FateReason.PROMPT_TOO_LONG,
    "CancelledError": FateReason.CANCELLED,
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
    AGENT_SETUP_TIMEOUT_ERROR: TimeoutKind.TOOL_TURN,
    TRIAL_TIMEOUT_ERROR: TimeoutKind.ATTEMPT,
    ENVIRONMENT_START_TIMEOUT_ERROR: TimeoutKind.SANDBOX_START,
    VERIFIER_TIMEOUT_ERROR: TimeoutKind.GRADER,
}
_AGENT_TIMEOUT_KINDS = {RolloutOperation.MODEL: TimeoutKind.MODEL_TURN, RolloutOperation.ADVANCE: TimeoutKind.TOOL_TURN}


@dataclass(frozen=True)
class Failure:
    """The parts of a rollout's failure identity that decide its fate."""

    exception_type: str
    category: str | None
    operation: str | None

    @classmethod
    def from_row(cls, exception_type: str | None, identity: ErrorIdentity | None) -> Failure | None:
        if exception_type is None:
            return None
        if identity is None:
            return cls(exception_type, None, None)
        return cls(exception_type, identity.category.value, identity.operation)

    @classmethod
    def from_summary(cls, summary: TrajectorySummary) -> Failure | None:
        if summary.exception_type is None:
            return None
        return cls(summary.exception_type, summary.failure_category, summary.failure_operation)


def timeout_kind(failure: Failure | None, stop_reason: str | None) -> TimeoutKind | None:
    if stop_reason == TOTAL_TURN_TIMEOUT_STOP_REASON:
        return TimeoutKind.TOTAL_TURN
    if failure is None:
        return None
    if failure.exception_type == AGENT_TIMEOUT_ERROR:
        return _AGENT_TIMEOUT_KINDS.get(failure.operation)
    return _TIMEOUT_KINDS.get(failure.exception_type)


def failure_reason(failure: Failure | None, stop_reason: str | None) -> FateReason | None:
    """Return why a failed rollout carries no loss, or None when it did not fail."""
    if timeout_kind(failure, stop_reason) is not None:
        return FateReason.TIMEOUT
    if failure is None:
        return None
    if failure.exception_type in _EXCEPTION_REASONS:
        return _EXCEPTION_REASONS[failure.exception_type]
    return _OPERATION_REASONS.get(failure.operation, FateReason.OTHER)


def rollout_fate(
    *, has_loss_tokens: bool, failure: FateReason | None, rejection: FateReason | None, no_signal: FateReason | None
) -> tuple[Fate, FateReason | None]:
    """Prefer a masked rollout's own failure, then its group's rejection, then the group's reward signal."""
    if not has_loss_tokens and failure is not None:
        return Fate.DROPPED, failure
    if rejection is not None:
        return Fate.DROPPED, rejection
    if not has_loss_tokens:
        return Fate.DROPPED, FateReason.FULLY_MASKED
    if no_signal is not None:
        return Fate.NO_SIGNAL, no_signal
    return Fate.TRAINED, None


def no_signal_reason(facts: RowFacts) -> FateReason | None:
    """Name a group whose baseline-eligible rewards are equal, which gives every RLOO advantage zero."""
    eligible = ~facts.exclude_from_baseline
    if not has_no_reward_variance(np.asarray(facts.rewards.optimization)[eligible]):
        return None
    passes = np.asarray(facts.passes)[eligible]
    if passes.all():
        return FateReason.ALL_PASS
    return FateReason.ALL_FAIL if not passes.any() else FateReason.ALL_EQUAL


def consumed_fates(
    groups: Sequence[RolloutGroup], facts: Sequence[RowFacts], *, run: RecordsTarget, consume_step: int
) -> tuple[RolloutFateRow, ...]:
    """Return one row per rollout of an admitted batch, in training-row order and without learner fields."""
    rows = []
    for group, group_facts in zip(groups, facts, strict=True):
        batch = group.trajectory_batch
        rollout_ids = batch.get("rollout_ids")
        if rollout_ids is None or None in rollout_ids:
            raise ValueError(f"Rollout fates require archived rollout IDs in group {group.uid}")
        steps = batch.get("rollout_policy_steps")
        spans = batch.get("response_turn_spans")
        eligible = np.asarray(group_facts.rewards.optimization)[~group_facts.exclude_from_baseline]
        no_signal = no_signal_reason(group_facts)
        for index, rollout_id in enumerate(rollout_ids):
            stop_reason = group_facts.stop_reasons[index] if group_facts.stop_reasons is not None else None
            failure = Failure.from_row(*row_failure(batch, index))
            loss_tokens = int(group_facts.loss_tokens[index])
            response_tokens = int(group_facts.response_len[index])
            fate, reason = rollout_fate(
                has_loss_tokens=loss_tokens > 0,
                failure=failure_reason(failure, stop_reason),
                rejection=None,
                no_signal=no_signal,
            )
            stamped = None if steps is None else np.asarray(steps[index])
            stamped = None if stamped is None else stamped[stamped != UNSTAMPED_POLICY_STEP]
            rows.append(
                RolloutFateRow(
                    attempt_id=run.attempt_id,
                    run_id=run.run_id,
                    execution_uid=run.execution_uid,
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
                    stop_reason=stop_reason,
                    timeout_kind=timeout_kind(failure, stop_reason),
                    failure_category=failure.category if failure else None,
                    failure_exception_type=failure.exception_type if failure else None,
                    failure_operation=failure.operation if failure else None,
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
    return tuple(rows)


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
            failure = Failure.from_summary(summary)
            fate, reason = rollout_fate(
                has_loss_tokens=summary.has_loss_tokens,
                failure=failure_reason(failure, summary.stop_reason),
                rejection=rejection,
                no_signal=None,
            )
            rows.append(
                RolloutFateRow(
                    attempt_id=run.attempt_id,
                    run_id=run.run_id,
                    execution_uid=run.execution_uid,
                    rollout_id=summary.rollout_id,
                    prompt_uid=disposition.uid,
                    task_id=summary.task_id,
                    source=summary.source,
                    family=disposition.family,
                    lease_policy_step=disposition.policy_step,
                    consume_step=None,
                    lag=None,
                    response_policy_step_min=None,
                    response_policy_step_max=None,
                    fate=fate,
                    fate_reason=reason,
                    stop_reason=summary.stop_reason,
                    timeout_kind=timeout_kind(failure, summary.stop_reason),
                    failure_category=failure.category if failure else None,
                    failure_exception_type=failure.exception_type if failure else None,
                    failure_operation=failure.operation if failure else None,
                    reward_raw=None,
                    reward_shaped=None,
                    group_size=disposition.trajectory_count,
                    group_reward_min=None,
                    group_reward_max=None,
                    group_reward_std=None,
                    response_tokens=summary.response_tokens,
                    loss_tokens=None,
                    masked_tokens=None,
                    turns=None,
                    loop_hits=[],
                )
            )
    return rows


@dataclass(frozen=True)
class RatioBounds:
    """The ratio-space truncation cap, PPO clip range and mask band an update applies."""

    tis_cap: float | None
    clip_low: float
    clip_high: float
    mask_band_low: float | None
    mask_band_high: float | None

    @classmethod
    def from_algorithm(cls, algorithm: DictConfig) -> RatioBounds:
        rules = [rule for rule in off_policy_correction(algorithm).rules if isinstance(rule, TokenRule)]
        cap = next((rule.high for rule in rules if rule.action is CorrectionAction.TRUNCATE), None)
        band = next((rule for rule in rules if rule.action is CorrectionAction.MASK), None)
        return cls(
            tis_cap=cap,
            clip_low=1 - algorithm.eps_clip_low,
            clip_high=1 + algorithm.eps_clip_high,
            mask_band_low=None if band is None else band.low,
            mask_band_high=None if band is None else band.high,
        )


@dataclass(frozen=True)
class ScoredRollout:
    """One response's token channels with the learner's scores for its loss tokens.

    ``trainer_logprobs`` and ``nonfinite_loss`` hold one value per positive loss-mask token.
    ``old_logprobs`` is None when the update's current scores also serve as its old policy.
    """

    token_ids: np.ndarray
    loss_mask: np.ndarray
    behavior_logprobs: np.ndarray
    advantages: np.ndarray
    trainer_logprobs: np.ndarray
    old_logprobs: np.ndarray | None = None
    nonfinite_loss: np.ndarray | None = None
    turn_spans: Sequence[tuple[int, int]] = ()

    @property
    def scored(self) -> np.ndarray:
        return self.loss_mask > 0

    @cached_property
    def nonfinite_fields(self) -> np.ndarray:
        """Return [field, loss token] flags in NonfiniteField order, excluding the gradient."""
        valid = self.scored
        behavior = self.behavior_logprobs[valid].astype(np.float64)
        trainer = self.trainer_logprobs.astype(np.float64)
        loss = np.zeros(len(trainer), bool) if self.nonfinite_loss is None else self.nonfinite_loss
        with np.errstate(invalid="ignore", over="ignore"):
            log_ratio = trainer - behavior
        return np.stack(
            (
                ~np.isfinite(behavior),
                ~np.isfinite(self.advantages[valid]),
                ~np.isfinite(trainer),
                ~np.isfinite(log_ratio),
                loss,
            )
        )


_TOKEN_FIELDS = tuple(field for field in NonfiniteField if field is not NonfiniteField.GRAD)


def ratio_fields(rollout: ScoredRollout, bounds: RatioBounds) -> dict:
    """Summarize unclipped trainer-minus-behavior log ratios, truncation, clipping and nonfinite tokens."""
    valid = rollout.scored
    behavior = rollout.behavior_logprobs[valid].astype(np.float64)
    trainer = rollout.trainer_logprobs.astype(np.float64)
    fields: dict = {
        "tis_cap": bounds.tis_cap,
        "clip_low": bounds.clip_low,
        "clip_high": bounds.clip_high,
        "mask_band_low": bounds.mask_band_low,
        "mask_band_high": bounds.mask_band_high,
    }
    if not trainer.size:
        return fields
    bad = rollout.nonfinite_fields
    tokens = bad.any(axis=0)
    fields["nonfinite_tokens"] = int(tokens.sum())
    if tokens.any():
        first = int(np.argmax(tokens))
        fields["first_nonfinite_token"] = int(np.flatnonzero(valid)[first])
        fields["first_nonfinite_field"] = _TOKEN_FIELDS[int(np.argmax(bad[:, first]))]
    finite = ~tokens
    behavior, trainer = behavior[finite], trainer[finite]
    log_ratio = trainer - behavior
    old = trainer if rollout.old_logprobs is None else rollout.old_logprobs[valid][finite].astype(np.float64)
    old_ratio = old - behavior
    update_log_ratio = trainer - old
    advantages = rollout.advantages[valid][finite]
    fields.update(
        logp_behavior_sum=float(behavior.sum()),
        logp_trainer_sum=float(trainer.sum()),
        clipped_low_tokens=int(np.count_nonzero((advantages < 0) & (update_log_ratio < math.log(bounds.clip_low)))),
        clipped_high_tokens=int(np.count_nonzero((advantages > 0) & (update_log_ratio > math.log(bounds.clip_high)))),
    )
    if bounds.tis_cap is not None:
        fields["tis_truncated_tokens"] = int(np.count_nonzero(old_ratio > math.log(bounds.tis_cap)))
    if bounds.mask_band_low is not None or bounds.mask_band_high is not None:
        low = -math.inf if bounds.mask_band_low is None else math.log(bounds.mask_band_low)
        high = math.inf if bounds.mask_band_high is None else math.log(bounds.mask_band_high)
        fields["band_masked_tokens"] = int(np.count_nonzero((old_ratio < low) | (old_ratio > high)))
    if log_ratio.size:
        absolute = np.abs(log_ratio)
        fields.update(
            log_ratio_mean=float(log_ratio.mean()),
            log_ratio_abs_max=float(absolute.max()),
            log_ratio_abs_p99=float(np.percentile(absolute, 99)),
        )
    return fields


def _sampled(rollout_id: str) -> bool:
    return int.from_bytes(hashlib.sha256(rollout_id.encode()).digest()[:8], "big") % 100 < SAMPLE_PERCENT


def _outside_cap(row: RolloutFateRow) -> bool:
    assert row.log_ratio_abs_max is not None
    beyond_cap = row.tis_cap is not None and row.log_ratio_abs_max > math.log(row.tis_cap)
    return beyond_cap or bool(row.band_masked_tokens)


def trace_flags(rows: Sequence[RolloutFateRow]) -> dict[str, list[TraceFlag]]:
    """Select one step's rollouts for token traces, at most 40 plus every nonfinite and sampled rollout."""
    flags: dict[str, list[TraceFlag]] = defaultdict(list)
    ranked = sorted(
        (row for row in rows if row.log_ratio_abs_max is not None), key=lambda row: -row.log_ratio_abs_max
    )
    for row in rows:
        if row.nonfinite_tokens:
            flags[row.rollout_id].append(TraceFlag.NONFINITE)
    for row in [row for row in ranked if _outside_cap(row)][:OUTSIDE_CAP_TRACES]:
        flags[row.rollout_id].append(TraceFlag.OUTSIDE_CAP)
    for row in ranked[:TOP_RATIO_TRACES]:
        flags[row.rollout_id].append(TraceFlag.TOP_RATIO)
    for row in rows:
        if row.loss_tokens and _sampled(row.rollout_id):
            flags[row.rollout_id].append(TraceFlag.SAMPLE)
    return dict(flags)


def token_trace(row: RolloutFateRow, rollout: ScoredRollout, flags: list[TraceFlag]) -> TokenTraceRow:
    valid = rollout.scored
    trainer = np.full(len(valid), np.nan)
    trainer[valid] = rollout.trainer_logprobs
    turn_index = np.zeros(len(valid), np.int64)
    for start, _ in rollout.turn_spans[1:]:
        turn_index[start:] += 1
    nonfinite: list[NonfiniteField | None] | None = None
    if row.nonfinite_tokens:
        bad = rollout.nonfinite_fields
        nonfinite = [None] * len(valid)
        for position, column in zip(np.flatnonzero(valid), bad.T, strict=True):
            if column.any():
                nonfinite[position] = _TOKEN_FIELDS[int(np.argmax(column))]
    return TokenTraceRow(
        attempt_id=row.attempt_id,
        rollout_id=row.rollout_id,
        consume_step=row.consume_step,
        flags=flags,
        token_ids=rollout.token_ids.tolist(),
        turn_index=turn_index.tolist(),
        behavior_logprob=rollout.behavior_logprobs.tolist(),
        trainer_logprob=[None if not scored else float(value) for scored, value in zip(valid, trainer, strict=True)],
        advantage=rollout.advantages.tolist(),
        loss_mask=rollout.loss_mask.tolist(),
        nonfinite_field=nonfinite,
    )


class GradNormStats(NamedTuple):
    median: float | None
    mad: float | None
    z: float | None


@dataclass
class GradNormWindow:
    """Robust statistics of the trailing finite raw gradient norms of one execution."""

    history: deque[float] = field(default_factory=lambda: deque(maxlen=GRAD_NORM_WINDOW))

    def observe(self, value: float) -> GradNormStats:
        """Return the trailing median, MAD and robust z-score of ``value``, then add it to the window."""
        median = mad = z = None
        if len(self.history) >= GRAD_NORM_MIN_HISTORY:
            past = np.asarray(self.history)
            median = float(np.median(past))
            mad = float(np.median(np.abs(past - median)))
            if mad > 0 and math.isfinite(value):
                z = (value - median) / (MAD_TO_STD * mad)
        if math.isfinite(value):
            self.history.append(value)
        return GradNormStats(median, mad, z)


def step_records(
    fates: Sequence[RolloutFateRow],
    rollouts: Sequence[ScoredRollout],
    *,
    bounds: RatioBounds,
    window: GradNormWindow,
    loss: float,
    grad_norm: float,
    entropy: float,
    nonfinite_grad: int,
    rejected: bool,
) -> tuple[list[RolloutFateRow], list[TokenTraceRow], UpdateHealthRow]:
    """Score one update's consumed fates, select their token traces and summarize the update's health.

    A rollout with a nonfinite token, and every trained rollout of a ``rejected`` update, is dropped as nonfinite.
    """
    if not fates or len(fates) != len(rollouts):
        raise ValueError(f"Expected one scored rollout per consumed fate, got {len(rollouts)} for {len(fates)}")
    counts = dict.fromkeys(_TOKEN_FIELDS, 0)
    rows = []
    for fate, rollout in zip(fates, rollouts, strict=True):
        update = ratio_fields(rollout, bounds)
        for name, count in zip(_TOKEN_FIELDS, rollout.nonfinite_fields.sum(axis=1), strict=True):
            counts[name] += int(count)
        advantages = rollout.advantages[rollout.scored]
        advantages = advantages[np.isfinite(advantages)]
        if advantages.size:
            update["advantage"] = float(advantages.mean())
        if update.get("nonfinite_tokens") or (rejected and fate.fate is Fate.TRAINED):
            update.update(fate=Fate.DROPPED, fate_reason=FateReason.NONFINITE)
        assert update.keys() <= RolloutFateRow.model_fields.keys(), update.keys() - RolloutFateRow.model_fields.keys()
        rows.append(RolloutFateRow.model_validate(fate.model_dump() | update))
    flags = trace_flags(rows)
    traces = [token_trace(row, rollout, flags[row.rollout_id]) for row, rollout in zip(rows, rollouts, strict=True) if row.rollout_id in flags]
    health = _update_health(
        rows,
        step=rows[0].consume_step,
        loss=loss,
        grad_norm=grad_norm,
        entropy=entropy,
        window=window,
        nonfinite=NonfiniteCounts(**counts, grad=nonfinite_grad),
    )
    return rows, traces, health


def _update_health(
    rows: Sequence[RolloutFateRow],
    *,
    step: int,
    loss: float,
    grad_norm: float,
    entropy: float,
    window: GradNormWindow,
    nonfinite: NonfiniteCounts,
) -> UpdateHealthRow:
    scored = [row for row in rows if row.loss_tokens]
    tokens = sum(row.loss_tokens for row in scored)

    def fraction(name: str) -> float | None:
        counts = [getattr(row, name) for row in scored]
        if not tokens or any(count is None for count in counts):
            return None
        return sum(counts) / tokens

    trained = [row for row in rows if row.fate is Fate.TRAINED]
    stats = window.observe(grad_norm)
    return UpdateHealthRow(
        attempt_id=rows[0].attempt_id,
        step=step,
        loss=loss,
        raw_grad_norm=grad_norm,
        grad_norm_median_window=stats.median,
        grad_norm_mad_window=stats.mad,
        grad_norm_z=stats.z,
        skipped=False,
        skip_reason=None,
        # learner_optimizer admits only unclipped Mochi updates.
        grad_clip_threshold=None,
        grad_clipped=False,
        tis_truncated_fraction=fraction("tis_truncated_tokens"),
        clip_low_fraction=fraction("clipped_low_tokens"),
        clip_high_fraction=fraction("clipped_high_tokens"),
        entropy=entropy,
        nonfinite=nonfinite,
        trained_rollouts=len(trained),
        trained_loss_tokens=sum(row.loss_tokens for row in trained),
    )


@contextmanager
def best_effort(what: str, step: int) -> Iterator[None]:
    """Log a warning instead of failing the training step when diagnostics cannot be recorded."""
    try:
        yield
    except Exception:
        logger.opt(exception=True).warning("Run diagnostics: {} failed at step {}", what, step)
