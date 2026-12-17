# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Read the rollout analysis contract and qualify legacy records by observed evidence."""

from collections import Counter, defaultdict
from collections.abc import Mapping
from enum import StrEnum
from math import exp, isfinite, isnan
from statistics import pstdev
from typing import Any, Literal

from pydantic import BaseModel, field_validator

FATE_TABLE = "rollout_fates"
TRACE_TABLE = "token_traces"
UPDATE_TABLE = "update_health"
PRODUCER = "https://github.com/marin-community/marin/pull/13560"


class Fate(StrEnum):
    TRAINED = "trained"
    DROPPED = "dropped"
    NO_SIGNAL = "no_signal"


class Reason(StrEnum):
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


class Timeout(StrEnum):
    MODEL_TURN = "model_turn"
    TOOL_TURN = "tool_turn"
    TOTAL_TURN = "total_turn"
    ATTEMPT = "attempt"
    SANDBOX_START = "sandbox_start"
    GRADER = "grader"


type NonfiniteField = Literal["behavior_logprob", "trainer_logprob", "log_ratio", "advantage", "loss", "grad"]


class RolloutFate(BaseModel):
    attempt_id: str
    rollout_id: str
    group_id: str | None = None
    task_id: str | None = None
    run_id: str | None = None
    execution_uid: str | None = None
    prompt_uid: str | None = None
    source: str | None = None
    family: str | None = None
    lease_policy_step: int | None = None
    consume_step: int | None = None
    lag: int | None = None
    response_policy_step_min: int | None = None
    response_policy_step_max: int | None = None
    fate: Fate | None = None
    fate_reason: Reason | None = None
    stop_reason: str | None = None
    timeout_kind: Timeout | None = None
    timeout_limit_seconds: float | None = None
    elapsed_seconds: float | None = None
    timeout_elapsed_seconds: float | None = None
    failure_category: str | None = None
    failure_exception_type: str | None = None
    failure_operation: str | None = None
    reward_raw: float | None = None
    reward_shaped: float | None = None
    group_size: int | None = None
    group_reward_min: float | None = None
    group_reward_max: float | None = None
    group_reward_std: float | None = None
    advantage: float | None = None
    response_tokens: int | None = None
    loss_tokens: int | None = None
    masked_tokens: int | None = None
    turns: int | None = None
    loop_hits: dict[str, int] | None = None
    logp_behavior_sum: float | None = None
    logp_trainer_sum: float | None = None
    log_ratio_mean: float | None = None
    log_ratio_abs_max: float | None = None
    log_ratio_abs_p99: float | None = None
    tis_cap: float | None = None
    tis_truncated_tokens: int | None = None
    clip_low: float | None = None
    clip_high: float | None = None
    clipped_low_tokens: int | None = None
    clipped_high_tokens: int | None = None
    mask_band_low: float | None = None
    mask_band_high: float | None = None
    band_masked_tokens: int | None = None
    nonfinite_tokens: int | None = None
    first_nonfinite_token: int | None = None
    first_nonfinite_field: NonfiniteField | None = None
    finished_at_ms: int | None = None
    disposition_step: int | None = None
    archive_run: str | None = None
    archive_commit_id: str | None = None
    classification_gap: Literal["no_disposition", "incomplete_rewards", "retry", "ambiguous_eligibility"] | None = None

    @field_validator("loop_hits", mode="before")
    @classmethod
    def count_detector_hits(cls, value):
        return dict(Counter(value)) if isinstance(value, list) else value

    @field_validator("fate_reason", mode="before")
    @classmethod
    def normalize_legacy_rejection(cls, value):
        return _REJECTIONS.get(value, value) if isinstance(value, str) else value

    @property
    def step(self) -> int | None:
        return self.lease_policy_step

    @property
    def lag_bucket(self) -> str | None:
        return lag_bucket(self.lag) if self.lag is not None else None


def lag_bucket(lag: int) -> str:
    if lag < 4:
        return str(lag)
    return "4-7" if lag < 8 else "8+"


class TokenTrace(BaseModel):
    rollout_id: str
    consume_step: int | None = None
    token_index: int
    turn_index: int
    token_id: int
    behavior_logprob: float | None = None
    trainer_logprob: float | None = None
    log_ratio: float | None = None
    ratio: float | None = None
    tis_weight: float | None = None
    clipped: Literal["low", "high", "none"] | None = None
    band_masked: bool | None = None
    advantage: float | None = None
    loss_mask: float | None = None
    token_loss: float | None = None
    nonfinite_field: NonfiniteField | None = None


def token_page(row: dict, fate: RolloutFate, first: int, count: int, *, unit_ppo_ratio: bool) -> list[TokenTrace]:
    """Project the native columnar trace to one visible page of token records."""
    token_ids = row["token_ids"]
    fields = TokenTrace.model_fields.keys() - {"rollout_id", "consume_step", "token_index", "token_id"}
    result = []
    for index in range(first, min(first + count, len(token_ids))):
        values = {name: row[name][index] for name in fields if row.get(name) is not None}
        behavior, trainer = values.get("behavior_logprob"), values.get("trainer_logprob")
        if behavior is not None and trainer is not None:
            difference = trainer - behavior
            try:
                ratio = exp(difference)
            except OverflowError:
                ratio = float("inf")
            values.setdefault("log_ratio", difference)
            values.setdefault("ratio", ratio)
            if isfinite(difference) and values.get("loss_mask"):
                if fate.tis_cap is not None:
                    values.setdefault("tis_weight", min(ratio, fate.tis_cap))
                if unit_ppo_ratio:
                    if fate.clip_low is not None and fate.clip_high is not None:
                        advantage = values.get("advantage")
                        if advantage is not None and isfinite(advantage):
                            clipped = "none"
                            if advantage < 0 and 1 < fate.clip_low:
                                clipped = "low"
                            if advantage > 0 and 1 > fate.clip_high:
                                clipped = "high"
                            values.setdefault("clipped", clipped)
                    if fate.mask_band_low is not None or fate.mask_band_high is not None:
                        low = fate.mask_band_low if fate.mask_band_low is not None else 0
                        high = fate.mask_band_high if fate.mask_band_high is not None else float("inf")
                        values.setdefault("band_masked", ratio < low or ratio > high)
        result.append(
            TokenTrace(
                rollout_id=fate.rollout_id,
                consume_step=row.get("consume_step"),
                token_id=token_ids[index],
                token_index=index,
                **values,
            )
        )
    return result


class UpdateHealth(BaseModel):
    step: int
    loss: float | None = None
    raw_grad_norm: float | None = None
    grad_norm_median_window: float | None = None
    grad_norm_mad_window: float | None = None
    grad_norm_z: float | None = None
    skipped: bool | None = None
    skip_reason: str | None = None
    grad_clip_threshold: float | None = None
    grad_clipped: bool | None = None
    tis_truncated_fraction: float | None = None
    clip_low_fraction: float | None = None
    clip_high_fraction: float | None = None
    entropy: float | None = None
    nonfinite_counts: dict[str, int] | None = None
    trained_rollouts: int | None = None
    trained_loss_tokens: int | None = None
    timestamp_ms: int | None = None
    attempt_id: str | None = None


def literal_numbers(value: Any) -> Any:
    """Preserve nonfinite values across the JSON boundary."""
    if isinstance(value, float) and not isfinite(value):
        return "NaN" if isnan(value) else ("+Inf" if value > 0 else "-Inf")
    if isinstance(value, dict):
        return {name: literal_numbers(item) for name, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [literal_numbers(item) for item in value]
    return value


_REJECTIONS = {
    "stale": Reason.STALE,
    "fully_masked": Reason.FULLY_MASKED,
    "below_min": Reason.BELOW_MINIMUM_GROUP_SIZE,
    "below_min_group": Reason.BELOW_MINIMUM_GROUP_SIZE,
    "below_minimum_group_size": Reason.BELOW_MINIMUM_GROUP_SIZE,
    "duplicate": Reason.DUPLICATE_UID,
    "duplicate_uid": Reason.DUPLICATE_UID,
    "dynamic_sampling": Reason.DYNAMIC_SAMPLING,
    "prompt_too_long": Reason.PROMPT_TOO_LONG,
    "cancelled": Reason.CANCELLED,
}
_TIMEOUTS = {
    "model_turn_timeout": Timeout.MODEL_TURN,
    "tool_turn_timeout": Timeout.TOOL_TURN,
    "total_turn_timeout": Timeout.TOTAL_TURN,
    "AgentTimeoutError": Timeout.ATTEMPT,
    "TrialTimeoutError": Timeout.ATTEMPT,
    "AgentSetupTimeoutError": Timeout.SANDBOX_START,
    "EnvironmentStartTimeoutError": Timeout.SANDBOX_START,
    "VerifierTimeoutError": Timeout.GRADER,
    "grader_timeout": Timeout.GRADER,
    "verifier_deadline": Timeout.GRADER,
}


def _recorded_reason(row: Mapping, rejection: str | None, timeout: Timeout | None) -> Reason:
    """Prefer a persisted row fault to a generic rejection of its group."""
    failure = row.get("failure") or {}
    operation = str(failure.get("operation") or "").lower()
    if timeout is not None:
        return Reason.TIMEOUT
    if rejection in _REJECTIONS and rejection != "fully_masked":
        return _REJECTIONS[rejection]
    if any(word in operation for word in ("grade", "verifier", "grading")) or any(
        grade.get("failure") for grade in row.get("grades") or ()
    ):
        return Reason.GRADER_ERROR
    if operation in {"start", "sandbox_start", "environment_start"} or "sandbox" in operation:
        return Reason.SANDBOX_ERROR
    if "tool" in operation:
        return Reason.TOOL_ERROR
    if failure.get("exception_type") == "ContextLengthExceededError" or row.get("stop_reason") == "prompt_too_long":
        return Reason.PROMPT_TOO_LONG
    if rejection == "fully_masked":
        return Reason.FULLY_MASKED
    return Reason.OTHER


def legacy_fates(attempts: list[dict], dispositions: Mapping[tuple[str, str], dict]) -> tuple[RolloutFate, ...]:
    """Join the archive lease to a disposition within the same native attempt."""
    groups = defaultdict(list)
    for row in attempts:
        groups[row["attempt_id"], row["group_id"]].append(row)

    result = []
    for identity, rows in groups.items():
        admission = dispositions.get(identity, {})
        consumed = admission.get("disposition") == "consumed"
        rejected = admission.get("disposition") in _REJECTIONS or admission.get("disposition") == "rejected"
        terminal = {}
        for row in rows:
            sample = row.get("repetition_index", row["rollout_id"])
            if sample not in terminal or row.get("retry_index", 0) > terminal[sample].get("retry_index", 0):
                terminal[sample] = row
        scores = [
            float(reward)
            for row in terminal.values()
            if isinstance(reward := (row.get("outcome") or {}).get("reward"), (int, float)) and isfinite(reward)
        ]
        known = len(scores) == len(terminal)
        complete = known and len(scores) == admission.get("trajectory_count") and not admission.get("masked_counts")
        low, high, spread = (min(scores), max(scores), pstdev(scores)) if known else (None, None, None)
        for row in rows:
            failure = row.get("failure") or {}
            outcome = row.get("outcome") or {}
            timeout = next(
                (
                    _TIMEOUTS[key]
                    for key in (
                        row.get("stop_reason"),
                        failure.get("exception_type"),
                        *(grade.get("failure") for grade in row.get("grades") or ()),
                    )
                    if key in _TIMEOUTS
                ),
                None,
            )
            is_terminal = terminal[row.get("repetition_index", row["rollout_id"])] is row
            fault = failure.get("category") == "infrastructure" or outcome.get("status") in (
                "infra_error",
                "invalid_task",
                "unavailable",
            )
            fate = reason = None
            if is_terminal and rejected:
                fate = Fate.DROPPED
                primary = admission.get("primary_rejection") or admission.get("disposition")
                reason = _recorded_reason(row, primary, timeout)
            elif is_terminal and consumed and not fault and complete and spread == 0:
                fate = Fate.NO_SIGNAL
                reason = Reason.ALL_PASS if low == 1 else (Reason.ALL_FAIL if low == 0 else Reason.ALL_EQUAL)
            elif is_terminal and consumed and not fault and complete:
                fate = Fate.TRAINED
            gap = None
            if fate is None:
                if not admission:
                    gap = "no_disposition"
                elif not is_terminal:
                    gap = "retry"
                elif not known or len(scores) != admission.get("trajectory_count"):
                    gap = "incomplete_rewards"
                else:
                    gap = "ambiguous_eligibility"
            lease = row.get("policy_step")
            step = admission.get("step")
            consume_step = step if consumed and is_terminal else None
            result.append(
                RolloutFate(
                    **{name: row[name] for name in ("attempt_id", "rollout_id", "group_id", "task_id")},
                    run_id=row.get("run_id"),
                    prompt_uid=admission.get("uid"),
                    source=admission.get("source") or row.get("source"),
                    family=row.get("family"),
                    lease_policy_step=lease,
                    consume_step=consume_step,
                    disposition_step=step,
                    lag=consume_step - lease if consume_step is not None and lease is not None else None,
                    fate=fate,
                    fate_reason=reason,
                    stop_reason=row.get("stop_reason"),
                    timeout_kind=timeout,
                    elapsed_seconds=row.get("elapsed_seconds"),
                    response_tokens=row.get("response_tokens"),
                    turns=row.get("turns"),
                    failure_exception_type=failure.get("exception_type"),
                    failure_category=failure.get("category"),
                    failure_operation=failure.get("operation"),
                    reward_raw=outcome.get("reward"),
                    group_size=len(terminal),
                    group_reward_min=low,
                    group_reward_max=high,
                    group_reward_std=spread,
                    finished_at_ms=row.get("finished_at_ms"),
                    classification_gap=gap,
                )
            )
    return tuple(result)
