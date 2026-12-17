# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Read the rollout analysis contract and qualify legacy records by observed evidence."""

from collections import defaultdict
from collections.abc import Mapping
from enum import StrEnum
from math import exp, isfinite, isnan
from statistics import pstdev
from typing import Any, Literal

from pydantic import AliasChoices, BaseModel, Field

FATE_TABLE = "rollout_fates"
TRACE_TABLE = "token_traces"
UPDATE_TABLE = "update_health"
PRODUCER = "https://github.com/marin-community/marin/pull/13560"

_SOURCE_ALIASES = {
    "SWE-rebench:ibragim-bad/SWE-rebench-V2.1@sealed-20261124": "ibragim-bad/SWE-rebench-V2.1",
    "AllenAI:rlvr_ifeval": "allenai/RLVR-IFeval",
    "TaskTrove:laion__nemotron-gym-instruction-following-calendar-v3": "open-thoughts/TaskTrove",
    (
        "hf://datasets/open-athena/polaris-project-polaris-dataset-53k-contracts-v7-drops-20261207-v1"
        "@23fab1d4c64766868cf93022566d7f90c61e57d4/tasks.parquet"
    ): "POLARIS-Project/Polaris-Dataset-53K",
}


def canonical_source(source: str) -> str:
    """Resolve archive aliases whose rollout identities match the disposition source."""
    return _SOURCE_ALIASES.get(source, source)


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


class NonfiniteField(StrEnum):
    BEHAVIOR_LOGPROB = "behavior_logprob"
    ADVANTAGE = "advantage"
    TRAINER_LOGPROB = "trainer_logprob"
    LOSS = "loss"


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
    step: int | None = Field(
        default=None, validation_alias=AliasChoices("lease_policy_step", "step"), serialization_alias="lease_policy_step"
    )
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
    loop_hits: list[str] | None = None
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
    band_masked_tokens: int | None = None
    nonfinite_tokens: int | None = None
    first_nonfinite_token: int | None = None
    first_nonfinite_field: NonfiniteField | None = None
    finished_at_ms: int | None = None
    disposition_step: int | None = None
    archive_run: str | None = None
    archive_commit_id: str | None = None
    classification_gap: Literal["no_disposition", "incomplete_rewards", "retry", "ambiguous_eligibility"] | None = None

    @property
    def lag_bucket(self) -> str | None:
        return lag_bucket(self.lag) if self.lag is not None else None


def lag_bucket(lag: int) -> str:
    if lag < 4:
        return str(lag)
    return "4-7" if lag < 8 else "8+"


class TokenTraceRow(BaseModel):
    attempt_id: str
    rollout_id: str
    consume_step: int
    flags: list[Literal["nonfinite", "outside_cap", "sample"]]
    token_ids: list[int]
    turn_index: list[int]
    behavior_logprob: list[float]
    trainer_logprob: list[float | None]
    advantage: list[float]
    loss_mask: list[float]
    nonfinite_field: list[NonfiniteField | None] | None


class TokenTrace(BaseModel):
    rollout_id: str
    consume_step: int
    token_index: int
    turn_index: int
    token_id: int
    behavior_logprob: float
    trainer_logprob: float | None
    log_ratio: float | None = None
    ratio: float | None = None
    tis_weight: float | None = None
    clipped: Literal["low", "high", "none"] | None = None
    advantage: float
    loss_mask: float
    nonfinite_field: NonfiniteField | None = None


def token_page(
    row: TokenTraceRow, fate: RolloutFate, first: int, count: int, *, unit_ppo_ratio: bool
) -> list[TokenTrace]:
    """Project the stored columnar trace to one page of token records."""
    result = []
    for index in range(first, min(first + count, len(row.token_ids))):
        behavior, trainer = row.behavior_logprob[index], row.trainer_logprob[index]
        advantage, mask = row.advantage[index], row.loss_mask[index]
        difference = ratio = weight = clipped = None
        if trainer is not None:
            difference = trainer - behavior
            try:
                ratio = exp(difference)
            except OverflowError:
                ratio = float("inf")
            if mask and isfinite(difference):
                if fate.tis_cap is not None and fate.tis_truncated_tokens is not None:
                    weight = min(ratio, fate.tis_cap)
                if (
                    unit_ppo_ratio
                    and fate.clip_low is not None
                    and fate.clip_high is not None
                    and fate.clipped_low_tokens is not None
                    and fate.clipped_high_tokens is not None
                    and isfinite(advantage)
                ):
                    clipped = "none"
                    if advantage < 0 and 1 < fate.clip_low:
                        clipped = "low"
                    if advantage > 0 and 1 > fate.clip_high:
                        clipped = "high"
        result.append(
            TokenTrace(
                rollout_id=row.rollout_id,
                consume_step=row.consume_step,
                token_id=row.token_ids[index],
                token_index=index,
                turn_index=row.turn_index[index],
                behavior_logprob=behavior,
                trainer_logprob=trainer,
                log_ratio=difference,
                ratio=ratio,
                tis_weight=weight,
                clipped=clipped,
                advantage=advantage,
                loss_mask=mask,
                nonfinite_field=row.nonfinite_field[index] if row.nonfinite_field is not None else None,
            )
        )
    return result


class NonfiniteCounts(BaseModel):
    behavior_logprob: int
    advantage: int
    trainer_logprob: int
    loss: int
    grad: int


class UpdateHealth(BaseModel):
    step: int
    loss: float | None = None
    raw_grad_norm: float | None = None
    grad_clip_threshold: float | None = None
    grad_clipped: bool | None = None
    tis_truncated_fraction: float | None = None
    clip_low_fraction: float | None = None
    clip_high_fraction: float | None = None
    entropy: float | None = None
    nonfinite: NonfiniteCounts | None = None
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


_FINELOG_REJECTIONS = {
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
    if rejection in _FINELOG_REJECTIONS and rejection != "fully_masked":
        return _FINELOG_REJECTIONS[rejection]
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
        rejected = admission.get("disposition") in _FINELOG_REJECTIONS or admission.get("disposition") == "rejected"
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
