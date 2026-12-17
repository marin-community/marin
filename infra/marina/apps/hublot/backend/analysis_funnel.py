# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Attribute each archived rollout to one stage using its recorded outcome and evidence."""

from asyncio import CancelledError
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import NamedTuple

from rigging.task_errors import (
    AGENT_SETUP_TIMEOUT_ERROR,
    CONTEXT_LENGTH_EXCEEDED_ERROR,
    ENVIRONMENT_START_TIMEOUT_ERROR,
    REWARD_FILE_EMPTY_ERROR,
    REWARD_FILE_NOT_FOUND_ERROR,
    TRIAL_TIMEOUT_ERROR,
    VERIFIER_OUTPUT_PARSE_ERROR,
    VERIFIER_RUNTIME_ERROR,
    VERIFIER_TIMEOUT_ERROR,
)

from .analysis_records import Fate, Reason, RolloutFate, Timeout
from .analysis_stats import fate_gap


class Stage(StrEnum):
    SANDBOX = "sandbox"
    GENERATION = "generation"
    REWARD = "reward"
    ADMISSION = "admission"
    SIGNAL = "group_signal"
    TRAINER = "trainer"
    UNKNOWN = "unknown"
    TRAINED = "trained"


class StageOutcome(NamedTuple):
    stage: Stage
    reason: str

    @property
    def missing_record(self) -> bool:
        return self.stage is Stage.UNKNOWN or self.reason in {"incomplete_rewards", "reason_unrecorded"}

    @property
    def timeout_kind(self) -> Timeout | None:
        return _OUTCOME_TIMEOUTS.get(self)


_ORDER = {stage: index for index, stage in enumerate(Stage)}
_TIMEOUT_SITES = {
    Timeout.SANDBOX_START: Stage.SANDBOX,
    Timeout.TOTAL_TURN: Stage.GENERATION,
    Timeout.MODEL_TURN: Stage.GENERATION,
    Timeout.TOOL_TURN: Stage.GENERATION,
    Timeout.ATTEMPT: Stage.GENERATION,
    Timeout.GRADER: Stage.REWARD,
}
_TIMEOUT_OUTCOMES = {kind: StageOutcome(stage, f"{kind}_timeout") for kind, stage in _TIMEOUT_SITES.items()}
_OUTCOME_TIMEOUTS = {outcome: kind for kind, outcome in _TIMEOUT_OUTCOMES.items()}
_GENERATION_TIMEOUTS = {outcome.reason for outcome in _TIMEOUT_OUTCOMES.values() if outcome.stage is Stage.GENERATION}
_GENERATION_STOPS = ("length", "max_turns", "repetition", "repeat_stall")
_FATE_STAGES = {
    Reason.SANDBOX_ERROR: Stage.SANDBOX,
    Reason.TOOL_ERROR: Stage.GENERATION,
    Reason.PROMPT_TOO_LONG: Stage.GENERATION,
    Reason.CANCELLED: Stage.GENERATION,
    Reason.GRADER_ERROR: Stage.REWARD,
    Reason.STALE: Stage.ADMISSION,
    Reason.BELOW_MINIMUM_GROUP_SIZE: Stage.ADMISSION,
    Reason.DUPLICATE_UID: Stage.ADMISSION,
    Reason.DYNAMIC_SAMPLING: Stage.ADMISSION,
    Reason.FULLY_MASKED: Stage.ADMISSION,
    Reason.ALL_PASS: Stage.SIGNAL,
    Reason.ALL_FAIL: Stage.SIGNAL,
    Reason.ALL_EQUAL: Stage.SIGNAL,
    Reason.NONFINITE: Stage.TRAINER,
}
_STOP_OUTCOMES = {outcome.reason: outcome for outcome in _TIMEOUT_OUTCOMES.values()} | {
    reason: StageOutcome(_FATE_STAGES[reason], reason)
    for reason in (
        Reason.SANDBOX_ERROR,
        Reason.TOOL_ERROR,
        Reason.PROMPT_TOO_LONG,
        Reason.CANCELLED,
        Reason.GRADER_ERROR,
    )
}
_SANDBOX_FAILURE = StageOutcome(Stage.SANDBOX, "sandbox_error")
_GRADER_FAILURE = StageOutcome(Stage.REWARD, "grader_error")
_ARCHIVE_ERRORS = {
    AGENT_SETUP_TIMEOUT_ERROR: _TIMEOUT_OUTCOMES[Timeout.SANDBOX_START],
    ENVIRONMENT_START_TIMEOUT_ERROR: _TIMEOUT_OUTCOMES[Timeout.SANDBOX_START],
    TRIAL_TIMEOUT_ERROR: _TIMEOUT_OUTCOMES[Timeout.ATTEMPT],
    VERIFIER_TIMEOUT_ERROR: _TIMEOUT_OUTCOMES[Timeout.GRADER],
    VERIFIER_RUNTIME_ERROR: _GRADER_FAILURE,
    VERIFIER_OUTPUT_PARSE_ERROR: _GRADER_FAILURE,
    REWARD_FILE_NOT_FOUND_ERROR: _GRADER_FAILURE,
    REWARD_FILE_EMPTY_ERROR: _GRADER_FAILURE,
    CONTEXT_LENGTH_EXCEEDED_ERROR: StageOutcome(Stage.GENERATION, "prompt_too_long"),
    CancelledError.__name__: StageOutcome(Stage.GENERATION, "cancelled"),
}
_ARCHIVE_OPERATIONS = {
    "start": _SANDBOX_FAILURE,
    "prepare": _SANDBOX_FAILURE,
    "grade": _GRADER_FAILURE,
    "advance": StageOutcome(Stage.GENERATION, "tool_error"),
    "model": StageOutcome(Stage.GENERATION, "model_error"),
}
_TRAINED = StageOutcome(Stage.TRAINED, "trained")


def stage_outcome(row: RolloutFate, live_edge: tuple[str, int] | None = None) -> StageOutcome:
    """Keep trained rows and otherwise pick the earliest stage with attributable evidence."""
    if row.fate is Fate.TRAINED:
        return _TRAINED
    if (
        row.fate is Fate.NO_SIGNAL
        and row.consume_step is not None
        and not (row.failure_category or row.failure_operation or row.failure_exception_type)
    ):
        return StageOutcome(Stage.SIGNAL, row.fate_reason or "reason_unrecorded")
    evidence = []
    for item in (
        _TIMEOUT_OUTCOMES.get(row.timeout_kind),
        _STOP_OUTCOMES.get(row.stop_reason),
        _ARCHIVE_ERRORS.get(row.failure_exception_type),
    ):
        if item is not None:
            evidence.append(item)
    if (stage := _FATE_STAGES.get(row.fate_reason)) is not None:
        reason = (
            "rejected_update" if row.fate_reason is Reason.NONFINITE and row.nonfinite_tokens == 0 else row.fate_reason
        )
        evidence.append(StageOutcome(stage, reason))
    if row.failure_category != "passthrough" and (fault := _ARCHIVE_OPERATIONS.get(row.failure_operation)):
        evidence.append(fault)
    if row.classification_gap == "incomplete_rewards":
        evidence.append(StageOutcome(Stage.REWARD, "incomplete_rewards"))
    if evidence:
        return min(evidence, key=lambda item: _ORDER[item.stage])
    if row.fate is Fate.DROPPED:
        if row.stop_reason in _GENERATION_STOPS:
            return StageOutcome(Stage.GENERATION, row.stop_reason)
        return StageOutcome(
            Stage.UNKNOWN, "timeout_scope_missing" if row.fate_reason is Reason.TIMEOUT else "other_drop"
        )
    if row.fate is Fate.NO_SIGNAL:
        return StageOutcome(Stage.SIGNAL, "reason_unrecorded")
    return StageOutcome(Stage.UNKNOWN, fate_gap(row, live_edge))


@dataclass
class Volume:
    rollouts: int = 0
    tokens: int = 0

    def add(self, tokens: int) -> None:
        self.rollouts += 1
        self.tokens += tokens

    def pair(self) -> list[int]:
        return [self.rollouts, self.tokens]


def summarize_funnel(rows: Sequence[RolloutFate], outcomes: Mapping[tuple[str, str], StageOutcome]) -> dict:
    generated = Volume()
    stage_totals: dict[Stage, Volume] = defaultdict(Volume)
    reasons: dict[Stage, dict[str, Volume]] = defaultdict(lambda: defaultdict(Volume))
    per_step: dict[int, dict[str, Volume]] = defaultdict(lambda: defaultdict(Volume))
    stops: Counter[str] = Counter()
    token_coverage = loss_coverage = training_tokens = 0
    trainer_recorded = False
    for row in rows:
        outcome = outcomes[row.attempt_id, row.rollout_id]
        stage, reason = outcome
        tokens = row.response_tokens or 0
        generated.add(tokens)
        stage_totals[stage].add(tokens)
        reasons[stage][reason].add(tokens)
        token_coverage += row.response_tokens is not None
        trainer_recorded |= row.nonfinite_tokens is not None or row.fate_reason is Reason.NONFINITE
        if stage is Stage.TRAINED and row.loss_tokens is not None:
            loss_coverage += 1
            training_tokens += row.loss_tokens
        stop = row.stop_reason
        if stop is not None and stop in _GENERATION_STOPS:
            stops[stop] += 1
        if row.step is not None:
            step = per_step[row.step]
            step["generated"].add(tokens)
            if not outcome.missing_record or stage is Stage.UNKNOWN:
                step[stage].add(tokens)
            if reason in _GENERATION_TIMEOUTS:
                step["generation_timeouts"].add(tokens)

    stages = []
    remaining = generated.pair()
    for stage in Stage:
        count = stage_totals[stage].pair()
        stages.append(
            {
                "stage": stage,
                "entering": remaining,
                "count": count,
                "reasons": {reason: volume.pair() for reason, volume in reasons[stage].items()},
            }
        )
        remaining = [entering - lost for entering, lost in zip(remaining, count, strict=True)]
    known_yield = (
        generated.tokens > 0
        and token_coverage == generated.rollouts
        and loss_coverage == stage_totals[Stage.TRAINED].rollouts
        and stage_totals[Stage.UNKNOWN].rollouts == 0
    )
    steps = []
    for step, totals in sorted(per_step.items()):
        archived = totals["generated"]
        unknown = totals.get(Stage.UNKNOWN, Volume())
        steps.append(
            {
                "step": step,
                **{kind: value.pair() for kind, value in totals.items()},
                "evidenced": [archived.rollouts - unknown.rollouts, archived.tokens - unknown.tokens],
                "low_coverage": unknown.rollouts * 2 > archived.rollouts,
            }
        )
    return {
        "generated": generated.pair(),
        "token_coverage": token_coverage,
        "trainer_recorded": trainer_recorded,
        "yield": training_tokens / generated.tokens if known_yield else None,
        "stops": stops,
        "generation_timeout_reasons": sorted(_GENERATION_TIMEOUTS),
        "stages": stages,
        "steps": steps,
    }
