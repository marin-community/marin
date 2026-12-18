# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Attribute each archived rollout to one stage using its recorded outcome and evidence."""

from asyncio import CancelledError
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from math import isfinite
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

    def add(self, tokens: int, rollouts: int = 1) -> None:
        self.rollouts += rollouts
        self.tokens += tokens

    def pair(self) -> list[int]:
        return [self.rollouts, self.tokens]


@dataclass
class Cost(Volume):
    token_count: int = 0
    seconds: float = 0.0
    timed: int = 0

    def merge(self, other: "Cost") -> None:
        self.add(other.tokens, other.rollouts)
        self.token_count += other.token_count
        self.seconds += other.seconds
        self.timed += other.timed

    def record(self) -> dict:
        return {
            "rollouts": self.rollouts,
            "tokens": self.tokens,
            "token_count": self.token_count,
            "seconds": self.seconds if self.timed else None,
            "timed": self.timed,
        }


class CellKey(NamedTuple):
    step: int | None
    source: str | None
    family: str | None
    outcome: StageOutcome


@dataclass
class StageCell:
    cost: Cost = field(default_factory=Cost)
    training_tokens: int = 0
    training_coverage: int = 0
    trainer_recorded: bool = False
    stops: Counter[str] = field(default_factory=Counter)
    decision_rows: list[RolloutFate] = field(default_factory=list)
    lag: Counter[tuple[int, int]] = field(default_factory=Counter)
    scatter: bool = False

    def add(self, row: RolloutFate, outcome: StageOutcome) -> None:
        self.cost.add(row.response_tokens or 0)
        self.cost.token_count += row.response_tokens is not None
        elapsed = row.elapsed_seconds
        if elapsed is not None and isfinite(elapsed) and elapsed >= 0:
            self.cost.seconds += elapsed
            self.cost.timed += 1
        if outcome.stage is Stage.TRAINED and row.loss_tokens is not None:
            self.training_coverage += 1
            self.training_tokens += row.loss_tokens
        self.trainer_recorded |= row.nonfinite_tokens is not None or row.fate_reason is Reason.NONFINITE
        if (stop := row.stop_reason) is not None and stop in _GENERATION_STOPS:
            self.stops[stop] += 1
        if outcome.timeout_kind is not None or outcome.reason in {Reason.STALE, Reason.BELOW_MINIMUM_GROUP_SIZE}:
            self.decision_rows.append(row)
        if row.consume_step is not None and row.lag is not None:
            self.lag[row.consume_step, row.lag] += 1
        self.scatter |= row.lag is not None and row.log_ratio_abs_max is not None


def stage_cells(
    rows: Sequence[RolloutFate], outcomes: Mapping[tuple[str, str], StageOutcome]
) -> dict[CellKey, StageCell]:
    cells: dict[CellKey, StageCell] = defaultdict(StageCell)
    for row in rows:
        outcome = outcomes[row.attempt_id, row.rollout_id]
        cells[CellKey(row.step, row.source, row.family, outcome)].add(row, outcome)
    return cells


def low_stage_coverage(unknown: int, archived: int) -> bool:
    return unknown * 2 > archived


def low_coverage_steps(cells: Mapping[CellKey, StageCell]) -> list[int]:
    """Lease steps where over half of archived rollouts lack stage evidence."""
    archived: Counter[int] = Counter()
    unknown: Counter[int] = Counter()
    for (step, _, _, outcome), cell in cells.items():
        if step is None:
            continue
        archived[step] += cell.cost.rollouts
        if outcome.missing_record or outcome.stage is Stage.UNKNOWN:
            unknown[step] += cell.cost.rollouts
    return sorted(step for step, count in archived.items() if low_stage_coverage(unknown[step], count))


def summarize_funnel(cells: Mapping[CellKey, StageCell]) -> dict:
    generated = Volume()
    stage_totals: dict[Stage, Volume] = defaultdict(Volume)
    reasons: dict[Stage, dict[str, Volume]] = defaultdict(lambda: defaultdict(Volume))
    per_step: dict[int, dict[str, Volume]] = defaultdict(lambda: defaultdict(Volume))
    stops: Counter[str] = Counter()
    token_coverage = loss_coverage = training_tokens = 0
    trainer_recorded = False
    for (step, _, _, outcome), cell in cells.items():
        stage = Stage.UNKNOWN if outcome.missing_record else outcome.stage
        tokens, count = cell.cost.tokens, cell.cost.rollouts
        generated.add(tokens, count)
        stage_totals[stage].add(tokens, count)
        reasons[stage][outcome.reason].add(tokens, count)
        token_coverage += cell.cost.token_count
        trainer_recorded |= cell.trainer_recorded
        loss_coverage += cell.training_coverage
        training_tokens += cell.training_tokens
        stops.update(cell.stops)
        if step is not None:
            series = per_step[step]
            series["generated"].add(tokens, count)
            series[stage].add(tokens, count)
            if outcome.reason in _GENERATION_TIMEOUTS:
                series["generation_timeouts"].add(tokens, count)

    stages = []
    missing = stage_totals[Stage.UNKNOWN].pair()
    known = [total - unknown for total, unknown in zip(generated.pair(), missing, strict=True)]
    remaining = known
    for stage in (*[stage for stage in Stage if stage is not Stage.UNKNOWN], Stage.UNKNOWN):
        count = stage_totals[stage].pair()
        stages.append(
            {
                "stage": stage,
                "entering": remaining if stage is not Stage.UNKNOWN else generated.pair(),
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
                "low_coverage": low_stage_coverage(unknown.rollouts, archived.rollouts),
            }
        )
    return {
        "generated": generated.pair(),
        "known": known,
        "trained": stage_totals[Stage.TRAINED].pair(),
        "token_coverage": token_coverage,
        "trainer_recorded": trainer_recorded,
        "yield": training_tokens / generated.tokens if known_yield else None,
        "stops": stops,
        "generation_timeout_reasons": sorted(_GENERATION_TIMEOUTS),
        "stages": stages,
        "steps": steps,
    }
