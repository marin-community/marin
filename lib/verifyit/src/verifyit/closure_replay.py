# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Replay diagnostics for the closure compiler over recorded trajectories."""

import hashlib
import inspect
from collections import Counter
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Protocol

from verifyit.closure_compiler import FailureClass, StructuralViolation, compile_structure, localize_sampled_tokens


class ReplayWeights(Protocol):
    """The closure weights a replay charges with: a capped per-error penalty."""

    max_penalty: float

    def weight(self, error: StructuralViolation) -> float: ...


@dataclass(frozen=True)
class ReplayTurn:
    text: str
    token_ids: tuple[int, ...]
    stop_reason: str
    tools: tuple[dict[str, Any], ...]
    submission_schema: dict[str, Any] | None
    prompt_closer: str | None = None


@dataclass(frozen=True)
class ReplayTrajectory:
    identity: str
    passed: bool | None
    turns: tuple[ReplayTurn, ...]


class ReplayOutcome(str, Enum):
    PASSED = "passed"
    FAILED = "failed"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class ReplayRow:
    id: str
    outcome: ReplayOutcome
    classes: dict[str, int]
    exact_tokens: bool
    diagnostic_mass: float
    realized_penalty: float
    localized_violations: int
    total_turns: int
    advertised_schema_turns: int
    unknown_stop_turns: int


def _replay_trajectory(trajectory: ReplayTrajectory, tokenizer, weights: Any) -> ReplayRow:
    errors: list[StructuralViolation] = []
    located = []
    for turn in trajectory.turns:
        compiled = compile_structure(
            turn.text,
            turn.stop_reason,
            tools=turn.tools,
            submission_schema=turn.submission_schema,
            prompt_reasoning_closer=turn.prompt_closer,
        )
        errors.extend(compiled)
        located.extend(localize_sampled_tokens(compiled, turn.token_ids, tokenizer))
    has_exact_tokens = bool(trajectory.turns) and all(turn.token_ids for turn in trajectory.turns)
    outcome = (
        ReplayOutcome.UNKNOWN
        if trajectory.passed is None
        else ReplayOutcome.PASSED if trajectory.passed else ReplayOutcome.FAILED
    )
    classes = Counter()
    for error in errors:
        classes[str(int(error.failure_class))] += 1
        if error.raw_json and error.failure_class != FailureClass.RAW_JSON:
            classes[str(FailureClass.RAW_JSON.value)] += 1
    mass = min(weights.max_penalty, sum(weights.weight(error) for error in errors))
    return ReplayRow(
        id=trajectory.identity,
        outcome=outcome,
        classes=dict(classes),
        exact_tokens=has_exact_tokens,
        diagnostic_mass=mass,
        realized_penalty=mass if trajectory.passed is False and has_exact_tokens else 0.0,
        localized_violations=len(located),
        total_turns=len(trajectory.turns),
        advertised_schema_turns=sum(bool(turn.tools or turn.submission_schema is not None) for turn in trajectory.turns),
        unknown_stop_turns=sum(turn.stop_reason == "unknown" for turn in trajectory.turns),
    )


def replay(trajectories: Iterator[ReplayTrajectory], tokenizer, weights: Any) -> dict[str, Any]:
    rows = [_replay_trajectory(trajectory, tokenizer, weights) for trajectory in trajectories]
    counts = {outcome: Counter() for outcome in ReplayOutcome}
    for row in rows:
        counts[row.outcome].update(row.classes)
    schema_turns = sum(row.advertised_schema_turns for row in rows)
    schema_failures = counts[ReplayOutcome.FAILED][str(FailureClass.SCHEMA.value)]
    raw_failures = counts[ReplayOutcome.FAILED][str(FailureClass.RAW_JSON.value)]
    return {
        "weights": asdict(weights),
        "counts": {key: dict(value) for key, value in counts.items()},
        "trajectories": [asdict(row) for row in rows],
        "total_turns": sum(row.total_turns for row in rows),
        "advertised_schema_turns": schema_turns,
        "unknown_stop_turns": sum(row.unknown_stop_turns for row in rows),
        "exact_token_trajectories": sum(row.exact_tokens for row in rows),
        "trajectory_counts": dict(Counter(row.outcome for row in rows)),
        "false_positive_trajectories": sum(row.outcome == ReplayOutcome.PASSED and bool(row.classes) for row in rows),
        "penalty_mean": sum(row.realized_penalty for row in rows) / len(rows) if rows else 0.0,
        "penalty_max": max((row.realized_penalty for row in rows), default=0.0),
        "compiler_sha256": hashlib.sha256(Path(inspect.getfile(compile_structure)).read_bytes()).hexdigest(),
        "class_3_nonzero": schema_failures > 0,
        "class_4_nonzero": raw_failures > 0,
        "mix_lock_supported": schema_turns > 0 and schema_failures > 0 and raw_failures > 0,
    }
