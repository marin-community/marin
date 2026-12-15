# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Immutable inputs and receipts for the four Difficulty stages."""

import math
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from typing import Any

from finestore.rl.difficulty import DifficultyGap, MeasurementStatus, _wilson_interval
from pydantic import BaseModel, ConfigDict
from rolloutengine.models import RolloutLimits
from shellbox.requirements import MachineRuntimeSpec
from taskcompendium.identity import canonical_sha256
from taskcompendium.task_key import TaskKey, format_task_key, parse_task_key

DEFAULT_PANEL_SAMPLE_SIZE = 100
DEFAULT_PANEL_SEED = 0


class TrialStatus(StrEnum):
    SCORED = "scored"
    INFRA_ERROR = "infra_error"
    INVALID_TASK = "invalid_task"


@dataclass(frozen=True)
class SourcePin:
    source_id: str
    tasks_uri: str
    tasks_sha256: str
    task_count: int


@dataclass(frozen=True)
class FrozenOrigin:
    snapshot_id: str
    protocol_id: str
    registry_revision: str
    queue_sha256: str | None


@dataclass(frozen=True)
class Panel:
    panel_id: str
    source_id: str
    tasks_sha256: str
    sample_size: int
    seed: int | None
    task_keys: tuple[TaskKey, ...]
    origin: FrozenOrigin | None = None

    def __post_init__(self) -> None:
        if self.seed is None and self.origin is None:
            raise ValueError("Only an imported frozen panel may have an unknown seed")
        if self.sample_size < 1 or not self.task_keys or len(self.task_keys) > self.sample_size:
            raise ValueError("A panel must contain between one and sample_size tasks")
        if len(set(self.task_keys)) != len(self.task_keys):
            raise ValueError("Duplicate panel task identity")
        if any(parse_task_key(format_task_key(key.source_id, key.task_id)) != key for key in self.task_keys):
            raise ValueError("Panel task identity must round-trip through the canonical TaskKey encoding")
        if any(key.source_id != self.source_id for key in self.task_keys):
            raise ValueError("Panel keys must belong to its source")


class RuntimeSettings(BaseModel):
    """Explicit execution budgets, applied without rewriting task environments."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    limits: RolloutLimits
    machine: MachineRuntimeSpec
    command_timeout: float | None
    judge_base_url: str | None = None
    judge_model: str | None = None


@dataclass(frozen=True)
class SolverConfig:
    solver_id: str
    model: str
    max_tokens: int
    temperature: float
    attempts: int
    protocol_id: str
    runtime: RuntimeSettings

    def __post_init__(self) -> None:
        if not self.solver_id or not self.model or min(self.max_tokens, self.attempts) < 1:
            raise ValueError("Solver identity, model, token budget and attempts are required")
        if not math.isfinite(self.temperature) or self.temperature < 0:
            raise ValueError("Temperature must be finite and nonnegative")

    @property
    def fingerprint(self) -> str:
        return canonical_sha256(
            self.request
            | {
                "attempts": self.attempts,
                "protocol_id": self.protocol_id,
                "runtime": self.runtime.model_dump(mode="json"),
            }
        )

    @classmethod
    def from_json(cls, value: dict[str, Any]) -> "SolverConfig":
        return cls(**(value | {"runtime": RuntimeSettings.model_validate(value["runtime"])}))

    def to_json(self) -> dict[str, Any]:
        return self.request | {
            "solver_id": self.solver_id,
            "attempts": self.attempts,
            "protocol_id": self.protocol_id,
            "runtime": self.runtime.model_dump(mode="json"),
        }

    @property
    def request(self) -> dict[str, Any]:
        return {"model": self.model, "max_tokens": self.max_tokens, "temperature": self.temperature}


@dataclass(frozen=True)
class Trial:
    panel_id: str
    task_key: TaskKey
    solver_id: str
    solver_fingerprint: str
    attempt_idx: int
    status: TrialStatus
    reward: float | None
    gap_reason: DifficultyGap | None
    trace_uri: str
    trace_sha256: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: int
    origin_attempt_id: str | None = None

    def validate(self) -> None:
        """Enforce the persistence contract even for untyped callers."""
        if not isinstance(self.task_key, TaskKey) or not isinstance(self.status, TrialStatus):
            raise ValueError("Trial requires canonical TaskKey and TrialStatus")
        if self.gap_reason is not None and not isinstance(self.gap_reason, DifficultyGap):
            raise ValueError("Unmapped DifficultyGap")
        if self.status is TrialStatus.SCORED:
            if self.reward is None or not math.isfinite(self.reward) or not 0 <= self.reward <= 1:
                raise ValueError("Scored trials require a finite normalized reward")
            if self.gap_reason is not None:
                raise ValueError("Scored trials cannot carry a gap")
        elif self.reward is not None or self.gap_reason is None:
            raise ValueError("Unscored trials require a typed gap and no reward")
        if min(self.attempt_idx, self.prompt_tokens, self.completion_tokens, self.latency_ms) < 0:
            raise ValueError("Trial counters cannot be negative")
        if not self.trace_uri or len(self.trace_sha256) != 64:
            raise ValueError("Every trial requires immutable trace evidence")


@dataclass(frozen=True)
class CellLease:
    panel_id: str
    solver_id: str
    run_id: str
    expires_at: datetime
    solver_fingerprint: str
    attempts: int


@dataclass(frozen=True)
class GapCount:
    reason: DifficultyGap
    count: int


class CellOrigin(StrEnum):
    CURRENT = "current"
    FROZEN_ARCHIVE = "frozen_archive"


@dataclass(frozen=True)
class Cell:
    protocol_id: str
    source_id: str
    solver: str
    selected_tasks: int
    scored_tasks: int
    scored_attempts: int
    solved_attempts: int
    invalid_attempts: int
    missing_attempts: int
    mean_reward: float | None
    gaps: tuple[GapCount, ...]
    updated_at: str | None
    recent_scored_attempts: int
    origin: CellOrigin = CellOrigin.CURRENT

    def to_json(self, registry_revision: str) -> dict[str, Any]:
        """Translate canonical measurement statuses to the live Atlas cell contract."""
        status = MeasurementStatus.PENDING
        if not self.missing_attempts:
            status = MeasurementStatus.MEASURED
        elif self.invalid_attempts == self.missing_attempts:
            status = MeasurementStatus.BLOCKED
        elif not self.scored_attempts and not self.gaps:
            status = MeasurementStatus.NOT_MEASURED
        if self.origin is CellOrigin.FROZEN_ARCHIVE:
            status = MeasurementStatus.NOT_MEASURED
        state = {
            MeasurementStatus.MEASURED: "MEASURED",
            MeasurementStatus.BLOCKED: "BLOCKED",
            MeasurementStatus.NOT_MEASURED: "NEEDS_ATTEMPTS",
            MeasurementStatus.PENDING: "PARTIAL" if self.scored_attempts else "NEEDS_ATTEMPTS",
        }[status]
        rate = self.solved_attempts / self.scored_attempts if self.scored_attempts else None
        interval = _wilson_interval(self.solved_attempts, self.scored_attempts) if self.scored_attempts else None
        return {
            "source_id": self.source_id,
            "solver": self.solver,
            "origin": self.origin.value,
            "protocol_id": self.protocol_id,
            "registry_revision": registry_revision,
            "state": state,
            "measurement_status": status.value,
            "measured": status is MeasurementStatus.MEASURED,
            "selected_tasks": self.selected_tasks,
            "scored_tasks": self.scored_tasks,
            "scored_attempts": self.scored_attempts,
            "solved_attempts": self.solved_attempts,
            "missing_attempts": self.missing_attempts,
            "pass_rate": rate,
            "mean_reward": self.mean_reward,
            "difficulty": 1 - rate if rate is not None else None,
            "wilson_95": interval.model_dump() if interval else None,
            "gaps": [{"reason": gap.reason.name, "count": gap.count} for gap in self.gaps],
            "updated_at": self.updated_at,
            "recent_scored_attempts": self.recent_scored_attempts,
        }
