from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from rltypes.grading import GradeResult, Outcome
from rltypes.rollouts import ModelTurn


def _normalize_finite(value: float, *, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{field_name} must be a finite number")
    numeric = float(value)
    if not math.isfinite(numeric):
        raise ValueError(f"{field_name} must be finite")
    return numeric


def _optional_finite(value: float | None, *, field_name: str) -> float | None:
    return None if value is None else _normalize_finite(value, field_name=field_name)


def verification_status(grade: GradeResult) -> str:
    """Map a GradeResult's Outcome to the persisted SkyRL verification status vocabulary."""
    if grade.is_scored:
        return "verified"
    if grade.status is Outcome.SKIPPED:
        return "skipped"
    if grade.status is Outcome.UNAVAILABLE:
        return "unavailable"
    return "error"


def persisted_verification(grade: GradeResult) -> dict[str, Any]:
    """Serialize a GradeResult into the persisted SkyRL verification record shape."""
    return {
        "status": verification_status(grade),
        "score": grade.reward,
        "passed": grade.passed,
        "reason": grade.error,
        "diagnostics": dict(grade.diagnostics),
        "score_min": grade.score_min,
        "score_max": grade.score_max,
    }


def normalized_verifier_score(result: GradeResult) -> float:
    """Scale a scored grade to [0, 1] using its declared native bounds."""
    if not result.is_scored or result.reward is None:
        raise ValueError("A scored grade is required for normalization")
    minimum, maximum = result.score_min, result.score_max
    return min(1.0, max(0.0, (result.reward - minimum) / (maximum - minimum)))


@dataclass(frozen=True)
class RewardResult:
    """Raw verifier outcome and the reward channels derived from it."""

    unshaped_reward: float | None
    optimization_reward: float
    token_rewards: tuple[float, ...] | None = None
    components: Mapping[str, float] = field(default_factory=dict)
    token_credit: tuple[float, ...] | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "unshaped_reward",
            _optional_finite(self.unshaped_reward, field_name="unshaped_reward"),
        )
        object.__setattr__(
            self,
            "optimization_reward",
            _normalize_finite(self.optimization_reward, field_name="optimization_reward"),
        )
        if self.token_rewards is not None:
            object.__setattr__(
                self,
                "token_rewards",
                tuple(
                    _normalize_finite(value, field_name=f"token_rewards[{index}]")
                    for index, value in enumerate(self.token_rewards)
                ),
            )
        object.__setattr__(
            self,
            "components",
            {
                name: _normalize_finite(value, field_name=f"components[{name!r}]")
                for name, value in self.components.items()
            },
        )
        if self.token_credit is not None:
            object.__setattr__(
                self,
                "token_credit",
                tuple(
                    _normalize_finite(value, field_name=f"token_credit[{index}]")
                    for index, value in enumerate(self.token_credit)
                ),
            )

    def validate_for(self, turn: ModelTurn) -> None:
        """Validate reward channels that depend on the associated turn."""
        if self.token_credit is not None:
            if len(self.token_credit) != len(turn.response_token_ids):
                raise ValueError("token_credit must align with response_token_ids")
        if self.token_rewards is not None:
            if len(self.token_rewards) != len(turn.response_token_ids):
                raise ValueError("token_rewards must align with response_token_ids")

    def to_trainer_reward(self) -> float | list[float]:
        """Return the legacy scalar or token-list trainer transport."""
        return self.optimization_reward if self.token_rewards is None else list(self.token_rewards)


@dataclass(frozen=True)
class TrainingDisposition:
    """Whether a trajectory contributes tokens and group-baseline statistics."""

    loss_eligible: bool
    baseline_eligible: bool
    reason: str
    exception_type: str | None = None

    def __post_init__(self) -> None:
        if not self.reason:
            raise ValueError("training disposition requires a reason")

    @classmethod
    def train(cls, reason: str = "verified") -> "TrainingDisposition":
        return cls(loss_eligible=True, baseline_eligible=True, reason=reason)

    @classmethod
    def mask(cls, reason: str, *, exception_type: str | None = None) -> "TrainingDisposition":
        return cls(
            loss_eligible=False,
            baseline_eligible=False,
            reason=reason,
            exception_type=exception_type,
        )
