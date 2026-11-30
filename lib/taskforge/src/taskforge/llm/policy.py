# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Sampling and retry policies for model calls."""

import math
from dataclasses import dataclass
from enum import StrEnum

type WireMessage = dict[str, object]


class ReasoningEffort(StrEnum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


@dataclass(frozen=True, slots=True)
class LLMPolicy:
    """Sampling settings; ``max_tokens=None`` leaves output capacity to the endpoint."""

    max_tokens: int | None = None
    reasoning_effort: ReasoningEffort = ReasoningEffort.HIGH
    temperature: float = 1.0
    top_p: float = 0.95

    def template_kwargs(self) -> dict[str, object]:
        return {"reasoning_effort": str(self.reasoning_effort)}

    def sampling_params(self) -> dict[str, float]:
        return {"temperature": self.temperature, "top_p": self.top_p}


@dataclass(frozen=True, slots=True)
class RetryPolicy:
    """Availability window, backoff schedule, and optional sustained-generation ``time_limit``."""

    unavailable_wait: float
    backoff_initial: float
    backoff_maximum: float
    backoff_factor: float
    time_limit: float | None = None

    def __post_init__(self) -> None:
        if not 0 < self.unavailable_wait < math.inf:
            raise ValueError(f"unavailable_wait must be positive and finite, got {self.unavailable_wait}")
        if self.backoff_initial <= 0 or self.backoff_maximum < self.backoff_initial or self.backoff_factor < 1.0:
            raise ValueError("backoff settings must satisfy 0 < initial <= maximum and factor >= 1")
        if self.time_limit is not None and not 0 < self.time_limit < math.inf:
            raise ValueError(f"time_limit must be positive and finite, got {self.time_limit}")
