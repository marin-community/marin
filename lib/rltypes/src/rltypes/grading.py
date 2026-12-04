# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Shared grading outcomes, failures, and serialized grade models."""

from dataclasses import dataclass, field
from enum import StrEnum
from types import MappingProxyType
from typing import Any, Literal

from pydantic import BaseModel

from rltypes.task_errors import (
    REWARD_FILE_EMPTY_ERROR,
    REWARD_FILE_NOT_FOUND_ERROR,
    VERIFIER_OUTPUT_PARSE_ERROR,
    VERIFIER_RUNTIME_ERROR,
    VERIFIER_TIMEOUT_ERROR,
    ErrorIdentity,
)

GRADING_DURATION_SECONDS = "grading_duration_seconds"
GRADING_FAILURE = "grading_failure"


class Outcome(StrEnum):
    GRADED = "graded"
    SUBMISSION_FAILURE = "submission_failure"
    INVALID_TASK = "invalid_task"
    INFRA_ERROR = "infra_error"
    UNAVAILABLE = "unavailable"


class GradingFailure(StrEnum):
    TIMEOUT = "timeout"
    MISSING_REWARD = "missing_reward"
    EMPTY_REWARD = "empty_reward"
    INVALID_REWARD = "invalid_reward"
    EXECUTION = "execution"
    GRADER_EXIT = "grader_exit"
    GRADER_TIMEOUT = "grader_timeout"
    VERIFIER_DEADLINE = "verifier_deadline"
    """Grading, from output capture through the verifier, outlasted the engine's verifier deadline."""


class GradeVerdict(StrEnum):
    PASS = "pass"
    FAIL = "fail"
    NOT_REPORTED = "not_reported"


class CapturedStream(BaseModel):
    text: str
    truncated: bool


class GraderProcess(BaseModel):
    """The grader process outcome and the bounded evidence from each stream."""

    exit_reason: Literal["exited", "timed_out"] | None = None
    exit_code: int | None = None
    stdout: CapturedStream | None = None
    stderr: CapturedStream | None = None


class GraderSource(StrEnum):
    """The stage that produced a grading result or prevented grading."""

    OUTPUT_CAPTURE = "output_capture"
    SUBMISSION_VALIDATION = "submission_validation"
    TASK_GRADING = "task_grading"
    HARNESS = "harness"
    EPISODE = "episode"
    GROUP_GRADER = "group_grader"


class RolloutGrade(BaseModel):
    """One grader's outputs for a rollout or a specific model response."""

    source: GraderSource
    status: Outcome
    score: float | None
    verdict: GradeVerdict
    score_min: float | None = None
    score_max: float | None = None
    failure: GradingFailure | None = None
    reason: str | None = None
    detail_json: str | None = None
    diagnostics_json: str | None = None
    duration_seconds: float | None = None
    process: GraderProcess | None = None


@dataclass(frozen=True)
class GradeResult:
    status: Outcome
    reward: float | None
    error: str | None = None
    detail: dict | None = None
    passed: bool | None = None
    diagnostics: dict[str, Any] = field(default_factory=dict)
    failure: GradingFailure | None = None
    score_min: float = 0.0
    score_max: float = 1.0
    verifier_setup_seconds: float = 0.0


_GRADING_ERROR_TYPES = MappingProxyType(
    {
        GradingFailure.TIMEOUT: VERIFIER_TIMEOUT_ERROR,
        GradingFailure.MISSING_REWARD: REWARD_FILE_NOT_FOUND_ERROR,
        GradingFailure.EMPTY_REWARD: REWARD_FILE_EMPTY_ERROR,
        GradingFailure.INVALID_REWARD: VERIFIER_OUTPUT_PARSE_ERROR,
        GradingFailure.EXECUTION: VERIFIER_RUNTIME_ERROR,
        GradingFailure.GRADER_EXIT: VERIFIER_RUNTIME_ERROR,
        GradingFailure.GRADER_TIMEOUT: VERIFIER_TIMEOUT_ERROR,
        GradingFailure.VERIFIER_DEADLINE: VERIFIER_TIMEOUT_ERROR,
    }
)


def grading_failure_identity(grade: GradeResult) -> ErrorIdentity | None:
    """Synthesize an identity for an INFRA_ERROR grade."""
    if grade.status is not Outcome.INFRA_ERROR:
        return None
    exception_type = VERIFIER_RUNTIME_ERROR if grade.failure is None else _GRADING_ERROR_TYPES[grade.failure]
    return ErrorIdentity(exception_type=exception_type)
