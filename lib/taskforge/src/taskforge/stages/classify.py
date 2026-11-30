# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Classify completed grades and solver slot outcomes using ``CAUSE_META``."""

import math

from rolloutengine.models import MAX_TURNS_STOP_REASON, TOTAL_TURN_TIMEOUT_STOP_REASON
from taskcompendium.grading_result import GradeResult, GradingFailure, Outcome
from taskcompendium.models import NoGrader, TaskSpec

from taskforge.effects.events import Resolved
from taskforge.effects.issues import Hold
from taskforge.models import Cause, grader_checks
from taskforge.resources.rollouts import GeneratedRollout, GradedTrial, HeldSlot, LimitedTrial, SlotOutcome


def grade_cause(grade: GradeResult, task: TaskSpec | None = None) -> Cause | None:
    """Return the failure ``Cause`` for ``grade``, or ``None`` if the grade is usable."""
    try:
        grader_checks(grade)
    except ValueError:
        return Cause.GRADER_INVALID_CHECKS
    if grade.status is Outcome.SUBMISSION_FAILURE:
        return None
    if grade.status is Outcome.GRADED:
        if grade.reward is None:
            return Cause.GRADER_MISSING_REWARD
        if not math.isfinite(grade.reward):
            return Cause.GRADER_INVALID_REWARD
        return None if grade.score_min <= grade.reward <= grade.score_max else Cause.GRADER_REWARD_RANGE
    if grade.status is Outcome.INVALID_TASK:
        return Cause.INVALID_TASK
    if grade.status is Outcome.UNAVAILABLE:
        return Cause.VERIFIER_SKIPPED if task is not None and isinstance(task.grader, NoGrader) else Cause.NO_GRADE
    return {
        GradingFailure.GRADER_TIMEOUT: Cause.GRADER_TIMEOUT,
        GradingFailure.TIMEOUT: Cause.GRADER_INFRA,
        GradingFailure.MISSING_REWARD: Cause.GRADER_MISSING_REWARD,
        GradingFailure.EMPTY_REWARD: Cause.GRADER_EMPTY_REWARD,
        GradingFailure.INVALID_REWARD: Cause.GRADER_INVALID_REWARD,
        GradingFailure.GRADER_EXIT: Cause.GRADER_EXECUTION,
        GradingFailure.EXECUTION: Cause.GRADER_INFRA,
        None: Cause.GRADER_INFRA,
    }[grade.failure]


def trial_cause(outcome: SlotOutcome, task: TaskSpec) -> Cause | None:
    """Classify a typed ``SlotOutcome`` into a ``Cause``, or ``None`` if cleanly graded."""
    if isinstance(outcome, HeldSlot):
        return Cause.HELD
    if isinstance(outcome, LimitedTrial):
        return outcome.limit
    stop = outcome.rollout.stop_reason
    if stop == TOTAL_TURN_TIMEOUT_STOP_REASON:
        return Cause.AGENT_TIMEOUT
    if stop == MAX_TURNS_STOP_REASON:
        return Cause.BUDGET_EXHAUSTED
    return grade_cause(outcome.grade, task)


def unsettled_grade(value: object) -> GradeResult | None:
    """Return a grade that can still hold validation or reopen its slot; limits and holds settle on their own."""
    if isinstance(value, GradedTrial):
        return value.grade
    return value if isinstance(value, GradeResult) else None


async def grader_infra_unavailable(event: Resolved[object]) -> None:
    """Observer that raises ``Hold`` when grading fails due to infrastructure unavailability."""
    grade = unsettled_grade(event.value)
    if grade is not None and grade_cause(grade) is Cause.GRADER_INFRA:
        raise Hold(grade.error or "Grader infrastructure unavailable")


def replayable_grade(event: Resolved[object]) -> bool:
    """Replay settled evidence and limits; re-evaluate slot holds and unavailable grader outcomes.

    A generation's inline grade and slot-local hold count too: caching them would replay a stale
    outage or refusal on every resume.
    """
    value = event.value
    if isinstance(value, GeneratedRollout) and value.held_reason is not None:
        return False
    if isinstance(value, HeldSlot):
        return False
    grade = value.grade if isinstance(value, GeneratedRollout) else unsettled_grade(value)
    return grade is None or grade_cause(grade) not in (Cause.GRADER_INFRA, Cause.NO_GRADE)
