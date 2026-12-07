# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Per-task math-grader reply QC (PR #12956 protocol) for Atlas v2 qc_drop.

Evaluates in-process Verifyit math tasks with per-task control replies — empty
reply, boxed reference, equivalent respelling / anchored sentence variant,
scalar perturbation, and last-user-message prompt echo — delegating directly to
``taskcompendium.pipeline.verification.math_answer_controls`` when PR #12956 is
present and falling back to the identical protocol otherwise.
"""

import re
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass
from typing import NamedTuple

import taskcompendium.pipeline.verification as tc_verification
from taskcompendium.models import (
    CONVERSATION_ANSWERS,
    EnvironmentRequirements,
    TextMessage,
    VerifyitGrader,
    verifyit_spec,
)
from taskcompendium.models import TaskSpec as TaskCompendiumSpec
from taskcompendium.pipeline.models import REJECTING_CHECK_STATUSES
from taskcompendium.pipeline.verification import answer_checks
from taskcompendium.task_key import format_task_key
from verifyit.grade import positive_candidate
from verifyit.modes.extract import collapse_whitespace, strip_math_delimiters
from verifyit.modes.grade_math import math_reference_choice
from verifyit.spec import MathProfile, MathSpec, MathType

from experiments.post_training.atlas_v2.models import TASKCOMPENDIUM_SPEC_KEY, TaskSpec

PLAIN_DECIMAL = r"[+-]?(?:[0-9]+(?:\.[0-9]+)?|\.[0-9]+)"
COEFFICIENT_RADICAL = re.compile(rf"({PLAIN_DECIMAL})\s*\\sqrt\{{(?:[2-9]|[1-9][0-9]+)\}}")
LATEX_FRACTION = re.compile(r"\\frac(?![A-Za-z])")


class AnswerControl(NamedTuple):
    """An answer submission and the reward it should earn."""

    name: str
    answer: str
    expected_reward: float


type _MathControlsFn = Callable[[TaskCompendiumSpec, MathSpec], Iterable[tuple[str, str, float]]]


@dataclass(frozen=True)
class MathGraderTaskFailure:
    """One math task that failed one or more PR #12956 per-task reply checks."""

    task_key: str
    task_id: str
    failed_checks: tuple[str, ...]
    details: tuple[str, ...]


@dataclass(frozen=True)
class MathGraderQcReport:
    """Summary of per-task math-grader reply checks over a source's tasks."""

    source_id: str
    checked_math_tasks: int
    skipped_non_math_tasks: int
    failures: tuple[MathGraderTaskFailure, ...]

    @property
    def dropped_task_keys(self) -> list[str]:
        return sorted(f.task_key for f in self.failures)

    @property
    def check_failure_counts(self) -> dict[str, int]:
        counts: Counter[str] = Counter()
        for failure in self.failures:
            for check_name in failure.failed_checks:
                counts[check_name] += 1
        return dict(sorted(counts.items()))


def _math_perturbation(verifier: MathSpec, expected: str) -> str | None:
    if verifier.math_type is not MathType.SCALAR or verifier.allow_additive_constant:
        return None
    if re.fullmatch(PLAIN_DECIMAL, expected) and expected.strip("+-0."):
        return rf"{expected}\sqrt{{3}}"
    # A nonzero coefficient times a square root greater than one differs from the coefficient.
    if (radical := COEFFICIENT_RADICAL.fullmatch(expected)) and radical[1].strip("+-0."):
        return radical[1]
    return None


def _fallback_math_answer_controls(task: TaskCompendiumSpec, verifier: MathSpec) -> Iterator[AnswerControl]:
    """Build PR #12956 math replies and expected rewards from the reference and last user message."""
    reference = positive_candidate(verifier)
    assert reference is not None
    yield AnswerControl(name="empty", answer="", expected_reward=0.0)
    yield AnswerControl(name="reference", answer=reference, expected_reward=1.0)

    expected = strip_math_delimiters(verifier.expected)
    respelled = LATEX_FRACTION.sub(lambda _: r"\dfrac", expected)
    if verifier.profile is MathProfile.ANCHORED:
        choice = math_reference_choice(respelled)
        value = choice[1] if choice is not None else respelled
        yield AnswerControl(
            name="reference_variant",
            answer=f"The answer is {collapse_whitespace(value)}.",
            expected_reward=1.0,
        )
    elif respelled != expected:
        yield AnswerControl(name="reference_variant", answer=rf"\boxed{{{respelled}}}", expected_reward=1.0)

    perturbed = _math_perturbation(verifier, expected)
    if perturbed is not None:
        yield AnswerControl(name="perturbed", answer=rf"\boxed{{{perturbed}}}", expected_reward=0.0)
        if verifier.profile is MathProfile.ANCHORED:
            yield AnswerControl(name="unboxed_perturbed", answer=f"The answer is {perturbed}.", expected_reward=0.0)

    for event in reversed(task.context.events):
        if isinstance(event, TextMessage) and event.role == "user":
            yield AnswerControl(name="prompt_echo", answer=event.content, expected_reward=0.0)
            break


def math_answer_controls(task: TaskCompendiumSpec, verifier: MathSpec) -> tuple[tuple[str, str, float], ...]:
    """Return PR #12956 per-task math control replies, preferring upstream taskcompendium when present."""
    upstream: _MathControlsFn | None = getattr(tc_verification, "math_answer_controls", None)
    controls_fn = upstream if upstream is not None else _fallback_math_answer_controls
    return tuple((name, answer, expected) for name, answer, expected in controls_fn(task, verifier))


def evaluate_math_grader_replies(
    *,
    source_id: str,
    tasks: Sequence[TaskSpec],
) -> MathGraderQcReport:
    """Run PR #12956 per-task math-grader reply checks over eligible in-process math tasks.

    Non-math tasks, tasks without a serialized TaskCompendium spec, and tasks requiring an
    isolated/remote grading environment are skipped without failing. Eligible math tasks whose
    grader fails any control check (rejects a valid reference/variant or rewards an empty,
    perturbed, or prompt-echo reply) are recorded as failures for ``qc_drop``.
    """
    checked = 0
    skipped = 0
    failures: list[MathGraderTaskFailure] = []

    for task in tasks:
        raw_spec = task.grader_config.get(TASKCOMPENDIUM_SPEC_KEY)
        if not isinstance(raw_spec, dict):
            skipped += 1
            continue

        tc_spec = TaskCompendiumSpec.model_validate(raw_spec)
        grader = tc_spec.grader
        if (
            not isinstance(grader, VerifyitGrader)
            or grader.placement is not None
            or tc_spec.environment_requirements != EnvironmentRequirements()
            or tc_spec.answer_type not in CONVERSATION_ANSWERS
        ):
            skipped += 1
            continue

        try:
            verifier = verifyit_spec(grader)
        except ValueError as exc:
            checked += 1
            failures.append(
                MathGraderTaskFailure(
                    task_key=format_task_key(source_id, task.task_id),
                    task_id=task.task_id,
                    failed_checks=("check:verifier_contract",),
                    details=(str(exc),),
                )
            )
            continue

        if not isinstance(verifier, MathSpec):
            skipped += 1
            continue

        checked += 1
        controls = math_answer_controls(tc_spec, verifier)
        checks = answer_checks(tc_spec, controls)
        rejected = [check for check in checks if check.status in REJECTING_CHECK_STATUSES]
        if rejected:
            failures.append(
                MathGraderTaskFailure(
                    task_key=format_task_key(source_id, task.task_id),
                    task_id=task.task_id,
                    failed_checks=tuple(f"check:{check.check}" for check in rejected),
                    details=tuple(check.detail for check in rejected),
                )
            )

    return MathGraderQcReport(
        source_id=source_id,
        checked_math_tasks=checked,
        skipped_non_math_tasks=skipped,
        failures=tuple(failures),
    )
