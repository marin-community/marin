# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""POLARIS per-answer-type contracts: each reference selects its grader, and drops are counted."""

import pytest
from taskcompendium.grading_result import Outcome
from taskcompendium.models import (
    Boxed,
    ConversationTrace,
    GradingAttempt,
    PlainText,
    TaskSpec,
    TextMessage,
)
from taskcompendium.pipeline.models import ImportRejection
from taskcompendium.runtime.task_grading import grade_task

from experiments.post_training.task_curation.datasets.polaris.tasks import sources
from experiments.post_training.task_curation.tests.conversion import convert_row, converted_task

RECIPE = sources()[0].config

AMC_PROBLEM = (
    "Six rectangles each with a common base width of $2$ have lengths of $1, 4, 9, 16, 25$, and $36$. "
    "What is the sum of the areas of the six rectangles?\n"
    r"$\textbf{(A) }91\qquad\textbf{(B) }93\qquad\textbf{(C) }162\qquad\textbf{(D) }182\qquad \textbf{(E) }202$"
)


def convert(row: dict) -> object:
    return convert_row(RECIPE, row)


def task_of(row: dict) -> TaskSpec:
    return converted_task(RECIPE, row)


def rejection_of(row: dict) -> tuple[str, str]:
    result = convert(row)
    assert isinstance(result, ImportRejection), result
    return result.kind.value, result.reason


def prompt_of(task: TaskSpec) -> str:
    event = task.context.events[0]
    assert isinstance(event, TextMessage)
    return event.content


def reply_reward(task: TaskSpec, content: str) -> float:
    attempt = GradingAttempt(
        ConversationTrace(events=(*task.context.events, TextMessage(role="assistant", content=content)))
    )
    result = grade_task(task, attempt)
    assert result.status == Outcome.GRADED, result
    return result.reward if result.reward is not None else 0.0


def test_math_reference_declares_boxed_and_grades_boxed_values():
    task = task_of({"problem": "Compute the area.", "answer": r"\frac{1}{2}", "difficulty": "3/8"})
    assert isinstance(task.answer_format, Boxed)
    assert reply_reward(task, r"The area is $\boxed{\frac{1}{2}}$.") == 1.0
    assert reply_reward(task, r"$\boxed{\frac{1}{3}}$") == 0.0


@pytest.mark.parametrize(
    "candidate,expected",
    [
        (r"\boxed{soccer}", 1.0),
        (r"\boxed{Soccer}", 1.0),
        (r"\boxed{football}", 0.0),
    ],
)
def test_word_reference_grades_exact_text(candidate, expected):
    task = task_of({"problem": "Who wrote the textbook?", "answer": "soccer"})
    assert isinstance(task.answer_format, Boxed)
    assert reply_reward(task, candidate) == expected


def test_punctuated_name_stays_a_word_reference_not_a_choice():
    task = task_of({"problem": "Who pioneered dynamic programming?", "answer": "D. E. Knuth"})
    assert isinstance(task.answer_format, Boxed)
    assert reply_reward(task, r"\boxed{D. E. Knuth}") == 1.0


def test_choice_reference_grades_option_letters_and_option_text():
    task = task_of({"problem": AMC_PROBLEM, "answer": r"\textbf{(D)}~182"})
    assert isinstance(task.answer_format, PlainText)
    assert "Return one option letter from A through E." in prompt_of(task)
    assert reply_reward(task, "Answer: D") == 1.0
    assert reply_reward(task, "182") == 1.0
    assert reply_reward(task, "(D) 182") == 1.0
    assert reply_reward(task, "Answer: B") == 0.0
    assert reply_reward(task, "93") == 0.0


def test_several_values_grade_as_an_unordered_boxed_set():
    task = task_of({"problem": "Find both primes.", "answer": "31 and 43"})
    assert isinstance(task.answer_format, Boxed)
    assert reply_reward(task, r"\boxed{31, 43}") == 1.0
    assert reply_reward(task, r"\boxed{43, 31}") == 1.0
    assert reply_reward(task, r"The primes are $43$ and $31$: $\boxed{43, 31}$") == 1.0
    assert reply_reward(task, r"\boxed{31, 47}") == 0.0


def test_several_values_with_numeric_equivalents_stay_correct():
    task = task_of({"problem": "Solve for x.", "answer": r"\frac{1}{2} or x=3"})
    assert reply_reward(task, r"\boxed{0.5, 3}") == 1.0
    assert reply_reward(task, r"\boxed{3, \frac{1}{2}}") == 1.0


def test_prose_several_values_reference_drops_as_a_source_defect():
    kind, reason = rejection_of({"problem": "Describe.", "answer": r"KL = MN \text{ and } KL \perp MN"})
    assert (kind, reason) == ("source_defect", "invalid_reference")


@pytest.mark.parametrize(
    "row,kind,reason",
    [
        (
            {"problem": "Prove the identity.", "answer": r"a^2 = b^2 + c^2 \square"},
            "unsupported",
            "unsupported_proof_contract",
        ),
        (
            {"problem": "Find the gcd.", "answer": r"3 \text{ if } 3\mid n, \text{ else } 1"},
            "unsupported",
            "unsupported_piecewise_reference",
        ),
        ({"problem": "Simplify.", "answer": r"^2+b^2+^2<2(1-abc)"}, "source_defect", "invalid_reference"),
        ({"problem": "Solve.", "answer": ""}, "source_defect", "missing_prompt_or_reference"),
        ({"problem": "Choose.", "answer": r"\textbf{(D)}~182"}, "unsupported", "unsupported_choice_reference"),
    ],
)
def test_uncarriable_references_drop_with_recorded_reasons(row, kind, reason):
    assert rejection_of(row) == (kind, reason)


def test_choice_reference_with_mismatched_option_text_drops():
    row = {"problem": AMC_PROBLEM, "answer": r"\textbf{(D)}~93"}
    assert rejection_of(row) == ("source_defect", "choice_reference_mismatch")


def test_reference_and_option_text_agree_after_latex_normalization():
    task = task_of({"problem": AMC_PROBLEM, "answer": r"\textbf{(D)}\ 182"})
    assert reply_reward(task, "Answer: D") == 1.0


def test_version_binds_the_retained_release_qualification():
    """The converter version must match what the retained release was measured under.

    The per-answer-type converter lands with the version pinned to the retained
    release's measured qualification: the registry's census, dedup and retained
    receipts bind ``2026.11.16.1``, and bumping the version without registering
    the reconversion's fresh receipts makes every ``all_sources()`` path fail at
    the landed tip (the LeetCode repair's lesson). The bump lands together with
    the v6 population's fresh registration, which updates this assertion with
    the new measured version.
    """
    assert RECIPE.version == "2026.11.16.1"
