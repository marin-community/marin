# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Answer conversions reject unusable rows and grade replies against the row's reference in process."""

import json

import pytest
from verifyit.spec import SchemaFormat

from taskcompendium.convert.answers import (
    EVIDENCE_PATH,
    exact_answer_task,
    ifeval_task,
    json_schema_task,
    math_answer_task,
    mcq_task,
    numeric_answer_task,
)
from taskcompendium.convert.code import python_reply
from taskcompendium.grading_result import Outcome
from taskcompendium.models import Boxed, ConversationTrace, GradingAttempt, PlainText, Source, TaskSpec
from taskcompendium.pipeline.answer_contract import answer_contract_check
from taskcompendium.pipeline.models import CheckStatus, ImportFailureKind, ImportRejection, RawRow
from taskcompendium.pipeline.verification import answer_event
from taskcompendium.runtime.resources import resource_bytes
from taskcompendium.runtime.task_grading import grade_task

ROW = RawRow("task", Source(dataset="fixture", revision="1", row="0", importer_revision="1"), {})
DEFECT, UNSUPPORTED = ImportFailureKind.SOURCE_DEFECT, ImportFailureKind.UNSUPPORTED
COUNT_SCHEMA = json.dumps({"type": "object", "required": ["count"], "properties": {"count": {"type": "integer"}}})


def reward(task: TaskSpec | ImportRejection, answer: str) -> float | None:
    assert isinstance(task, TaskSpec)
    result = grade_task(
        task, GradingAttempt(ConversationTrace(events=(*task.context.events, answer_event(task, answer))))
    )
    assert result.status in {Outcome.GRADED, Outcome.SUBMISSION_FAILURE}, result.error
    return result.reward


@pytest.mark.parametrize(
    "converted,kind,reason",
    [
        (math_answer_task(ROW, prompt=" ", answer="1", answer_format=PlainText()), DEFECT, "missing_prompt"),
        (math_answer_task(ROW, prompt="Add.", answer="", answer_format=PlainText()), DEFECT, "invalid_reference"),
        (
            math_answer_task(ROW, prompt="Solve.", answer=r"$\boxed{\epsilon \approx$", answer_format=PlainText()),
            DEFECT,
            "invalid_reference",
        ),
        (
            math_answer_task(ROW, prompt="Divide.", answer=r"\frac{1}{0}", answer_format=PlainText()),
            DEFECT,
            "invalid_reference",
        ),
        (
            numeric_answer_task(
                ROW, prompt="Add.", answer="seven", tolerance_abs=0, tolerance_rel=0, answer_format=PlainText()
            ),
            DEFECT,
            "invalid_reference",
        ),
        (
            numeric_answer_task(
                ROW, prompt="Add.", answer=None, tolerance_abs=0, tolerance_rel=0, answer_format=PlainText()
            ),
            DEFECT,
            "invalid_reference",
        ),
        (mcq_task(ROW, prompt="Pick.", answer="E", options=4, answer_format=PlainText()), DEFECT, "invalid_reference"),
        (mcq_task(ROW, prompt="Pick.", answer="AB", options=4, answer_format=PlainText()), DEFECT, "invalid_reference"),
        (
            exact_answer_task(ROW, prompt="Name it.", answers=(), ignore_case=False, answer_format=PlainText()),
            DEFECT,
            "invalid_reference",
        ),
        (
            exact_answer_task(
                ROW, prompt="Name it.", answers=("Paris", " "), ignore_case=False, answer_format=PlainText()
            ),
            DEFECT,
            "invalid_reference",
        ),
        (ifeval_task(ROW, prompt="Write.", constraints=()), UNSUPPORTED, "invalid_constraints"),
        (
            json_schema_task(
                ROW, prompt="Return JSON.", schema="", schema_format=SchemaFormat.JSON, answer_format=PlainText()
            ),
            DEFECT,
            "invalid_schema",
        ),
    ],
    ids=[
        "math_blank_prompt",
        "math_blank_reference",
        "math_unparseable_reference",
        "math_undefined_reference",
        "numeric_word_reference",
        "numeric_missing_reference",
        "mcq_key_beyond_options",
        "mcq_two_letter_key",
        "exact_no_answers",
        "exact_blank_answer",
        "ifeval_no_constraints",
        "schema_blank",
    ],
)
def test_unusable_rows_are_rejected_with_the_defect_named(converted, kind, reason):
    assert isinstance(converted, ImportRejection)
    assert (converted.kind, converted.reason) == (kind, reason)


@pytest.mark.parametrize(
    "answer",
    [
        r"67.\overline{3}",
        r"32 \text{ white}, 16 \text{ black}",
        r"x = \frac\pi 2 = 2",
        r"1$ + $2",
        r"C) \(2\) and A) \(3\).",
    ],
)
def test_math_partial_reference_is_rejected_during_conversion(answer):
    converted = math_answer_task(ROW, prompt="Solve.", answer=answer, answer_format=PlainText())
    assert isinstance(converted, ImportRejection)
    assert (converted.kind, converted.reason) == (DEFECT, "invalid_reference")


def test_math_choice_with_clock_time_accepts_the_label_and_literal_value():
    answer = r"\textbf{(C)}\ 8:00\text{ p.m.}"
    task = math_answer_task(ROW, prompt="What time is it?", answer=answer, answer_format=PlainText())

    assert reward(task, r"\boxed{C}") == 1.0
    assert reward(task, rf"\boxed{{{answer}}}") == 1.0
    assert reward(task, r"8:00 \text{ p.m.}") == 1.0
    assert reward(task, r"8:00\,\text{p.m.}") == 1.0
    assert reward(task, r"\boxed{(C) 9:00\text{ p.m.}}") == 0.0
    assert reward(task, r"\boxed{(B) 8:00\text{ p.m.}}") == 0.0


def test_math_choice_with_an_ordered_list_accepts_the_members_without_brackets():
    task = math_answer_task(ROW, prompt="Pick the ordered list.", answer="(C) [1, 2]", answer_format=PlainText())

    assert reward(task, r"\boxed{1, 2}") == 1.0
    assert reward(task, r"\boxed{2, 1}") == 0.0


def test_math_answer_declares_the_boxed_format_its_prompt_asks_for():
    """A prompt demanding ``\\boxed{}`` declares ``Boxed``, so admission keeps the row."""
    prompt = "Put your answer in \\boxed{}."
    task = math_answer_task(ROW, prompt=prompt, answer="5", answer_format=Boxed())

    assert isinstance(task, TaskSpec)
    assert answer_contract_check(task).status is CheckStatus.PASS
    assert reward(task, "Working: 2 + 3 = 5.\nSo \\boxed{5}.") == 1.0
    assert reward(task, "So \\boxed{6}.") == 0.0
    # Without the declaration the same prompt states a demand the plain-text default cannot meet.
    undeclared = math_answer_task(ROW, prompt=prompt, answer="5", answer_format=PlainText())
    assert isinstance(undeclared, TaskSpec)
    assert isinstance(undeclared.answer_format, PlainText)
    assert answer_contract_check(undeclared).status is CheckStatus.FAIL


@pytest.mark.parametrize(
    "task,answer,expected",
    [
        (
            math_answer_task(ROW, prompt="Half of one?", answer=r"\boxed{\frac{1}{2}}", answer_format=PlainText()),
            r"\boxed{\frac{1}{2}}",
            1.0,
        ),
        (
            math_answer_task(ROW, prompt="Half of one?", answer=r"\boxed{\frac{1}{2}}", answer_format=PlainText()),
            r"\boxed{\frac{1}{3}}",
            0.0,
        ),
        (
            math_answer_task(ROW, prompt="Solve.", answer=r"$\boxed{y=2x+1}$", answer_format=PlainText()),
            r"\boxed{y=2x+1}",
            1.0,
        ),
        # An ordered pair stays a tuple, so swapping its components is wrong.
        (math_answer_task(ROW, prompt="Solve.", answer="(1, 2)", answer_format=PlainText()), r"\boxed{(1, 2)}", 1.0),
        (math_answer_task(ROW, prompt="Solve.", answer="(1, 2)", answer_format=PlainText()), r"\boxed{(2, 1)}", 0.0),
        # Integers beyond float precision compare exactly.
        (
            numeric_answer_task(
                ROW,
                prompt="Count.",
                answer="12345678901234567891",
                tolerance_abs=0,
                tolerance_rel=0,
                answer_format=PlainText(),
            ),
            "12345678901234567891",
            1.0,
        ),
        (
            numeric_answer_task(
                ROW,
                prompt="Count.",
                answer="12345678901234567891",
                tolerance_abs=0,
                tolerance_rel=0,
                answer_format=PlainText(),
            ),
            "12345678901234567890",
            0.0,
        ),
        (
            numeric_answer_task(
                ROW, prompt="Count.", answer=7, tolerance_abs=0, tolerance_rel=0, answer_format=PlainText()
            ),
            "7",
            1.0,
        ),
        (mcq_task(ROW, prompt="Which? A. x B. y C. z D. w", answer="c", options=4, answer_format=PlainText()), "C", 1.0),
        (mcq_task(ROW, prompt="Which? A. x B. y C. z D. w", answer="c", options=4, answer_format=PlainText()), "B", 0.0),
        (
            exact_answer_task(ROW, prompt="Capital?", answers=("Paris",), ignore_case=True, answer_format=PlainText()),
            "paris",
            1.0,
        ),
        (
            exact_answer_task(ROW, prompt="Capital?", answers=("Paris",), ignore_case=False, answer_format=PlainText()),
            "paris",
            0.0,
        ),
        (
            json_schema_task(
                ROW,
                prompt="Return a count.",
                schema=COUNT_SCHEMA,
                schema_format=SchemaFormat.JSON,
                answer_format=PlainText(),
            ),
            '{"count": 3}',
            1.0,
        ),
        (
            json_schema_task(
                ROW,
                prompt="Return a count.",
                schema=COUNT_SCHEMA,
                schema_format=SchemaFormat.JSON,
                answer_format=PlainText(),
            ),
            '{"count": "three"}',
            0.0,
        ),
    ],
    ids=[
        "math_boxed_reference",
        "math_wrong_value",
        "math_boxed_equation_reference",
        "math_tuple",
        "math_swapped_tuple",
        "numeric_big_integer",
        "numeric_big_integer_off_by_one",
        "numeric_integer_reference",
        "mcq_lowercase_key",
        "mcq_wrong_letter",
        "exact_ignore_case",
        "exact_case_sensitive",
        "schema_valid",
        "schema_invalid",
    ],
)
def test_answer_tasks_grade_replies_against_the_row_reference(task, answer, expected):
    assert reward(task, answer) == expected


def test_evidence_stays_with_the_grader_and_out_of_the_solver_view():
    evidence = {"Equation": "( 3.0 + 4.0 )", "Type": "Addition"}
    task = numeric_answer_task(
        ROW,
        prompt="Aya has 3 apples and finds 4. How many?",
        answer="7",
        tolerance_abs=0,
        tolerance_rel=0,
        evidence=evidence,
        answer_format=PlainText(),
    )
    assert isinstance(task, TaskSpec)
    (stored,) = [resource for resource in task.resources.verifier if resource.path == EVIDENCE_PATH]
    assert json.loads(resource_bytes(stored)) == evidence
    assert task.resources.worker == task.resources.oracle == ()
    assert reward(task, "7") == 1.0


@pytest.mark.parametrize(
    "solution,reply",
    [
        ("print(int(input()) * 2)", "```python\nprint(int(input()) * 2)\n```"),
        (
            "Double the input.\n```python\nprint(int(input()) * 2)\n```",
            "Double the input.\n```python\nprint(int(input()) * 2)\n```",
        ),
        ("```python\nprint int(raw_input()) * 2\n```", None),
        ("if True:\n\tn = int(input())\n        print(n * 2)", None),
    ],
    ids=["python3", "python3_block_after_prose", "python2_print", "python2_tab_indentation"],
)
def test_python_reply_offers_a_source_solution_only_when_it_is_python3(solution, reply):
    assert python_reply(solution) == reply
