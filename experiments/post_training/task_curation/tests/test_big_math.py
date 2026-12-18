# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Big-Math's verified closed-form answers grade in process through verifyit's math comparator."""

import json
from pathlib import Path

from taskcompendium.convert.answers import source_evidence
from taskcompendium.grading_result import Outcome
from taskcompendium.models import ConversationTrace, GradingAttempt, TaskSpec, TextMessage, judge_spec, verifyit_spec
from taskcompendium.pipeline.models import ImportRejection
from taskcompendium.runtime.task_grading import grade_task
from verifyit.spec import MathSpec, MathType

from experiments.post_training.task_curation.datasets import big_math
from experiments.post_training.task_curation.tests.conversion import convert_row, converted_task

RECIPE = big_math.sources()[0].config
NATIVE = json.loads((Path(__file__).parent / "fixtures/big_math_problem.json").read_text())


def task_of(native: dict) -> TaskSpec:
    return converted_task(RECIPE, native)


def rejection_of(native: dict) -> tuple[str, str]:
    result = convert_row(RECIPE, native)
    assert isinstance(result, ImportRejection), result
    return result.kind.value, result.reason


def reward(task: TaskSpec, content: str) -> float:
    attempt = GradingAttempt(
        ConversationTrace(events=(*task.context.events, TextMessage(role="assistant", content=content)))
    )
    result = grade_task(task, attempt)
    assert result.status == Outcome.GRADED, result
    return result.reward if result.reward is not None else 0.0


def prompt_of(task: TaskSpec) -> str:
    (event,) = task.context.events
    assert isinstance(event, TextMessage)
    return event.content


def test_the_verified_answer_is_the_comparator_reference_and_no_judge_is_bound():
    task = task_of(NATIVE)
    assert judge_spec(task.grader) is None
    spec = verifyit_spec(task.grader)
    assert isinstance(spec, MathSpec)
    assert (spec.expected, spec.math_type) == ("3", MathType.SCALAR)


def test_equivalent_notation_grades_correct_while_a_different_value_does_not():
    task = task_of(NATIVE)
    assert reward(task, r"The answer is $\frac{6}{2}$.") == 1.0
    assert reward(task, "3") == 1.0
    assert reward(task, "4") == 0.0


def test_proof_rows_drop_because_no_comparator_carries_a_proof():
    assert rejection_of({**NATIVE, "problem": "Prove that $n^2$ is nonnegative for every integer $n$."}) == (
        "unsupported",
        "unsupported_proof_contract",
    )
    assert rejection_of({**NATIVE, "answer": r"$3$ \blacksquare"}) == (
        "unsupported",
        "unsupported_proof_contract",
    )


def test_a_reference_the_comparator_cannot_parse_drops():
    assert rejection_of({**NATIVE, "answer": "???"}) == ("source_defect", "invalid_reference")


def test_contract_defects_fail_closed():
    assert rejection_of({**NATIVE, "problem": ""})[1] == "incomplete_big_math_contract"
    assert rejection_of({**NATIVE, "answer": None})[1] == "incomplete_big_math_contract"
    assert rejection_of({**NATIVE, "domain": "not-a-list"})[1] == "incomplete_big_math_contract"
    assert rejection_of({**NATIVE, "llama8b_solve_rate": "0.5"})[1] == "incomplete_big_math_contract"
    assert rejection_of({"problem": NATIVE["problem"]})[1] == "incomplete_big_math_contract"


def test_difficulty_metadata_stays_in_verifier_evidence_and_out_of_the_prompt():
    task = task_of(NATIVE)
    assert prompt_of(task) == NATIVE["problem"]
    assert source_evidence(task)["llama8b_solve_rate"] == 0.37
    assert task.labels["native_source"] == "number_theory"
    assert task.labels["domain"] == "Mathematics,Number Theory"


def test_answers_written_through_a_wrong_escape_grade_correct_replies():
    # "\text" read as a string escape: a tab followed by "ext", also at the start where the strip would eat the tab.
    task = task_of({**NATIVE, "answer": "8 \text{ feet}"})
    assert verifyit_spec(task.grader).expected == r"8 \text{ feet}"
    assert reward(task, r"\boxed{8}") == 1.0
    assert verifyit_spec(task_of({**NATIVE, "answer": "\text{(B)}"}).grader).expected == r"\text{(B)}"
    # "\frac" read as a string escape: a form feed followed by "rac", which the comparator cannot parse.
    assert verifyit_spec(task_of({**NATIVE, "answer": "-\frac{1}{2}"}).grader).expected == r"-\frac{1}{2}"
    # A command written with its backslash escaped.
    task = task_of({**NATIVE, "answer": r"-2 \\text{ or } 1"})
    assert verifyit_spec(task.grader).expected == r"-2 \text{ or } 1"
    assert reward(task, r"\boxed{-2 \text{ or } 1}") == 1.0


def test_breaks_and_indentation_before_a_letter_are_kept_as_written():
    matrix = r"\begin{pmatrix} 1 \\ 2 \end{pmatrix}"
    assert verifyit_spec(task_of({**NATIVE, "answer": matrix}).grader).expected == matrix
    for answer in (
        "\\begin{cases}\nx=1 \\\\\ny=-1\n\\end{cases}",
        r"\left\{\begin{array}{l}x = 4 \\y = -3\end{array}\right.",
        "\\cos 2\\alpha = 1 - 2k^2\n\tsin 2\\alpha = 2k^2 - 1",
    ):
        assert big_math.repaired_answer(answer) == answer
    # A tab between words is whitespace, not a command's lost backslash.
    task = task_of({**NATIVE, "answer": "x =\ty + 1"})
    assert verifyit_spec(task.grader).expected == "x =\ty + 1"
    assert reward(task, r"\boxed{x = y + 1}") == 1.0
    # An answer escaped twice has every backslash doubled, its row breaks included.
    assert big_math.repaired_answer(r"\\begin{cases} x=1 \\\\ y=2 \\end{cases}") == (
        r"\begin{cases} x=1 \\ y=2 \end{cases}"
    )
