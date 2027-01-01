# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""HARDMath references come from the printed question, and unusable rows are refused."""

from typing import cast

import pytest
from taskcompendium.convert.answers import source_evidence
from taskcompendium.models import ConversationTrace, GradingAttempt, TaskSpec, TextMessage
from taskcompendium.pipeline.models import ImportFailureKind, ImportRejection
from taskcompendium.runtime.task_grading import grade_task

from experiments.post_training.task_curation.datasets.skyrl import hardmath
from experiments.post_training.task_curation.pipeline import CurationRecipe
from experiments.post_training.task_curation.tests.conversion import convert_row, converted_task

RECIPE = cast(CurationRecipe, hardmath.sources()[0].config)

INTEGRAL_QUESTION = (
    r"Consider the integral $I(\epsilon) = \int_0^{96.00} \frac{1}{\epsilon + 7.0 x^{8.0}} dx$. "
    r"Develop analytical formulas that approximate $I(\epsilon)$ for different regimes of $\epsilon$."
)
UNRELATED_ANSWERS = {
    "integral": r"\boxed{[\frac{\pi}{8\sin\left(\frac{\pi}{8}\right)},\frac{96}{\epsilon}]}",
    "polynomial_roots": r"\boxed{[[1, -1], [1, -1]]}",
    "nondimensionalization_numeric": r"\boxed{0.55}",
}
REVERSED_REFERENCE = (
    r"\boxed{[\frac{96}{\epsilon}, \frac{\pi}{8\sin\left(\frac{\pi}{8}\right)}"
    r"7^{-\frac{1}{8}}\epsilon^{-\frac{7}{8}}]}"
)
INTEGRAL_REFERENCE = (
    r"[\frac{\pi}{8\sin\left(\frac{\pi}{8}\right)}7^{-\frac{1}{8}}\epsilon^{-\frac{7}{8}}, \frac{96}{\epsilon}]"
)
MULTINOMIAL_QUESTION = (
    r"Consider the integral $I(\epsilon) = \int_0^{25.00} \frac{1}{\epsilon + 6.0 x^{7.0} + 6.0 x^{17.0}} dx$. "
    r"Develop analytical formulas that approximate $I(\epsilon)$ for different regimes of $\epsilon$."
)
MULTINOMIAL_REFERENCE = (
    r"[\frac{\pi}{7\sin\left(\frac{\pi}{7}\right)}6^{-\frac{1}{7}}\epsilon^{-\frac{6}{7}}, \frac{25}{\epsilon}]"
)
LINEAR_TERM_QUESTION = (
    r"Consider the integral $I(\epsilon) = \int_0^{84.00} \frac{1}{\epsilon + 9.0 x^{1.0} + 5.0 x^{7.0} + 1.0 x^{9.0} "
    r"+ 6.0 x^{10.0}} dx$. "
    r"Develop analytical formulas that approximate $I(\epsilon)$ for different regimes of $\epsilon$."
)
LAPLACE_QUESTION = (
    r"Consider the integral \par \begin{equation} I(x) = \int_{-0.5}^{-0.0} (-2.2) e^{+ x (- 0.8 t^{2} - 0.6 t)} "
    r"\, dt \end{equation} \par Develop an analytical formula for $I(x)$ that is accurate as $x \to \infty$."
)
ODE_QUESTION = (
    r"Consider the following third-order ordinary differential equation $$y''' = \frac{y}{\sin{\left(x \right)} + 2}$$"
    "\nwith initial conditions at $x = 0: y(0) = 2.00, y'(0) = 3.00, y''(0) = 0.00.$\n"
    r"Find analytical expressions that approximate the solution of $y(x)$ in the small and large $x$ regimes."
)
ROOTS_QUESTION = (
    "Consider the polynomial\\[P(x) =\\epsilon x^{9} - x^{7} - 1.\\] \n"
    r"Find first order approximations for all roots of the polynomial in the limit of small positive "
    r"$\epsilon$ and large positive $\epsilon$. "
)
NONDIMENSIONALIZATION_QUESTION = (
    r"Nondimensionalize the polynomial \[P(x) = - 10 x^{10} + 9 x^{5} + 8\] into a polynomial of the form "
    r"$\epsilon y^{10} \pm y^{5} \pm 1$. Solve for $\epsilon$."
)
UNSATISFIABLE_NONDIMENSIONALIZATION_QUESTION = (
    r"Nondimensionalize the polynomial \[P(x) = - 7 x^{10} + 10 x^{4} - 3 x\] into a polynomial of the form "
    r"$\epsilon y^{10} \pm y^{4} \pm 1$. Solve for $\epsilon$."
)


def hardmath_row(question: str, reference: str, *, question_type: str, **extra) -> dict:
    return {
        "question": question,
        "solution": "Derivation retained as evidence.",
        "ground_truths": reference,
        "extracted_answer": reference,
        "answer_type": "list",
        "question_type": question_type,
        "source": "simple_integral_train",
        **extra,
    }


def grade(task: TaskSpec, reply: str):
    return grade_task(
        task,
        GradingAttempt(ConversationTrace(events=(*task.context.events, TextMessage(role="assistant", content=reply)))),
    )


def rejection(result) -> ImportRejection:
    assert isinstance(result, ImportRejection), result
    return result


def test_hardmath_derives_a_single_monomial_integrals_two_regimes():
    row = hardmath_row(
        INTEGRAL_QUESTION,
        r"$\boxed{[\frac{0.78}{\epsilon^{0.88}}, \frac{0.78}{\epsilon^{0.88}}]}$",
        question_type="integral",
    )
    task = converted_task(RECIPE, row)

    assert source_evidence(task)["shipped_reference"].startswith(r"$\boxed{[\frac{0.78}")
    assert task.answer_format.instruction == hardmath.REGIME_ANSWER_INSTRUCTION
    assert grade(task, rf"\boxed{{{INTEGRAL_REFERENCE}}}").reward == 1.0
    # Reversed regimes, or the source's degenerate fit, are not the answer the prompt asks for.
    assert grade(task, REVERSED_REFERENCE).reward == 0.0
    assert grade(task, r"\boxed{[\frac{0.78}{\epsilon^{0.88}}, \frac{0.78}{\epsilon^{0.88}}]}").reward == 0.0


def test_hardmath_accepts_an_equivalent_regrouping_of_the_integral_answer():
    row = hardmath_row(
        INTEGRAL_QUESTION,
        r"$\boxed{[\frac{0.78}{\epsilon^{0.88}}, \frac{0.78}{\epsilon^{0.88}}]}$",
        question_type="integral",
    )
    task = converted_task(RECIPE, row)
    regrouped = r"\boxed{[\frac{\pi 7^{-1/8}}{8\sin(\pi/8)}\epsilon^{-7/8}, \frac{96}{\epsilon}]}"

    assert grade(task, regrouped).reward == 1.0


def test_hardmath_derives_a_multinomial_integrals_small_regime_from_its_lowest_degree_term():
    row = hardmath_row(
        MULTINOMIAL_QUESTION,
        r"$\boxed{[\frac{0.9}{\epsilon^{0.94}}, \frac{0.77}{\epsilon^{0.86}}]}$",
        question_type="integral",
    )
    task = converted_task(RECIPE, row)

    assert grade(task, rf"\boxed{{{MULTINOMIAL_REFERENCE}}}").reward == 1.0
    # The shipped pair puts the estimate from 6 x^17 first; near x = 0, 6 x^7 sets the small-epsilon term.
    assert grade(task, r"\boxed{[\frac{0.9}{\epsilon^{0.94}}, \frac{0.77}{\epsilon^{0.86}}]}").reward == 0.0


def test_hardmath_refuses_an_integral_whose_lowest_degree_term_is_linear():
    result = convert_row(
        RECIPE,
        hardmath_row(LINEAR_TERM_QUESTION, r"$\boxed{[\frac{1.0}{\epsilon^{0.9}}, 0.17]}$", question_type="integral"),
    )
    rejected = rejection(result)

    assert rejected.kind is ImportFailureKind.SOURCE_DEFECT
    assert rejected.reason == "integral_small_epsilon_limit_is_logarithmic"


def test_hardmath_refuses_a_laplace_integral_without_a_closed_form_maximum():
    result = convert_row(
        RECIPE,
        hardmath_row(LAPLACE_QUESTION, r"$\boxed{I(x) \approx \frac{0.19 e^{2.91 x}}{x}}$", question_type="integral"),
    )
    assert rejection(result).reason == "laplace_reference_not_derivable"


def test_hardmath_refuses_an_ode_regime_pair():
    result = convert_row(
        RECIPE, hardmath_row(ODE_QUESTION, r"$\boxed{[y = x^{3} + 3 x + 2, y = -2]$", question_type="ODE")
    )
    assert rejection(result).reason == "ode_large_x_reference_not_derivable"


def test_hardmath_refuses_a_nondimensionalization_whose_third_term_is_not_constant():
    result = convert_row(
        RECIPE,
        hardmath_row(
            UNSATISFIABLE_NONDIMENSIONALIZATION_QUESTION,
            r"$\boxed{\epsilon \approx0.12}$",
            question_type="nondimensionalization_numeric",
        ),
    )
    assert rejection(result).reason == "nondimensionalization_target_exponent_mismatch"


def test_hardmath_grades_a_numeric_nondimensionalization_by_its_exact_value():
    """40/49 is the exact value; the printed 0.82 is only the fit that admits the row."""
    row = hardmath_row(
        r"Nondimensionalize the polynomial \[P(x) = 40 x^{10} + 49 x^{5} + 49\] into a polynomial of the form "
        r"$\epsilon y^{10} \pm y^{5} \pm 1$. Solve for $\epsilon$.",
        r"$\boxed{\epsilon \approx0.82}$",
        question_type="nondimensionalization_numeric",
    )
    task = converted_task(RECIPE, row)

    assert grade(task, r"\boxed{40/49}").reward == 1.0
    assert grade(task, r"\boxed{\frac{40}{49}}").reward == 1.0
    assert grade(task, r"\boxed{0.8163265306}").reward == 1.0
    # Rounding the exact value to the source's two decimals is no longer enough to score.
    assert grade(task, r"\boxed{0.82}").reward == 0.0
    assert grade(task, r"\boxed{0.8163}").reward == 0.0
    assert grade(task, r"\boxed{0.90}").reward == 0.0


def test_hardmath_grades_a_numeric_nondimensionalization_from_the_printed_polynomial():
    row = hardmath_row(
        NONDIMENSIONALIZATION_QUESTION, r"$\boxed{\epsilon \approx0.99}$", question_type="nondimensionalization_numeric"
    )
    task = converted_task(RECIPE, row)

    assert task.answer_format.instruction == hardmath.NONDIMENSIONALIZATION_ANSWER_INSTRUCTION
    assert grade(task, r"\boxed{\frac{1}{16}}").reward == 0.0
    assert grade(task, r"\boxed{\frac{80}{81}}").reward == 1.0
    # The exact value is |c_p/c_0| (|c_0/c_q|)^(p/q) = 0.9876...; the source's 0.99 and a neighbouring 0.80 fail.
    assert grade(task, r"\boxed{0.99}").reward == 0.0
    assert grade(task, r"\boxed{0.80}").reward == 0.0


def test_hardmath_grades_a_small_numeric_nondimensionalization_exactly():
    """Row 28's exact epsilon is 1/3906250, so a stored 0.00 accepted a wrong answer before."""
    row = hardmath_row(
        r"Nondimensionalize the polynomial \[P(x) = 5 x^{10} + 10 x + 2\] into a polynomial of the form "
        r"$\epsilon y^{10} \pm y^{1} \pm 1$. Solve for $\epsilon$.",
        r"$\boxed{\epsilon \approx 0.00}$",
        question_type="nondimensionalization_numeric",
    )
    task = converted_task(RECIPE, row)

    assert grade(task, r"\boxed{2.56 \times 10^{-7}}").reward == 1.0
    assert grade(task, r"\boxed{\frac{1}{3906250}}").reward == 1.0
    assert grade(task, r"\boxed{0}").reward == 0.0
    assert grade(task, r"\boxed{0.004}").reward == 0.0


def test_hardmath_grades_a_sixteenth_numeric_nondimensionalization_in_any_exact_form():
    """An exact 1/16 reference accepts every exact form and refuses the source's two-decimal rounding."""
    sixteenth = converted_task(
        RECIPE,
        hardmath_row(
            r"Nondimensionalize the polynomial \[P(x) = 16 x^{10} + 16 x^{5} + 1\] into a polynomial of the form "
            r"$\epsilon y^{10} \pm y^{5} \pm 1$. Solve for $\epsilon$.",
            r"$\boxed{\epsilon \approx 0.06}$",
            question_type="nondimensionalization_numeric",
        ),
    )

    assert sixteenth.grader.parameters["expected"] == r"\frac{1}{16}"
    assert sixteenth.answer_format.instruction == hardmath.NONDIMENSIONALIZATION_ANSWER_INSTRUCTION
    for reply in (
        r"\boxed{\frac{1}{16}}",
        r"\boxed{0.0625}",
        r"\boxed{\epsilon = 0.0625}",
        r"\boxed{6.25\times10^{-2}}",
    ):
        assert grade(sixteenth, reply).reward == 1.0, reply
    for reply in (r"\boxed{0.056}", r"\boxed{0.06}", r"\boxed{0}"):
        assert grade(sixteenth, reply).reward == 0.0, reply


def test_hardmath_orders_polynomial_roots_small_regime_first():
    row = hardmath_row(ROOTS_QUESTION, r"$\boxed{[[-1, 1], [-1, 1]]}$", question_type="polynomial_roots")
    task = converted_task(RECIPE, row)
    # The reference is "[[small roots], [large roots]]"; peel both bracket pairs to compare the regimes.
    small, large = task.grader.parameters["expected"][2:-2].split("], [")

    # Small regime: two epsilon-scaled roots, then the seven roots of x^7 = -1 by increasing argument.
    assert small.startswith(r"\frac{1}{\epsilon^{\frac{1}{2}}}, e^{\frac{i\pi}{7}}")
    assert small.endswith(
        r", -\frac{1}{\epsilon^{\frac{1}{2}}}, -1, e^{\frac{9i\pi}{7}}, e^{\frac{11i\pi}{7}}, e^{\frac{13i\pi}{7}}"
    )
    assert small.count(r"\epsilon") == 2
    assert large.startswith(r"\frac{1}{\epsilon^{\frac{1}{9}}},")
    assert large.count(r"\epsilon") == 9
    assert task.answer_format.instruction == hardmath.ROOT_ANSWER_INSTRUCTION
    assert grade(task, rf"\boxed{{[[{small}], [{large}]]}}").reward == 1.0
    # The prompt asks for the small-epsilon roots first; the source lists the large regime first.
    assert grade(task, rf"\boxed{{[[{large}], [{small}]]}}").reward == 0.0


def test_hardmath_rejects_polynomial_roots_whose_coefficients_are_not_unit():
    unit_row = hardmath_row(ROOTS_QUESTION, r"$\boxed{[[-1, 1], [-1, 1]]}$", question_type="polynomial_roots")
    assert converted_task(RECIPE, unit_row) is not None
    # The roots of 2 x^7 ... have magnitude 2^(1/7), which the printed coefficient alone cannot state.
    scaled_row = hardmath_row(
        ROOTS_QUESTION.replace(" - x^{7}", " - 2 x^{7}"),
        r"$\boxed{[[-1, 1], [-1, 1]]}$",
        question_type="polynomial_roots",
    )
    rejected = rejection(convert_row(RECIPE, scaled_row))

    assert rejected.kind is ImportFailureKind.SOURCE_DEFECT
    assert rejected.reason == "polynomial_roots_coefficients_not_unit"


def test_hardmath_refuses_polynomials_that_do_not_parse_contiguously():
    # A skipped or doubled sign would silently change the polynomial, so each one is refused.
    assert hardmath.parse_polynomial("9 x^{2} - - 1") is None
    assert hardmath.parse_polynomial("9 x^{2} - 1 -") is None
    assert hardmath.parse_polynomial("+ 9 x^{2} + + 1") is None
    assert hardmath.parse_polynomial("- 7 x^{10} + 10 x^{4} - 3 x") is not None


def test_hardmath_refuses_an_integral_denominator_whose_epsilon_is_not_a_standalone_positive_term():
    for denominator in (
        r"-\epsilon + 7 x^{8}",
        r"7 x^{8} - \epsilon",
        r"\epsilon x^{2} + 7 x^{8}",
        r"2 \epsilon + 7 x^{8}",
    ):
        question = rf"Consider the integral $I(\epsilon) = \int_0^{{96.00}} \frac{{1}}{{{denominator}}} dx$. Regimes?"
        result = convert_row(
            RECIPE,
            hardmath_row(
                question,
                r"$\boxed{[\frac{\pi}{8\sin\left(\frac{\pi}{8}\right)},\frac{96}{\epsilon}]}$",
                question_type="integral",
            ),
        )
        assert rejection(result).reason == "integral_reference_not_derivable", denominator


def test_hardmath_refuses_polynomial_roots_with_a_second_epsilon_symbol():
    question = ROOTS_QUESTION.replace(r"\epsilon x^{9} - x^{7}", r"\epsilon x^{9} + \epsilon x^{7}")
    result = convert_row(
        RECIPE, hardmath_row(question, r"$\boxed{[[1, -1], [1, -1]]}$", question_type="polynomial_roots")
    )
    assert rejection(result).reason == "polynomial_roots_reference_not_derivable"


@pytest.mark.parametrize(
    ("question", "question_type", "shipped"),
    [
        (INTEGRAL_QUESTION, "integral", r"$\boxed{[\frac{0.78}{\epsilon^{0.88}}, \frac{0.78}{\epsilon^{0.88}}]}$"),
        (ROOTS_QUESTION, "polynomial_roots", r"$\boxed{[1, 2]}$"),
        (NONDIMENSIONALIZATION_QUESTION, "nondimensionalization_numeric", r"$\boxed{\epsilon \approx0.99}$"),
    ],
)
def test_hardmath_refuses_an_unrelated_answer(question, question_type, shipped):
    row = hardmath_row(question, shipped, question_type=question_type)
    task = converted_task(RECIPE, row)

    assert grade(task, UNRELATED_ANSWERS[question_type]).reward == 0.0
