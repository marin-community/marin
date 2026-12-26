# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Exact asymptotic references and the SkyRL source for the HARDMath RHS task families.

``pafitis/HARDMath_processed_training`` ships ground truths that are numerical fits over a
finite parameter window rather than the asymptotes its prompts ask for. This module reads the
public question text, derives the leading-order answer for the families where a closed form
exists, names the reason for every row whose reference cannot be derived, and declares the
SkyRL source that grades those references.
"""

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from fractions import Fraction
from typing import Any

from finestore.rl.licenses import UPSTREAM_LICENSE_FILE_KIND, LicenseEvidence, LicenseSourcePin
from finestore.rl.status_taxonomy import DataRestriction
from taskcompendium.convert.answers import math_answer_task, source_defect, unsupported
from taskcompendium.models import PlainText, TaskSpec
from taskcompendium.pipeline.inputs import ConversionContext, SourceFormat
from taskcompendium.pipeline.models import ImportRejection, IntendedUse, RawRow
from verifyit.modes.extract import extract_boxed

from experiments.post_training.task_curation.datasets.skyrl.math import (
    SOLUTION_FIELDS,
    MathSource,
    math_source,
)
from experiments.post_training.task_curation.pipeline import CurationRecipe, HfSource
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin


class QuestionType(StrEnum):
    """Upstream HARDMath ``question_type`` values the converter dispatches on."""

    INTEGRAL = "integral"
    POLYNOMIAL_ROOTS = "polynomial_roots"
    NONDIMENSIONALIZATION_NUMERIC = "nondimensionalization_numeric"
    NONDIMENSIONALIZATION_SYMBOLIC = "nondimensionalization_symbolic"
    ODE = "ODE"


HARDMATH_SYMBOLIC_SOURCE = "poly1_train"
HARDMATH_SYMBOLIC_COEFFICIENTS = ("a_1", "a_2", "a_3")
HARDMATH_POSITIVE_PREMISE = "Assume $a_1$, $a_2$, and $a_3$ are positive."

HARDMATH_UPSTREAM_REVISION = "9ade062a80b7d475666b11ae13a2fb0d7b7f0341"
# `pafitis/HARDMath_processed_training` repackages the HARDMath problems and ships no
# license on its card. Every one of its 702 training questions appears verbatim in the
# original repository's `data/HARDMath.json`, whose LICENSE is MIT at this pin.
HARDMATH_UPSTREAM = LicenseSourcePin(
    dataset_id="sarahmart/HARDMath",
    revision=HARDMATH_UPSTREAM_REVISION,
    url=f"https://github.com/sarahmart/HARDMath/tree/{HARDMATH_UPSTREAM_REVISION}",
    declaration=LicenseEvidence(
        url=f"https://raw.githubusercontent.com/sarahmart/HARDMath/{HARDMATH_UPSTREAM_REVISION}/LICENSE",
        kind=UPSTREAM_LICENSE_FILE_KIND,
        sha256="f3421821278074a4cd7e50c5bcf523648ce908f5a729e12e1a0bfde940569377",
        license_ids=["mit"],
        quoted_lines=[
            "MIT License",
            "Copyright (c) 2024 Jingxuan Fan, Sarah Martinson, Erik Y. Wang, Kaylie Hausknecht, Michael P. Brenner",
        ],
    ),
)

HARDMATH_RUBRIC = """
Check the question, reference solution, and ground_truths together. Symbolic regimes, approximations, boundary
conditions, and equations are part of the task.

Compare every requested regime or deliverable with the reference list. A key omitting a requested asymptotic regime is
a concrete mismatch.

Check limiting powers and coefficients before certifying asymptotic formulas; do not confuse necessary and sufficient
regimes or invent precision requirements.

This training source is not an evaluation benchmark. Hard mathematics alone is not a defect.
"""

# Answer-contract instructions. The comparator splits a list reference at its top-level commas
# and matches members in order, so the task must state the order and the delimiter. The integral
# instruction names both limits because the source's solutions call an intermediate regime
# "large epsilon" and give L/epsilon only for "very large epsilon".
REGIME_ANSWER_INSTRUCTION = (
    "Put your final answer within \\boxed{} as one comma-separated list holding two formulas, in the "
    "order asked: the leading term as $\\epsilon \\to 0$ first, then the leading term as "
    "$\\epsilon \\to \\infty$. Write every constant exactly, as a fraction, $\\pi$, or a power of the "
    "printed coefficients; a decimal approximation is graded wrong."
)
ROOT_ANSWER_INSTRUCTION = (
    "Put your final answer within \\boxed{} as two comma-separated lists, in the order asked: the roots "
    "in the small-$\\epsilon$ limit first, then the roots in the large-$\\epsilon$ limit. Write each root "
    "as a real modulus times $e^{i\\theta}$. List each set's roots in increasing $\\theta$ with "
    "$0 \\le \\theta < 2\\pi$, and where two roots share a $\\theta$, list the one that grows as "
    "$\\epsilon \\to 0$ first."
)
NONDIMENSIONALIZATION_ANSWER_INSTRUCTION = (
    "Put your final answer within \\boxed{}. Give the exact value of $\\epsilon$, as a fraction, an exact "
    "decimal, or a power of ten; a value that only agrees to one or two decimal places is graded wrong."
)

INTEGRAL_POWER = re.compile(r"\\int_0\^\{([0-9.]+)\}\s*\\frac\{1\}\{(.*?)\}\s*dx")
POLYNOMIAL_ROOTS = re.compile(r"P\(x\) =(?P<body>.*?)\\\]\s*\n\s*Find first order approximations", re.S)
NONDIMENSIONALIZATION = re.compile(
    r"P\(x\) = (?P<body>.*?)\\\] into a polynomial of the form "
    r"\$\\epsilon y\^\{([0-9]+)\} \\pm y\^\{([0-9]+)\} \\pm 1[^$]*\$",
    re.S,
)
EPSILON_MONOMIAL = re.compile(r"\\epsilon x\^(?:\{(?P<braced>[0-9]+)\}|(?P<bare>[0-9]+))")
SYMBOLIC_BRACKET_POLYNOMIAL = re.compile(r"\\\[(.*?)\\\]", re.S)
SYMBOLIC_INLINE_POLYNOMIAL = re.compile(r"\$([^$]+)\$")
SYMBOLIC_TARGET = re.compile(r"\\epsilon\s*y\^\{([0-9]+)\}\s*\+\s*y\^\{([0-9]+)\}\s*\+\s*1")
SYMBOLIC_UNIT = re.compile(r"a_\{[123]\}")

_SPACE = re.compile(r"\s+")
_SIGNED_TERM = re.compile(r"[+-]?[^+-]+")
_MONOMIAL = re.compile(
    r"(?P<coefficient>[0-9]+(?:\.[0-9]+)?)?x(?:\^(?:\{(?P<braced>-?[0-9]+(?:\.[0-9]+)?)\}|(?P<bare>-?[0-9]+)))?$"
)
_CONSTANT = re.compile(r"[0-9]+(?:\.[0-9]+)?$")
_REPORTED_NUMBER = re.compile(r"[-+]?[0-9]*\.?[0-9]+")

MINIMUM_INTEGRAL_EXPONENT = 2
"""The small-epsilon term of ``int_0^L dx/(epsilon + a x^q)`` is a power of epsilon for ``q > 1``; at ``q = 1`` it is
``ln(1/epsilon)/a``."""

INTEGRAL_EPSILON_TERM = "+\\epsilon"
"""The one signed term the integral denominator may spend on epsilon; any other form puts the row outside the family."""

DECIMAL_PLACES = 2
"""The source reports its fitted epsilon to two decimals, which is only the admission check for a row."""

DECIMAL_TOLERANCE = 0.5 * 10**-DECIMAL_PLACES + 1e-9
"""Half of the last reported decimal place, the tolerance the source's own rounding implies."""

SCALE_RANK = 0
"""Order of a root that grows as epsilon tends to zero; the stated contract lists it first."""

CONSTANT_RANK = 1
"""Order of a root that stays finite as epsilon tends to zero."""


class Rejection(StrEnum):
    """Why a row's reference cannot be derived from the printed question."""

    INTEGRAL_SMALL_LIMIT_IS_LOGARITHMIC = "integral_small_epsilon_limit_is_logarithmic"
    INTEGRAL_NOT_DERIVABLE = "integral_reference_not_derivable"
    LAPLACE_NOT_DERIVABLE = "laplace_reference_not_derivable"
    ODE_NOT_DERIVABLE = "ode_large_x_reference_not_derivable"
    NONDIMENSIONALIZATION_TARGET_MISMATCH = "nondimensionalization_target_exponent_mismatch"
    NONDIMENSIONALIZATION_NOT_DERIVABLE = "nondimensionalization_reference_not_derivable"
    NONDIMENSIONALIZATION_DISAGREES = "nondimensionalization_reference_disagrees"
    ROOTS_NOT_DERIVABLE = "polynomial_roots_reference_not_derivable"
    ROOTS_COEFFICIENTS_NOT_UNIT = "polynomial_roots_coefficients_not_unit"
    UNSUPPORTED_QUESTION = "unsupported_question_type"


REJECTION_DETAILS: Mapping[Rejection, str] = {
    Rejection.INTEGRAL_SMALL_LIMIT_IS_LOGARITHMIC: (
        "The lowest-degree term a x of P is linear, so the integral grows like ln(1/epsilon)/a as epsilon -> 0; "
        "ln(c/epsilon)/a has that leading term for every c > 0, so one stored formula cannot grade it"
    ),
    Rejection.INTEGRAL_NOT_DERIVABLE: "The integral's leading terms cannot be read from the printed prompt",
    Rejection.LAPLACE_NOT_DERIVABLE: (
        "The shipped Laplace reference is a two-decimal fit: where the exponent's maximum lies inside the "
        "interval it has no closed form, and where it lies at an interval end the exact leading term cannot "
        "accept the source's rounded constants because formulas are compared exactly"
    ),
    Rejection.ODE_NOT_DERIVABLE: (
        "The large-x expression crosses the ODE's singularities with no continuation condition, and the "
        "shipped pair joins unrelated fits"
    ),
    Rejection.NONDIMENSIONALIZATION_TARGET_MISMATCH: (
        "The target form's exponents do not match the printed polynomial's exponents, so no real scaling "
        "maps the polynomial onto the target"
    ),
    Rejection.NONDIMENSIONALIZATION_NOT_DERIVABLE: "The nondimensionalization scale is not real and nonzero",
    Rejection.NONDIMENSIONALIZATION_DISAGREES: (
        "The derived epsilon does not reproduce the shipped value at the source's own precision"
    ),
    Rejection.ROOTS_NOT_DERIVABLE: "The polynomial is outside the eps*x^p + s_2*x^q + s_3 family",
    Rejection.ROOTS_COEFFICIENTS_NOT_UNIT: (
        "A non-epsilon coefficient is not of unit magnitude, so each root's magnitude is a fractional power "
        "of the printed coefficient, which the leading-order terms cannot state"
    ),
    Rejection.UNSUPPORTED_QUESTION: "The row's question_type is outside the repaired HARDMath families",
}

UNSUPPORTED_REJECTIONS = frozenset({Rejection.UNSUPPORTED_QUESTION})
"""Rejections that describe a contract this converter does not support rather than a source defect."""


@dataclass(frozen=True)
class Derivation:
    """A reference derived from the public question, with the reasoning that replaced the fit."""

    reference: str
    detail: str


@dataclass(frozen=True)
class RootTerm:
    """One leading-order root: its argument fixes the order, its rank breaks ties at equal arguments."""

    argument: Fraction
    rank: int
    latex: str


@dataclass(frozen=True)
class Polynomial:
    """Coefficients of ``P(x)`` keyed by exponent; exponent ``0`` holds the constant term."""

    coefficients: dict[int, Fraction]

    def term(self, exponent: int) -> Fraction:
        return self.coefficients.get(exponent, Fraction(0))

    @property
    def exponents(self) -> frozenset[int]:
        return frozenset(exponent for exponent, value in self.coefficients.items() if value != 0)


def _latex_number(value: Fraction) -> str:
    if value.denominator == 1:
        return str(value.numerator)
    return f"\\frac{{{value.numerator}}}{{{value.denominator}}}"


def _latex_base(value: Fraction) -> str:
    return str(value.numerator) if value.denominator == 1 else f"\\left({_latex_number(value)}\\right)"


def _latex_scalar(value: Fraction | float) -> str:
    """A scalar as LaTeX: an exact fraction when it is rational, otherwise a ten-digit scientific value."""
    if isinstance(value, Fraction):
        return _latex_number(value)
    mantissa, _, exponent = f"{value:.10e}".partition("e")
    return f"{mantissa.rstrip('0').rstrip('.')}\\times10^{{{int(exponent)}}}"


def _fraction(text: str) -> Fraction | None:
    try:
        return Fraction(text)
    except (ValueError, ZeroDivisionError):
        return None


def _integer(text: str | None) -> int | None:
    if text is None:
        return None
    value = _fraction(text)
    if value is None or value.denominator != 1:
        return None
    return value.numerator


def _signed_terms(body: str) -> list[str] | None:
    """Split a printed expression into contiguous signed terms, or ``None`` if any character is unaccounted for."""
    text = _SPACE.sub("", body).strip().rstrip(".")
    if not text:
        return None
    if text[0] not in "+-":
        text = "+" + text
    terms, position = [], 0
    for match in _SIGNED_TERM.finditer(text):
        if match.start() != position:
            return None
        terms.append(match.group())
        position = match.end()
    return terms if position == len(text) else None


def parse_polynomial(body: str) -> Polynomial | None:
    """Read a printed polynomial such as ``- 7 x^{10} + 10 x^{4} - 3 x`` into coefficients."""
    terms = _signed_terms(body)
    if terms is None:
        return None
    coefficients: dict[int, Fraction] = {}
    for term in terms:
        sign = Fraction(-1) if term.startswith("-") else Fraction(1)
        body_term = term[1:] if term[0] in "+-" else term
        if not body_term:
            return None
        monomial = _MONOMIAL.match(body_term)
        if monomial is not None:
            coefficient = _fraction(monomial.group("coefficient") or "1")
            raw_exponent = monomial.group("braced") or monomial.group("bare")
            exponent = 1 if raw_exponent is None else _integer(raw_exponent)
            if coefficient is None or exponent is None:
                return None
            coefficients[exponent] = coefficients.get(exponent, Fraction(0)) + sign * coefficient
            continue
        if _CONSTANT.match(body_term):
            constant = _fraction(body_term)
            if constant is None:
                return None
            coefficients[0] = coefficients.get(0, Fraction(0)) + sign * constant
            continue
        return None
    return Polynomial(coefficients)


def _integral_monomial(limit: Fraction, coefficient: Fraction, exponent: int) -> Derivation | None:
    """``int_0^L dx/(epsilon + a x^q)`` for ``a > 0`` and ``q > 1``."""
    if coefficient <= 0 or exponent < MINIMUM_INTEGRAL_EXPONENT:
        return None
    # x = epsilon^(1/q) u gives I = a^(-1/q) epsilon^(1/q-1) int_0^(L epsilon^(-1/q)) du/(1+u^q); the
    # upper limit tends to infinity and int_0^inf du/(1+u^q) = (pi/q)/sin(pi/q).
    small = (
        f"\\frac{{\\pi}}{{{exponent}\\sin\\left(\\frac{{\\pi}}{{{exponent}}}\\right)}}"
        f"{_latex_base(coefficient)}^{{-\\frac{{1}}{{{exponent}}}}}"
        f"\\epsilon^{{-\\frac{{{exponent - 1}}}{{{exponent}}}}}"
    )
    large = f"\\frac{{{_latex_number(limit)}}}{{\\epsilon}}"
    return Derivation(
        reference=f"[{small}, {large}]",
        detail=(
            "small epsilon: a^(-1/q) (pi/q)/sin(pi/q) epsilon^(1/q-1) from x = epsilon^(1/q) u, where a x^q is "
            "the lowest-degree term of P; large epsilon: L/epsilon from the bounded integrand"
        ),
    )


def derive_integral(question: str) -> Derivation | Rejection:
    """The two power-law regimes of ``int_0^L dx/(epsilon + P(x))``, or the rejection reason."""
    match = INTEGRAL_POWER.search(question)
    if match is None:
        # The remaining integral prompts are Laplace-type integrals over a transcendental exponent.
        return Rejection.LAPLACE_NOT_DERIVABLE
    limit = _fraction(match.group(1))
    terms = _signed_terms(match.group(2))
    if limit is None or limit <= 0 or terms is None or terms.count(INTEGRAL_EPSILON_TERM) != 1:
        return Rejection.INTEGRAL_NOT_DERIVABLE
    # The denominator is the printed eps + P(x); any other epsilon term (a sign, a coefficient, or an
    # attached power of x) puts the row outside the family this derivation covers.
    polynomial = parse_polynomial("".join(term for term in terms if term != INTEGRAL_EPSILON_TERM))
    if polynomial is None or not polynomial.exponents:
        return Rejection.INTEGRAL_NOT_DERIVABLE
    exponents = polynomial.exponents
    # With positive coefficients, P(x) vanishes on [0, L] only at x = 0.
    if any(polynomial.term(exponent) <= 0 for exponent in exponents):
        return Rejection.INTEGRAL_NOT_DERIVABLE
    lowest = min(exponents)
    if lowest == 1:
        return Rejection.INTEGRAL_SMALL_LIMIT_IS_LOGARITHMIC
    # As epsilon -> 0 the integral is set by x near the point where P(x) = epsilon, which tends to 0, and there
    # the lowest-degree term of P dominates the others, so that term alone gives the small-epsilon formula.
    derivation = _integral_monomial(limit, polynomial.term(lowest), lowest)
    return derivation if derivation is not None else Rejection.INTEGRAL_NOT_DERIVABLE


def derive_nondimensionalization(question: str, shipped: str) -> Derivation | Rejection:
    """The exact ``epsilon`` of a well-posed numeric nondimensionalization, or the rejection reason."""
    match = NONDIMENSIONALIZATION.search(question)
    if match is None:
        return Rejection.NONDIMENSIONALIZATION_NOT_DERIVABLE
    leading, middle = int(match.group(2)), int(match.group(3))
    polynomial = parse_polynomial(match.group("body"))
    if polynomial is None:
        return Rejection.NONDIMENSIONALIZATION_NOT_DERIVABLE
    # The printed target form assumes the third term is a constant; a third monomial cannot be scaled
    # onto it, so the stored reference answers a different polynomial than the one printed.
    if polynomial.exponents != frozenset({0, leading, middle}):
        return Rejection.NONDIMENSIONALIZATION_TARGET_MISMATCH
    constant, middle_coefficient, leading_coefficient = (
        polynomial.term(0),
        polynomial.term(middle),
        polynomial.term(leading),
    )
    if middle_coefficient == 0 or constant == 0:
        return Rejection.NONDIMENSIONALIZATION_NOT_DERIVABLE
    # x = c y with c^q = |c_0/c_q| makes the middle term +-y^q; dividing by |c_0| leaves
    # epsilon = |c_p/c_0| |c_0/c_q|^(p/q), and the printed target form absorbs the signs into its +-.
    scale = abs(constant / middle_coefficient)
    exact = None if leading % middle else abs(leading_coefficient / constant) * scale ** (leading // middle)
    epsilon = (
        exact if exact is not None else abs(float(leading_coefficient / constant)) * float(scale) ** (leading / middle)
    )
    # The shipped value is a two-decimal fit, so it only decides whether the row is admitted; the reference
    # keeps the derived value.
    if not _agrees_with_source(shipped, float(epsilon)):
        return Rejection.NONDIMENSIONALIZATION_DISAGREES
    return Derivation(
        reference=_latex_scalar(epsilon),
        detail=f"epsilon = |c_p/c_0| (c_0/c_q)^(p/q) = {leading_coefficient}/{constant} "
        f"* ({_latex_number(scale)})^({leading}/{middle}) = {float(epsilon):.10g}",
    )


def _agrees_with_source(shipped: str, repaired: float) -> bool:
    """Whether the source reports ``repaired`` at its own two-decimal precision."""
    reported = _REPORTED_NUMBER.search(shipped)
    return reported is not None and abs(float(reported.group()) - repaired) <= DECIMAL_TOLERANCE


def _root_terms(exponent: int, negative: bool, root_scale: int, rank: int) -> list[RootTerm]:
    """Unit-modulus terms of ``x^exponent = +/- 1 / epsilon``, at the given tie-breaking ``rank``.

    Every term has magnitude 1, which holds only while the printed coefficients have unit magnitude;
    ``derive_polynomial_roots`` rejects the rows where they do not. A ``root_scale`` of 0 emits the finite
    ``+/- 1`` roots instead of an epsilon-scaled one.
    """
    offset = 1 if negative else 0
    roots = []
    for index in range(exponent):
        numerator = 2 * index + offset
        common = math.gcd(numerator, exponent)
        reduced_numerator, reduced_denominator = numerator // common, exponent // common
        if reduced_denominator == 1:
            phase = "1" if reduced_numerator % 2 == 0 else "-1"
        elif reduced_numerator == 1:
            phase = f"e^{{\\frac{{i\\pi}}{{{reduced_denominator}}}}}"
        else:
            phase = f"e^{{\\frac{{{reduced_numerator}i\\pi}}{{{reduced_denominator}}}}}"
        if root_scale:
            term = f"\\frac{{{phase}}}{{\\epsilon^{{\\frac{{1}}{{{root_scale}}}}}}}"
            latex = term.replace("\\frac{-", "-\\frac{")
        else:
            latex = phase
        roots.append(RootTerm(Fraction(numerator, exponent), rank, latex))
    return roots


def _root_list(roots: list[RootTerm]) -> str:
    return "[" + ", ".join(root.latex for root in sorted(roots, key=lambda root: (root.argument, root.rank))) + "]"


def _symbolic_polynomial_body(question: str) -> str | None:
    bracket = SYMBOLIC_BRACKET_POLYNOMIAL.search(question)
    if bracket is not None:
        return bracket.group(1)
    for block in SYMBOLIC_INLINE_POLYNOMIAL.findall(question):
        if "a_{1}" in block and not block.strip().startswith("\\epsilon"):
            return block
    return None


def symbolic_target_matches(question: str) -> bool:
    """Whether the printed target form repeats the symbolic polynomial's own exponents."""
    body, target = _symbolic_polynomial_body(question), SYMBOLIC_TARGET.search(question)
    if body is None or target is None:
        return False
    polynomial = parse_polynomial(SYMBOLIC_UNIT.sub("1", body))
    if polynomial is None:
        return False
    return polynomial.exponents == frozenset({0, int(target.group(1)), int(target.group(2))})


def derive_polynomial_roots(question: str) -> Derivation | Rejection:
    """Both ``epsilon`` regimes of ``epsilon x^p + s_2 x^q + s_3`` as root sets, small first."""
    match = POLYNOMIAL_ROOTS.search(question)
    if match is None:
        return Rejection.ROOTS_NOT_DERIVABLE
    body = match.group("body")
    if body.count("\\epsilon") != 1:
        # Two epsilon symbols means the printed polynomial is not the single-epsilon family.
        return Rejection.ROOTS_NOT_DERIVABLE
    epsilon_term = EPSILON_MONOMIAL.search(body)
    if epsilon_term is None:
        return Rejection.ROOTS_NOT_DERIVABLE
    leading = int(epsilon_term.group("braced") or epsilon_term.group("bare"))
    polynomial = parse_polynomial(body.replace("\\epsilon", ""))
    if polynomial is None:
        return Rejection.ROOTS_NOT_DERIVABLE
    exponents = sorted(exponent for exponent in polynomial.exponents if exponent != 0)
    if len(exponents) != 2 or polynomial.term(0) == 0 or leading not in exponents:
        return Rejection.ROOTS_NOT_DERIVABLE
    if polynomial.term(leading) != 1:
        # The derivation below assumes a unit coefficient on epsilon x^p.
        return Rejection.ROOTS_NOT_DERIVABLE
    middle = exponents[0] if exponents[1] == leading else exponents[1]
    if middle >= leading:
        return Rejection.ROOTS_NOT_DERIVABLE
    middle_coefficient, constant = polynomial.term(middle), polynomial.term(0)
    if abs(middle_coefficient) != 1 or abs(constant) != 1:
        # Each root's magnitude is the printed coefficient raised to 1/exponent, so the terms below only
        # read the coefficients off the question when those coefficients have unit magnitude.
        return Rejection.ROOTS_COEFFICIENTS_NOT_UNIT
    # Small epsilon: epsilon x^p balances s_2 x^q, giving p-q roots, and s_2 x^q + s_3 = 0 gives the rest.
    outer = _root_terms(leading - middle, middle_coefficient > 0, leading - middle, SCALE_RANK)
    inner = _root_terms(middle, constant / middle_coefficient > 0, 0, CONSTANT_RANK)
    # Large epsilon: every root approaches epsilon x^p + s_3 = 0.
    dominant = _root_terms(leading, constant > 0, leading, SCALE_RANK)
    return Derivation(
        reference=f"[{_root_list([*outer, *inner])}, {_root_list(dominant)}]",
        detail=(
            f"small epsilon: {leading - middle} roots of x^{leading - middle} = {-middle_coefficient}/epsilon, "
            f"then {middle} roots of x^{middle} = {-constant}/{middle_coefficient}; "
            f"large epsilon: {leading} roots of x^{leading} = {-constant}/epsilon"
        ),
    )


def _question_type(value: object) -> QuestionType | None:
    if not isinstance(value, str):
        return None
    try:
        return QuestionType(value)
    except ValueError:
        return None


def repair(
    question_type: QuestionType | None, question: str, shipped: str, extracted: str = ""
) -> Derivation | Rejection:
    """Dispatch one row by its upstream ``question_type``; a ``Rejection`` names why it was dropped."""
    if question_type is QuestionType.INTEGRAL:
        derivation = derive_integral(question)
    elif question_type is QuestionType.POLYNOMIAL_ROOTS:
        derivation = derive_polynomial_roots(question)
    elif question_type is QuestionType.NONDIMENSIONALIZATION_NUMERIC:
        derivation = derive_nondimensionalization(question, shipped)
        if derivation is Rejection.NONDIMENSIONALIZATION_DISAGREES and extracted:
            # A few rows ship a truncated reference whose value survives in the extracted answer.
            derivation = derive_nondimensionalization(question, extracted)
    elif question_type is QuestionType.ODE:
        # The ODE prompts ask for a large-x expression past singularities that the ODE supplies no
        # continuation for, so the shipped pairs are unrelated fits joined together.
        return Rejection.ODE_NOT_DERIVABLE
    else:
        return Rejection.UNSUPPORTED_QUESTION
    return derivation


def _evidence_fields(row: RawRow, keys: Sequence[str]) -> dict[str, Any]:
    """Select the evidence columns the row actually carries."""
    return {key: row.data[key] for key in keys if key in row.data}


def _symbolic_nondimensionalization_task(row: RawRow, question: str, shipped: str) -> TaskSpec | ImportRejection:
    if not all(name in question for name in ("a_{1}", "a_{2}", "a_{3}")):
        return source_defect("invalid_question", "Symbolic nondimensionalization requires the three coefficients")
    if not symbolic_target_matches(question):
        rejection = Rejection.NONDIMENSIONALIZATION_TARGET_MISMATCH
        return source_defect(rejection.value, REJECTION_DETAILS[rejection])
    boxed = extract_boxed(shipped)
    if not boxed or not boxed.startswith(r"\epsilon="):
        return source_defect("invalid_reference", "Symbolic nondimensionalization requires an epsilon equation")
    return math_answer_task(
        row,
        prompt=f"{question}\n\n{HARDMATH_POSITIVE_PREMISE}",
        answer=boxed.removeprefix(r"\epsilon="),
        evidence=_evidence_fields(row, ("question", *SOLUTION_FIELDS)),
        positive_symbols=HARDMATH_SYMBOLIC_COEFFICIENTS,
    )


def _derived_task(
    row: RawRow,
    question: str,
    question_type: QuestionType,
    derivation: Derivation,
    evidence: Mapping[str, Any],
) -> TaskSpec | ImportRejection:
    if question_type is QuestionType.NONDIMENSIONALIZATION_NUMERIC:
        instruction = NONDIMENSIONALIZATION_ANSWER_INSTRUCTION
    elif question_type is QuestionType.POLYNOMIAL_ROOTS:
        instruction = ROOT_ANSWER_INSTRUCTION
    else:
        instruction = REGIME_ANSWER_INSTRUCTION
    return math_answer_task(
        row,
        prompt=question,
        answer=derivation.reference,
        evidence=evidence,
        answer_format=PlainText(instruction=instruction),
    )


def convert_hardmath(row: RawRow, _context: ConversionContext) -> TaskSpec | ImportRejection:
    question, shipped = row.data.get("question"), row.data.get("ground_truths")
    if not isinstance(question, str) or not isinstance(shipped, str):
        return source_defect("missing_prompt_or_reference", "question and ground_truths strings are required")
    question_type = _question_type(row.data.get("question_type"))
    if question_type is QuestionType.NONDIMENSIONALIZATION_SYMBOLIC:
        if row.data.get("source") != HARDMATH_SYMBOLIC_SOURCE:
            return source_defect("invalid_question", "Symbolic nondimensionalization requires the poly1_train source")
        return _symbolic_nondimensionalization_task(row, question, shipped)
    extracted = row.data.get("extracted_answer")
    derivation = repair(question_type, question, shipped, extracted if isinstance(extracted, str) else "")
    if isinstance(derivation, Rejection):
        reject = unsupported if derivation in UNSUPPORTED_REJECTIONS else source_defect
        return reject(derivation.value, REJECTION_DETAILS[derivation])
    assert question_type is not None
    # The shipped answer is a numerical fit over a finite window, so it is kept as evidence only.
    evidence = {
        **_evidence_fields(row, SOLUTION_FIELDS),
        "shipped_reference": shipped,
        "derived_reference": derivation.detail,
    }
    return _derived_task(row, question, question_type, derivation, evidence)


HARDMATH_SOURCE = MathSource(
    "hardmath",
    HfSource(
        "pafitis/HARDMath_processed_training",
        "937e9f10356e31e854f6efb9a2507f1e200c8b25",
        ("data/train-00000-of-00001.parquet",),
        SourceFormat.PARQUET,
    ),
    convert_hardmath,
    IntendedUse.TRAIN,
    HARDMATH_RUBRIC,
    # Version 2 derives each reference from the printed question instead of keeping the source's
    # numerical fit, and drops the rows whose reference cannot be derived.
    version="2",
    info=SourceInfo(
        data_restriction=DataRestriction.OPEN,
        upstream_dataset="hardmath",
        upstream_name="pafitis/HARDMath_processed_training",
        subset=None,
        build_path="MarinSkyRL",
        origin=SourceOrigin.PAFITIS,
        family="math-answer",
        tags=("rlvr", "single-turn", "gym/aime"),
        license_lineage=HARDMATH_UPSTREAM,
    ),
)


def sources() -> list[RlDataSource[CurationRecipe]]:
    return [math_source(HARDMATH_SOURCE)]
