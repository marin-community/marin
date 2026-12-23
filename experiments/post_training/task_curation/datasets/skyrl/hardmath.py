# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Exact asymptotic references for the HARDMath RHS task families.

``pafitis/HARDMath_processed_training`` ships ground truths that are numerical fits over a
finite parameter window rather than the asymptotes its prompts ask for. This module reads the
public question text, derives the leading-order answer for the families where a closed form
exists, and names the reason for every row whose reference cannot be derived.
"""

import re
from dataclasses import dataclass
from fractions import Fraction

# Answer-contract instructions. The comparator splits a list reference at its top-level commas
# and matches members in order, so the task must state the order and the delimiter.
REGIME_ANSWER_INSTRUCTION = (
    "Put your final answer within \\boxed{} as one comma-separated list holding two formulas, in the "
    "order asked: the small-$\\epsilon$ regime first, then the large-$\\epsilon$ regime."
)
ROOT_ANSWER_INSTRUCTION = (
    "Put your final answer within \\boxed{} as two comma-separated lists, in the order asked: the roots "
    "in the small-$\\epsilon$ limit first, then the roots in the large-$\\epsilon$ limit. Write each root "
    "as a real modulus times $e^{i\\theta}$. List each set's roots in increasing $\\theta$ with "
    "$0 \\le \\theta < 2\\pi$, and where two roots share a $\\theta$, list the one that grows as "
    "$\\epsilon \\to 0$ first."
)

INTEGRAL_POWER = re.compile(r"\\int_0\^\{([0-9.]+)\}\s*\\frac\{1\}\{(.*?)\}\s*dx")
POLYNOMIAL_ROOTS = re.compile(r"P\(x\) =(?P<body>.*?)\\\]\s*\n\s*Find first order approximations", re.S)
NONDIMENSIONALIZATION = re.compile(
    r"P\(x\) = (?P<body>.*?)\\\] into a polynomial of the form "
    r"\$\\epsilon y\^\{([0-9]+)\} \\pm y\^\{([0-9]+)\} \\pm 1[^$]*\$",
    re.S,
)

_SPACE = re.compile(r"\s+")
_SIGNED_TERM = re.compile(r"[+-]?[^+-]+")
_MONOMIAL = re.compile(
    r"(?P<coefficient>[0-9]+(?:\.[0-9]+)?)?x(?:\^(?:\{(?P<braced>-?[0-9]+(?:\.[0-9]+)?)\}|(?P<bare>-?[0-9]+)))?$"
)
_CONSTANT = re.compile(r"[0-9]+(?:\.[0-9]+)?$")

MINIMUM_INTEGRAL_EXPONENT = 2
"""``int_0^L dx/(epsilon + a x^q)`` needs ``q > 1``; otherwise the small-epsilon integral diverges."""

DECIMAL_PLACES = 2
"""The source reports its fitted epsilon to two decimals; a repaired reference keeps that precision."""


@dataclass(frozen=True)
class Derivation:
    """A reference derived from the public question, with the reasoning that replaced the fit."""

    reference: str
    detail: str


def _latex_number(value: Fraction) -> str:
    if value.denominator == 1:
        return str(value.numerator)
    return f"\\frac{{{value.numerator}}}{{{value.denominator}}}"


def _latex_base(value: Fraction) -> str:
    return str(value.numerator) if value.denominator == 1 else f"\\left({_latex_number(value)}\\right)"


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


@dataclass(frozen=True)
class Polynomial:
    """Coefficients of ``P(x)`` keyed by exponent; exponent ``0`` holds the constant term."""

    coefficients: dict[int, Fraction]

    def term(self, exponent: int) -> Fraction:
        return self.coefficients.get(exponent, Fraction(0))

    @property
    def exponents(self) -> frozenset[int]:
        return frozenset(exponent for exponent, value in self.coefficients.items() if value != 0)


def parse_polynomial(body: str) -> Polynomial | None:
    """Read a printed polynomial such as ``- 7 x^{10} + 10 x^{4} - 3 x`` into coefficients."""
    text = _SPACE.sub("", body).strip().rstrip(".")
    if not text:
        return None
    if text[0] not in "+-":
        text = "+" + text
    coefficients: dict[int, Fraction] = {}
    for term in _SIGNED_TERM.findall(text):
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
            "small epsilon: a^(-1/q) (pi/q)/sin(pi/q) epsilon^(1/q-1) from x = epsilon^(1/q) u; "
            "large epsilon: L/epsilon from the bounded integrand"
        ),
    )


def derive_integral(question: str) -> Derivation | str:
    """The two power-law regimes of ``int_0^L dx/(epsilon + a x^q)``, or the rejection reason."""
    match = INTEGRAL_POWER.search(question)
    if match is None:
        # The remaining integral prompts are Laplace-type integrals over a transcendental exponent.
        return "laplace_reference_not_derivable"
    limit = _fraction(match.group(1))
    denominator = _SPACE.sub("", match.group(2))
    if limit is None or limit <= 0 or "\\epsilon" not in denominator:
        return "integral_reference_not_derivable"
    polynomial = parse_polynomial(denominator.replace("\\epsilon", "", 1).lstrip("+"))
    if polynomial is None or not polynomial.exponents:
        return "integral_reference_not_derivable"
    exponents = polynomial.exponents
    if len(exponents) > 1:
        # The epsilon -> 0 limit is the finite constant int_0^L dx/P(x), not a power of epsilon, so the
        # requested regime formula does not exist and no solver can reproduce an unstable fit.
        return "integral_small_epsilon_limit_is_constant"
    (exponent,) = exponents
    derivation = _integral_monomial(limit, polynomial.term(exponent), exponent)
    return derivation if derivation is not None else "integral_reference_not_derivable"


def derive_nondimensionalization(question: str, shipped: str) -> Derivation | str:
    """The exact ``epsilon`` of a well-posed numeric nondimensionalization, or the rejection reason."""
    match = NONDIMENSIONALIZATION.search(question)
    if match is None:
        return "nondimensionalization_reference_not_derivable"
    leading, middle = int(match.group(2)), int(match.group(3))
    polynomial = parse_polynomial(match.group("body"))
    if polynomial is None:
        return "nondimensionalization_reference_not_derivable"
    # The printed target form assumes the third term is a constant; a third monomial cannot be scaled
    # onto it, so the stored reference answers a different polynomial than the one printed.
    if polynomial.exponents != frozenset({0, leading, middle}):
        return "nondimensionalization_target_exponent_mismatch"
    constant, middle_coefficient, leading_coefficient = (
        polynomial.term(0),
        polynomial.term(middle),
        polynomial.term(leading),
    )
    if constant == 0 or middle_coefficient == 0 or leading_coefficient == 0:
        return "nondimensionalization_reference_not_derivable"
    # x = c y with c^q = |c_0/c_q| makes the middle term +-y^q; dividing by |c_0| leaves
    # epsilon = |c_p/c_0| |c_0/c_q|^(p/q), and the printed target form absorbs the signs into its +-.
    scale = abs(constant / middle_coefficient)
    epsilon = abs(float(leading_coefficient) / float(constant)) * float(scale) ** (leading / middle)
    repaired = f"{epsilon:.{DECIMAL_PLACES}f}"
    if not _agrees_with_source(shipped, float(repaired)):
        return "nondimensionalization_reference_disagrees"
    return Derivation(
        reference=repaired,
        detail=f"epsilon = |c_p/c_0| (c_0/c_q)^(p/q) = {leading_coefficient}/{constant} "
        f"* ({_latex_number(scale)})^({leading}/{middle}) = {epsilon:.10g}",
    )


def _agrees_with_source(shipped: str, repaired: float) -> bool:
    """Whether the source reports ``repaired`` at its own two-decimal precision."""
    reported = _reported_number(shipped)
    return reported is not None and abs(reported - repaired) <= 0.5 * 10**-DECIMAL_PLACES + 1e-9


def _reported_number(text: str) -> float | None:
    match = re.search(r"[-+]?[0-9]*\.?[0-9]+", text)
    return float(match.group()) if match is not None else None


def _root_terms(
    modulus: Fraction, exponent: int, negative: bool, root_scale: int, rank: int
) -> list[tuple[Fraction, int, str]]:
    """Roots of ``x^exponent = +/- modulus / epsilon^root_scale`` as ``(argument, rank, LaTeX)`` triples.

    ``rank`` orders roots that share an argument; the stated contract lists an epsilon-scaled root before a
    constant one, which keeps the order reproducible without comparing moduli that depend on epsilon.
    """
    offset = 1 if negative else 0
    roots = []
    for index in range(exponent):
        numerator = 2 * index + offset
        argument = Fraction(numerator, exponent)
        common = _gcd(numerator, exponent)
        reduced_numerator, reduced_denominator = numerator // common, exponent // common
        if reduced_denominator == 1:
            phase = "1" if reduced_numerator % 2 == 0 else "-1"
        elif reduced_numerator == 1:
            phase = f"e^{{\\frac{{i\\pi}}{{{reduced_denominator}}}}}"
        else:
            phase = f"e^{{\\frac{{{reduced_numerator}i\\pi}}{{{reduced_denominator}}}}}"
        coefficient = "" if modulus == 1 else f"{_latex_base(modulus)} "
        if root_scale:
            numerator_text = f"{coefficient}{phase}".strip()
            term = f"\\frac{{{numerator_text}}}{{\\epsilon^{{\\frac{{1}}{{{root_scale}}}}}}}"
            roots.append((argument, rank, term.replace("\\frac{-", "-\\frac{")))
        else:
            roots.append((argument, rank, f"{coefficient}{phase}".strip()))
    return roots


def _gcd(left: int, right: int) -> int:
    while right:
        left, right = right, left % right
    return left or 1


def _root_list(roots: list[tuple[Fraction, int, str]]) -> str:
    return "[" + ", ".join(term for _, _, term in sorted(roots)) + "]"


EPSILON_MONOMIAL = re.compile(r"\\epsilon x\^(?:\{(?P<braced>[0-9]+)\}|(?P<bare>[0-9]+))")

SYMBOLIC_BRACKET_POLYNOMIAL = re.compile(r"\\\[(.*?)\\\]", re.S)
SYMBOLIC_INLINE_POLYNOMIAL = re.compile(r"\$([^$]+)\$")
SYMBOLIC_TARGET = re.compile(r"\\epsilon\s*y\^\{([0-9]+)\}\s*\+\s*y\^\{([0-9]+)\}\s*\+\s*1")
SYMBOLIC_UNIT = re.compile(r"a_\{[123]\}")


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
    leading, middle = int(target.group(1)), int(target.group(2))
    return polynomial.exponents == frozenset({0, leading, middle})



def derive_polynomial_roots(question: str) -> Derivation | str:
    """Both ``epsilon`` regimes of ``epsilon x^p + s_2 x^q + s_3`` as root sets, small first."""
    match = POLYNOMIAL_ROOTS.search(question)
    if match is None:
        return "polynomial_roots_reference_not_derivable"
    body = match.group("body")
    epsilon_term = EPSILON_MONOMIAL.search(body)
    if epsilon_term is None:
        return "polynomial_roots_reference_not_derivable"
    leading = int(epsilon_term.group("braced") or epsilon_term.group("bare"))
    polynomial = parse_polynomial(body.replace("\\epsilon", ""))
    if polynomial is None:
        return "polynomial_roots_reference_not_derivable"
    exponents = sorted(exponent for exponent in polynomial.exponents if exponent != 0)
    if len(exponents) != 2 or polynomial.term(0) == 0 or leading not in exponents:
        return "polynomial_roots_reference_not_derivable"
    if polynomial.term(leading) != 1:
        # The derivation below assumes a unit coefficient on epsilon x^p.
        return "polynomial_roots_reference_not_derivable"
    middle = exponents[0] if exponents[1] == leading else exponents[1]
    if middle >= leading:
        return "polynomial_roots_reference_not_derivable"
    middle_coefficient, constant = polynomial.term(middle), polynomial.term(0)
    # Small epsilon: epsilon x^p balances s_2 x^q, giving p-q roots, and s_2 x^q + s_3 = 0 gives the rest.
    outer = _root_terms(
        abs(middle_coefficient), leading - middle, middle_coefficient > 0, leading - middle, rank=0
    )
    inner = _root_terms(abs(constant / middle_coefficient), middle, constant / middle_coefficient > 0, 0, rank=1)
    # Large epsilon: every root approaches epsilon x^p + s_3 = 0.
    dominant = _root_terms(abs(constant), leading, constant > 0, leading, rank=0)
    return Derivation(
        reference=f"[{_root_list([*outer, *inner])}, {_root_list(dominant)}]",
        detail=(
            f"small epsilon: {leading - middle} roots of x^{leading - middle} = {-middle_coefficient}/epsilon, "
            f"then {middle} roots of x^{middle} = {-constant}/{middle_coefficient}; "
            f"large epsilon: {leading} roots of x^{leading} = {-constant}/epsilon"
        ),
    )


def _top_level_members(text: str) -> list[str]:
    """Comma-separated members of a bracketed LaTeX list, ignoring commas nested in brackets."""
    if not (text.startswith("[") and text.endswith("]")):
        return [text]
    depth = 0
    members, start = [], 1
    for index, character in enumerate(text[:-1]):
        if index == 0:
            depth = 1
            continue
        if character in "[{":
            depth += 1
        elif character in "]}":
            depth -= 1
        elif character == "," and depth == 1:
            members.append(text[start:index].strip())
            start = index + 1
    members.append(text[start:-1].strip())
    return members


def _duplicates_reference(reference: str) -> bool:
    """Whether a list reference repeats a member, which ``_members_match`` can never satisfy."""
    members = _top_level_members(reference)
    return len(members) != len(set(members))


def repair(kind: str, question: str, shipped: str, extracted: str = "") -> Derivation | str:
    """Dispatch one row by its upstream ``question_type``; a ``str`` is the rejection reason."""
    if kind == "integral":
        derivation = derive_integral(question)
    elif kind == "polynomial_roots":
        derivation = derive_polynomial_roots(question)
    elif kind == "nondimensionalization_numeric":
        derivation = derive_nondimensionalization(question, shipped)
        if derivation == "nondimensionalization_reference_disagrees" and extracted:
            # A few rows ship a truncated reference whose value survives in the extracted answer.
            derivation = derive_nondimensionalization(question, extracted)
    elif kind == "ODE":
        # The ODE prompts ask for a large-x expression past singularities that the ODE supplies no
        # continuation for, so the shipped pairs are unrelated fits joined together.
        return "ode_large_x_reference_not_derivable"
    else:
        return "unsupported_question_type"
    if isinstance(derivation, str):
        return derivation
    if _duplicates_reference(derivation.reference):
        return "duplicate_reference_members"
    return derivation

