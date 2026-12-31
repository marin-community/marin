# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

r"""Grade mathematical answers, either symbolically or as a number with tolerance.

The default anchored profile takes the last ``\boxed{}`` expression or reads a final answer from
the last non-empty line. Strict parsing also recognizes a final display block. References and
unboxed final answers parse as whole LaTeX expressions.
Boxed answers and already-extracted candidates use math-verify's anchored parser. Other profiles
use task-controlled extraction and parser options.
A single labelled choice accepts its letter or value. If its value cannot be parsed,
the grader compares the value as text.

``math_type`` selects the comparison. Set and interval answers allow math-verify's set/relation
comparison, so an expected ``(2, \infty)`` accepts a candidate ``x > 2``. A list is an ordered
comma-separated sequence compared member by member, which accepts the brackets a model does or
does not write around it and keeps a reordered answer wrong. Everything else is one expression.

Expected text outside a choice that math-verify cannot parse raises ``InvalidTask``.
"""

import math
import re
import threading
from collections.abc import Callable, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from fractions import Fraction
from itertools import pairwise
from pathlib import Path
from typing import Any

from verifyit.compat import StrEnum
from verifyit.execution.fork_server import DeadlineExceeded, ForkFailure, call_forked
from verifyit.grade import (
    GradingInfraError,
    InvalidTask,
    Reward,
    empty_output_policy,
    numeric_tolerance,
    read_output,
    scored,
)
from verifyit.modes.extract import (
    BOXED,
    CLAIM_QUALIFIERS,
    boxed_expressions,
    extract_boxed,
    final_math_claim,
    labelled_numeric_or_math_claims,
    last_line,
    math_claim_introducer,
    strip_math_delimiters,
    strip_trailing_sentence_punctuation,
)
from verifyit.numeric import (
    LITERAL,
    NumericCandidateError,
    extract_numeric_candidate,
    numeric_literal,
    trailing_numeric_literals,
)
from verifyit.spec import SECH_ZERO_ERROR, MathProfile, MathSpec, MathType, NumericSpec

SET_TYPES = frozenset({MathType.SET, MathType.INTERVAL})

CLOSERS = {"(": ")", "[": "]", "{": "}"}
STRETCH_COMMANDS = ("\\left", "\\right")
DELIMITER_SIZE = re.compile(r"\\(?:big|Big|bigg|Bigg)[lrm]?(?![A-Za-z])")
"""A fixed delimiter size such as ``\\Big(`` or ``\\bigl[``. The size is presentation only, and the
LaTeX parser rejects it, so a parse removes it first. Operators such as ``\\bigcup`` keep their name."""
MATH_VERIFIER_DEADLINE = "math_verifier_deadline"
MATH_DEADLINE_REFERENCE_PARSE = "reference_parse"
MATH_DEADLINE_CANDIDATE_PARSE = "candidate_parse"
MATH_DEADLINE_COMPARISON = "comparison"
"""Which grading step ran out: the reference parse is a task property, while the
candidate parse and the comparison follow the reply."""
TIMEOUT = 5
"""Seconds math-verify may spend parsing or comparing one expression. Its timeout arms
``signal.alarm``, which only the main thread may do, so a worker thread grades math answers
in a child process."""
GRADE_PROCESS_TIMEOUT = 30.0
"""Wall time for one math grade requested from a worker thread. The grade runs in a child
process whose math-verify timeouts bound each parse and comparison; this deadline also
covers SymPy work those timeouts cannot interrupt, such as one huge integer power. A kill
at this deadline does not say which step ran long, so it is an infrastructure error."""


def _timeout() -> int:
    return TIMEOUT if threading.current_thread() is threading.main_thread() else 0


_DANGLING_OPERATOR = re.compile(r"(?:[<>=+\-*/^]|\\(?:leq?|geq?|lt|gt|neq?|cdot|times))\s*$")
UNBRACED_LOG_INTEGER = re.compile(
    r"(\\log\s*_\s*\{\s*\d+\s*\})\s*(\d{2,})"
    r"(?=\s*(?:[=+\-*/^),;\]]|\\(?:cdot|times|div|pm|mp|right|leq?|geq?|neq?)\b|$))"
)
BRACED_LOG_INTEGER = r"\1{\2}"
PERCENT_SUFFIX = re.compile(r"(?:\\?%|\s+percent)$", re.IGNORECASE)
CURRENCY_AMOUNT = re.compile(rf"\$\s*({LITERAL.pattern})")
PLAIN_QUANTITY = re.compile(rf"({LITERAL.pattern})\s+(?:mm|cm|m|km|mg|g|kg|mL|L)")
TEXT_CONNECTOR_CONTENT = r"\s*(?:and|or)\s*"
TEXT_GROUP_COMMAND = r"\\(?:text|mbox|mathrm)"
TEXT_ALTERNATIVE = re.compile(TEXT_GROUP_COMMAND + r"\s*\{\s*(?:and|or)\s+[^}]+\}", re.IGNORECASE)
_DISPLAY_MATH = re.compile(r"(?<!\\)\\\[(.*?)\\\]|(?<![\\$])\$\$(?!\$)(.*?)\$\$(?!\$)", re.DOTALL)
_DISPLAY_CLAIM_GAP = re.compile(
    r"[\s,;:.]*(?:(?:or|and|equivalently|alternatively|hence|thus|therefore|in other words|which is)\b[\s,;:.]*)?",
    re.IGNORECASE,
)
_DERIVATION_CONNECTIVE = re.compile(r"[\s,;:.]*(?:hence|thus|therefore)\b[\s,;:.]*", re.IGNORECASE)
_ANSWER_VARIABLE = re.compile(r"\\?[A-Za-z][A-Za-z0-9_{}]*")
_SYMBOLIC_LABEL = re.compile(r"[\w\\{}()\[\]|^+\-*/.,\s]+")
NON_CONNECTOR_TEXT_GROUP = re.compile(TEXT_GROUP_COMMAND + r"\{(?!" + TEXT_CONNECTOR_CONTENT + r"\})")
LEADING_LIST_CONNECTOR = re.compile(r"^\\text\{" + TEXT_CONNECTOR_CONTENT + r"\}\s*")
# Unit normalization strips terminal text groups and their powers.
TERMINAL_UNIT_POWER = r"\^(?:[+-]?[0-9]|\{\s*[+-]?[0-9]+\s*\})"
UNIT_GROUP_CONTENT_PATTERN = r"[\s~]*[A-Za-z]+"
TERMINAL_UNIT_GROUP = TEXT_GROUP_COMMAND + r"\{" + UNIT_GROUP_CONTENT_PATTERN + r"\}"
TERMINAL_UNIT_SUFFIX = re.compile(
    rf"(?:{TERMINAL_UNIT_POWER})?(?:\s*(?:/|\\cdot|\\times)\s*{TERMINAL_UNIT_GROUP}(?:{TERMINAL_UNIT_POWER})?)*"
)
UNIT_GROUP_CONTENT = re.compile(UNIT_GROUP_CONTENT_PATTERN)
ORDINAL_SUFFIX = re.compile(r"^(\s*[0-9]+)\^\{\\text\{(?:st|nd|rd|th)\}\}(?=\s*(?:" + TEXT_GROUP_COMMAND + r"\{|$))")

_CHOICE_LETTER = r"[A-E]"
_CHOICE_COMMAND = r"\\(?:textbf|textrm|text|mathbf|mathrm|mbox)"
_CHOICE_FORMATTED_LETTER = rf"{_CHOICE_COMMAND}\s*\{{\s*{_CHOICE_LETTER}\s*\}}"
_CHOICE_PARENTHESIZED = rf"\(\s*(?:{_CHOICE_LETTER}|{_CHOICE_FORMATTED_LETTER})\s*\)"
_CHOICE_PUNCTUATED = rf"{_CHOICE_LETTER}[.)]"
_CHOICE_MARKER = rf"(?:{_CHOICE_PARENTHESIZED}|{_CHOICE_PUNCTUATED})"
_CHOICE_FORMATTED_MARKER = rf"{_CHOICE_COMMAND}\s*\{{\s*{_CHOICE_MARKER}\s*\}}"
_CHOICE_GAP = r"(?:\s|~|\\(?:[ ,:;!]|q?quad\b))"
_CHOICE_SPACING = re.compile(rf"^{_CHOICE_GAP}+")
_UNARY_SIGN = rf"[+-](?!{_CHOICE_GAP}|$)"
_CHOICE_REFERENCE = re.compile(
    rf"{_CHOICE_FORMATTED_MARKER}|{_CHOICE_PARENTHESIZED}(?={_CHOICE_GAP}|\.?[0-9]|{_UNARY_SIGN})"
    rf"|{_CHOICE_PUNCTUATED}(?={_CHOICE_GAP})"
)
_CHOICE_CANDIDATE = re.compile(
    rf"{_CHOICE_FORMATTED_MARKER}|{_CHOICE_FORMATTED_LETTER}|{_CHOICE_MARKER}|{_CHOICE_LETTER}(?={_CHOICE_GAP}|$)"
)
_CHOICE_ANSWER_PREFIX = re.compile(rf"^{CLAIM_QUALIFIERS}answer(?:\s+is\b|\s*:)\s*", re.IGNORECASE)
_CHOICE_CONNECTOR = rf"(?:{_CHOICE_COMMAND}\s*\{{{TEXT_CONNECTOR_CONTENT}\}}|\b(?:and|or)\b)"
_CHOICE_LIST_SEPARATOR = re.compile(rf"(?:,(?:{_CHOICE_GAP}*{_CHOICE_CONNECTOR})?|{_CHOICE_CONNECTOR}){_CHOICE_GAP}*")
_CHOICE_VARIABLE = re.compile(rf"{_CHOICE_LETTER}|\(\s*{_CHOICE_LETTER}\s*\)")
_INFIX_OPERATOR = re.compile(rf"[+-](?={_CHOICE_GAP}|$)|[*/^=<>]|\\(?:cdot|times|div|leq?|geq?|neq?)\b")


def _split_choice(text: str, label_pattern: re.Pattern[str]) -> tuple[str, str] | None:
    match = label_pattern.match(text)
    if match is None:
        return None
    value = _CHOICE_SPACING.sub("", text[match.end() :])
    # The first operand of an infix expression can look like a choice label.
    if _CHOICE_VARIABLE.fullmatch(match[0]) and _INFIX_OPERATOR.match(value):
        return None
    letter = re.search(_CHOICE_LETTER, match[0])
    assert letter is not None
    return letter[0], value


def _unwrap_math_delimiters(text: str, punctuation: str = ".,") -> str:
    """Strip outer math delimiters and at most one surrounding sentence mark."""
    stripped = strip_trailing_sentence_punctuation(text, punctuation)
    inner = strip_math_delimiters(stripped)
    if inner != stripped:
        return strip_trailing_sentence_punctuation(inner, punctuation)
    return inner


def _unwrap_choice_text(text: str) -> str:
    return _unwrap_math_delimiters(text, ".")


def _choice_value_text(text: str) -> str:
    return re.sub(_CHOICE_GAP, "", text)


def math_reference_choice(text: str) -> tuple[str, str] | None:
    """Return the label and value of a single anchored choice reference."""
    choice = _split_choice(strip_math_delimiters(text), _CHOICE_REFERENCE)
    if choice is None or not choice[1]:
        return None
    label, value = choice
    for separator in _CHOICE_LIST_SEPARATOR.finditer(value):
        pattern = _CHOICE_CANDIDATE if separator.start() == 0 else _CHOICE_REFERENCE
        if pattern.match(value, separator.end()):
            return None
    return label, _unwrap_choice_text(value)


def _math_verify_parse(text: str, extraction_config: Sequence[object] | None = None, **kwargs: Any) -> list:
    """Parse math, retaining trailing variables that unit normalization removed."""
    from math_verify import parse  # noqa: PLC0415
    from math_verify.parser import ExprExtractionConfig, LatexExtractionConfig  # noqa: PLC0415

    configs = list(extraction_config or [LatexExtractionConfig(), ExprExtractionConfig()])
    parsed = parse(text, extraction_config=configs, **kwargs)
    if not any(isinstance(item, str) and _DANGLING_OPERATOR.search(item) for item in parsed):
        return parsed
    unitless = [
        (
            replace(config, normalization_config=replace(config.normalization_config, units=False))
            if isinstance(config, LatexExtractionConfig)
            else config
        )
        for config in configs
    ]
    return parse(text, extraction_config=unitless, **kwargs)


def _prepare_math_latex(text: str) -> str:
    # Keep the full integer argument when the LaTeX normalizer repairs adjacent operators.
    value = DELIMITER_SIZE.sub("", _unwrap_math_delimiters(text))
    return UNBRACED_LOG_INTEGER.sub(BRACED_LOG_INTEGER, value.replace("°", r"^\circ"))


def _parse(text: str, strip_units: bool) -> list:
    """Parse a candidate as anchored LaTeX, else as written."""
    from math_verify.parser import ExprExtractionConfig, LatexExtractionConfig  # noqa: PLC0415

    timeout = _timeout()
    latex = LatexExtractionConfig()
    if not strip_units:
        latex = replace(latex, normalization_config=replace(latex.normalization_config, units=False))
    extraction_config = [latex, ExprExtractionConfig()]
    value = _prepare_math_latex(text)
    return _math_verify_parse(
        f"${value}$",
        extraction_config=extraction_config,
        parsing_timeout=timeout,
        raise_on_error=True,
    ) or _math_verify_parse(
        DELIMITER_SIZE.sub("", text),
        extraction_config=extraction_config,
        parsing_timeout=timeout,
        raise_on_error=True,
    )


def _parse_whole_expression(text: str, *, strip_units: bool = True) -> tuple[list, bool]:
    """Return a whole LaTeX parse and the unit-stripping policy for matching candidates."""
    from math_verify.utils import timeout  # noqa: PLC0415

    return timeout(_timeout())(_parse_normalized_expression)(text, strip_units=strip_units)


def _parse_normalized_expression(text: str, *, strip_units: bool) -> tuple[list, bool]:
    from latex2sympy2_extended import latex2sympy  # noqa: PLC0415
    from math_verify.grader import should_treat_as_complex  # noqa: PLC0415

    result = _normalize_whole_expression(text, strip_units=strip_units)
    if result is None:
        return [], False
    normalized, use_stripped = result
    # Parse directly so math-verify cannot recover an inner fragment or the last equation.
    parsed = latex2sympy(
        normalized, is_real=not should_treat_as_complex(normalized), convert_degrees=False, normalization_config=None
    )
    return ([parsed] if parsed is not None else []), use_stripped


def _normalize_whole_expression(text: str, *, strip_units: bool) -> tuple[str, bool] | None:
    from latex2sympy2_extended import normalize_latex  # noqa: PLC0415
    from math_verify.parser import LatexExtractionConfig  # noqa: PLC0415

    # Normalization would otherwise leave a dangling exponent before an ordinal text group.
    value = ORDINAL_SUFFIX.sub(r"\1", _prepare_math_latex(text))
    text_groups = list(NON_CONNECTOR_TEXT_GROUP.finditer(value))
    symbolic_text_group = False
    if re.search(r"(?<!\\)\$", value) or any(delimiter in value for delimiter in (r"\(", r"\)", r"\[", r"\]")):
        return None
    for text_group in text_groups:
        # Unit normalization removes a terminal text-group suffix. It can
        # also swallow any intervening expression up to the final closing brace.
        _, first_close = _scan_brackets(value[text_group.end() - 1 :])
        if first_close is None:
            return None
        group_contents = value[text_group.end() : text_group.end() + first_close - 1]
        suffix = value[text_group.end() + first_close :].strip()
        terminal_unit_suffix = TERMINAL_UNIT_SUFFIX.fullmatch(suffix)
        if (
            suffix
            and terminal_unit_suffix
            and not re.fullmatch(TERMINAL_UNIT_POWER, suffix)
            and not UNIT_GROUP_CONTENT.fullmatch(group_contents)
        ):
            return None
        if suffix and not terminal_unit_suffix:
            prefix = value[: text_group.start()].rstrip()
            upright_symbol = text_group.group() == r"\mathrm{" and len(group_contents) == 1 and group_contents.isalpha()
            no_gap_before_group = text_group.start() > 0 and not value[text_group.start() - 1].isspace()
            if not re.fullmatch(r"[^\s~]+", group_contents) or (
                prefix and prefix[-1] not in "([{=+-*/^" and not upright_symbol and not no_gap_before_group
            ):
                return None
            # A text symbol starting a term or adjacent to one is part of the expression.
            symbolic_text_group = True
        if text_group.start() == 0 and len(group_contents.split()) > 4:
            return None
    latex = LatexExtractionConfig(boxed_match_priority=-1)

    normalized = normalize_latex(value, config=latex.normalization_config)
    use_stripped = strip_units and not symbolic_text_group and (bool(text_groups) or normalized == value)
    if text_groups and _DANGLING_OPERATOR.search(normalized):
        # A terminal text symbol can be the operand that unit normalization removed.
        use_stripped = False
    if not use_stripped:
        # Other normalization changes, such as \dfrac -> \frac, do not imply a stripped unit.
        with_units = normalize_latex(value, config=replace(latex.normalization_config, units=False))
        use_stripped = strip_units and not symbolic_text_group and normalized == with_units
        normalized = with_units
    return normalized, use_stripped


def _parse_reference(text: str) -> tuple[list, bool]:
    """Parse a reference and return whether to strip units from its candidates."""
    try:
        return _parse_whole_expression(text)
    except Exception as error:
        raise InvalidTask(f"math-verify cannot parse expected {text!r}") from error


def _parse_unboxed_candidate(text: str, strip_units: bool) -> list:
    from math_verify.errors import TimeoutException  # noqa: PLC0415

    try:
        return _parse_final_expression(text, strip_units)
    except (Exception, TimeoutException):
        # A failed candidate parse, including a deadline, scores as an unreadable reply.
        return []


def _parse_final_expression(text: str, strip_units: bool) -> list:
    value = _unwrap_math_delimiters(text)
    if not value or TEXT_ALTERNATIVE.search(value, 1):
        return []
    if currency := CURRENCY_AMOUNT.fullmatch(value):
        value = currency[1]
    if strip_units and (quantity := PLAIN_QUANTITY.fullmatch(value)):
        value = quantity[1]
    # Preserve whole numeric percentages across the supported ANTLR versions.
    if suffix := PERCENT_SUFFIX.search(value):
        try:
            percentage = numeric_literal(value[: suffix.start()])
        except ValueError:
            pass
        else:
            from sympy import Rational  # noqa: PLC0415

            return [Rational(percentage.numerator, percentage.denominator * 100)]
    parsed, _ = _parse_whole_expression(value, strip_units=strip_units)
    return parsed


def _as_list(value: Any) -> list:
    return value if isinstance(value, list) else [value]


def _is_relation_chain(value: Any) -> bool:
    from sympy import And  # noqa: PLC0415
    from sympy.core.relational import Relational  # noqa: PLC0415

    return isinstance(value, And) and all(isinstance(arg, Relational) for arg in value.args)


def _is_undefined(value: object) -> bool:
    from sympy import Basic, S  # noqa: PLC0415

    return isinstance(value, Basic) and value.has(S.NaN, S.ComplexInfinity)


def _check_defined_reference(value: object) -> None:
    if _is_undefined(value):
        raise InvalidTask(f"the reference parses to an undefined value: {value}")


def _verify(expected: Any, candidate: Any, allow_set_relation_comp: bool = False) -> bool:
    """Whether any expected parse equals any candidate parse."""
    return any(
        _verify_pair(gold, target, allow_set_relation_comp)
        for gold in _as_list(expected)
        for target in _as_list(candidate)
    )


def _scalar_equation_residuals_match(sides: tuple[object, object, object, object]) -> bool:
    from sympy import Add, Dummy, Expr, Float, Limit, Rational, acos, pi, simplify  # noqa: PLC0415

    def normalize_scalar_sides(expressions: tuple[Expr, ...]) -> tuple[Expr, ...]:
        # Keep distinct limits opaque and convert finite decimals before removing rational content.
        atoms = {atom for expression in expressions for atom in expression.atoms(Limit, Float)}
        replacements = {}
        for atom in atoms:
            if isinstance(atom, Limit):
                replacements[atom] = Dummy()
            elif isinstance(atom, Float) and atom.is_finite:
                value = numeric_literal(str(atom))
                replacements[atom] = Rational(value.numerator, value.denominator)
        return tuple(expression.xreplace(replacements) for expression in expressions) if replacements else expressions

    def same_residual(gold_gap: Expr, target_gap: Expr) -> bool:
        for difference in (Add(gold_gap, -target_gap), Add(gold_gap, target_gap)):
            reduced = simplify(difference, doit=False)
            if reduced.is_zero is True:
                return True
            # Principal arccos reflects across pi/2 on its real domain [-1, 1].
            reflections = {
                term: pi - acos(-argument)
                for term in reduced.atoms(acos)
                if isinstance(argument := term.args[0], Rational)
                and argument.is_negative
                and Add(argument, 1).is_nonnegative
            }
            if reflections and simplify(reduced.xreplace(reflections), doit=False).is_zero is True:
                return True
        return False

    match sides:
        case (Expr() as reference_left, Expr() as reference_right, Expr() as candidate_left, Expr() as candidate_right):
            normalized = normalize_scalar_sides((reference_left, reference_right, candidate_left, candidate_right))
        case _:
            return False
    if not all(side.is_commutative for side in normalized):
        return False
    gold_left, gold_right, target_left, target_right = normalized
    gold_gap = Add(gold_left, -gold_right)
    target_gap = Add(target_left, -target_right)
    if gold_gap.free_symbols and target_gap.free_symbols:
        gold_content, gold_primitive = gold_gap.as_content_primitive()
        target_content, target_primitive = target_gap.as_content_primitive()
        if gold_content == target_content:
            return same_residual(gold_primitive, target_primitive)
        # Parsing can retain unevaluated terms such as 0*b. A constant residual keeps its magnitude.
        if (
            gold_primitive.free_symbols
            and target_primitive.free_symbols
            and same_residual(gold_primitive, target_primitive)
            and simplify(gold_primitive, doit=False).free_symbols
        ):
            return True
    return same_residual(gold_gap, target_gap)


def _compare_equations(gold: object, target: object) -> bool | None:
    """Compare a pair of equations, returning None for other pairs."""
    from math_verify.utils import timeout  # noqa: PLC0415
    from sympy import Eq, MatrixBase  # noqa: PLC0415

    if not isinstance(gold, Eq) or not isinstance(target, Eq):
        return None
    if gold == target or gold == target.reversed:
        return True

    @timeout(_timeout())
    def compare() -> bool:
        sides = (gold.lhs, gold.rhs, target.lhs, target.rhs)
        if all(isinstance(side, MatrixBase) for side in sides):
            if len({side.shape for side in sides}) != 1:
                return False
            return all(_scalar_equation_residuals_match(entries) for entries in zip(*sides, strict=True))
        return _scalar_equation_residuals_match(sides)

    return compare()


def _verify_pair(gold: Any, target: Any, allow_set_relation_comp: bool) -> bool:
    from math_verify import verify  # noqa: PLC0415
    from sympy import Eq, Ne, Set  # noqa: PLC0415

    # A set reply is compared with the whole chain: math-verify turns a reference relation
    # into a set when the reply is a set, so [1, 2] matches 1 <= x <= 2.
    if (
        (_is_relation_chain(gold) or _is_relation_chain(target))
        and not isinstance(target, Set)
        and (not allow_set_relation_comp or _is_relation_chain(gold) == _is_relation_chain(target))
    ):
        # A chain a < b < c parses as a conjunction of relations, which SymPy
        # deduplicates (m < -n < n < -m keeps two: n < -m is m < -n) and orders.
        # math-verify zips two conjunctions in order with strict=True and raises
        # when their lengths differ (huggingface/Math-Verify#93). Two conjunctions
        # state the same constraints when each relation of one matches one of the other.
        gold_relations = gold.args if _is_relation_chain(gold) else (gold,)
        target_relations = target.args if _is_relation_chain(target) else (target,)
        return all(
            any(_verify_pair(g, t, allow_set_relation_comp) for t in target_relations) for g in gold_relations
        ) and all(any(_verify_pair(g, t, allow_set_relation_comp) for g in gold_relations) for t in target_relations)
    if isinstance(gold, Ne) or isinstance(target, Ne):
        # math-verify's relation table lacks Unequality. a != b holds exactly where
        # a = b fails, so two unequalities match when their equations do.
        if not (isinstance(gold, Ne) and isinstance(target, Ne)):
            return False
        gold, target = Eq(gold.lhs, gold.rhs, evaluate=False), Eq(target.lhs, target.rhs, evaluate=False)
    _check_defined_reference(gold)
    if _is_undefined(target):
        # math-verify refuses to compare nan or zoo; a reference that is defined
        # cannot equal it.
        return False
    try:
        # An empty solution list from math-verify does not establish equivalence.
        equation_match = _compare_equations(gold, target)
        if equation_match is not None:
            return equation_match
        return verify(
            gold,
            target,
            allow_set_relation_comp=allow_set_relation_comp,
            timeout_seconds=_timeout(),
            raise_on_error=True,
        )
    except Exception as error:
        # A comparison failure not handled above: neither a verdict on the answer nor
        # a property of the task, so it surfaces instead of scoring silently.
        raise GradingInfraError(f"math-verify could not compare: {type(error).__name__}: {error}") from error


def _is_expression(parsed: list) -> bool:
    """Whether math-verify recovered an expression rather than only the original string."""
    return any(not isinstance(item, str) for item in parsed)


def _scan_brackets(value: str) -> tuple[list[tuple[int, int]], int | None]:
    """Walk ``value`` once, tracking bracket nesting.

    Returns the spans of the comma-separated top-level members — commas inside brackets
    never split — and the index where the bracket stack first empties again, which for a
    ``value[0]`` that opens a bracket is exactly where its pair closes.
    """
    spans: list[tuple[int, int]] = []
    stack: list[str] = []
    first_close: int | None = None
    start = 0
    for index, char in enumerate(value):
        if char in CLOSERS:
            stack.append(CLOSERS[char])
        elif stack and char == stack[-1]:
            stack.pop()
            if not stack and first_close is None:
                first_close = index
        elif char == "," and not stack:
            spans.append((start, index))
            start = index + 1
    spans.append((start, len(value)))
    return spans, first_close


def _split_members(text: str) -> list[str]:
    """The comma-separated members of a sequence, ignoring commas nested inside brackets.

    One optional layer of enclosing brackets is dropped, so ``[1, 2]`` and ``1, 2`` read alike,
    but only when the first bracket opens the whole text — its balanced close at the last
    character: ``[1, 2], [3, 4]`` keeps both bracketed members, and ``(1,2),(3,4)`` keeps both
    parenthesized pairs.
    """
    value = DELIMITER_SIZE.sub("", _unwrap_math_delimiters(text, "."))
    for command in STRETCH_COMMANDS:
        value = value.replace(command, "")
    value = value.strip()
    spans, first_close = _scan_brackets(value)
    if len(value) > 1 and value[0] in CLOSERS and value[-1] == CLOSERS[value[0]] and first_close == len(value) - 1:
        # The first opener encloses the whole text: the members are its interior's top level.
        value = value[1:-1]
        spans = _scan_brackets(value)[0]
    return [value[start:end].strip() for start, end in spans]


class MathMemberPolicy(StrEnum):
    FINITE = "finite"
    LITERAL_SYMBOLIC = "literal_symbolic"


def canonical_math_members(text: str, *, policy: MathMemberPolicy = MathMemberPolicy.FINITE) -> tuple[str, ...]:
    """Prepare finite exact constants for Exact multiset grading inside a bounded worker.

    Tokens encode canonical expressions as hex so commas inside symbolic constructors
    cannot become Exact member separators. The literal-symbolic policy keeps parsed
    variable expressions as raw text; undefined expressions never become literal tokens.
    """
    from latex2sympy2_extended import NormalizationConfig  # noqa: PLC0415
    from math_verify.parser import LatexExtractionConfig  # noqa: PLC0415
    from sympy import Expr, Float, Rational, nan, oo, simplify, srepr, zoo  # noqa: PLC0415

    if not isinstance(policy, MathMemberPolicy):
        raise ValueError("unknown math member policy")
    strict_latex = LatexExtractionConfig(
        normalization_config=NormalizationConfig(
            basic_latex=True, units=False, malformed_operators=False, nits=False, boxed="none", equations=False
        )
    )
    if not isinstance(text, str) or not text.strip():
        raise ValueError("math members require nonempty text")
    tokens = []
    for member in _split_members(text):
        if re.fullmatch(
            r"[+-]?(?:nan|inf|infinity|\\(?:mathrm|text|operatorname)\{(?:nan|inf|infinity)\})",
            member,
            flags=re.IGNORECASE,
        ):
            raise ValueError("math member must be finite")
        if re.fullmatch(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?", member):
            value = Rational(member)
        else:
            parsed = [
                value
                for value in _math_verify_parse(
                    f"${member}$", extraction_config=[strict_latex], parsing_timeout=_timeout(), raise_on_error=True
                )
                if not isinstance(value, str)
            ]
            if len(parsed) != 1:
                raise ValueError("math member is missing or ambiguous")
            value = parsed[0]
        canonical = simplify(value) if isinstance(value, Expr) else value
        if isinstance(canonical, Expr) and canonical.has(nan, zoo, oo, -oo):
            raise ValueError("math member must be finite")
        if isinstance(value, Expr) and value.free_symbols and policy is MathMemberPolicy.LITERAL_SYMBOLIC:
            tokens.append("literal:" + member.encode("utf-8").hex())
            continue
        if (
            not isinstance(value, Expr)
            or value.free_symbols
            or not value.is_commutative
            or getattr(value, "is_finite", None) is not True
            or value.has(Float)
        ):
            raise ValueError("math member must be a finite exact constant")
        if canonical.free_symbols or getattr(canonical, "is_finite", None) is not True or canonical.has(Float):
            raise ValueError("math member cannot be normalized exactly")
        tokens.append(srepr(canonical).encode("utf-8").hex())
    return tuple(tokens)


def _candidate_parse(parse: Callable[[], list]) -> list:
    """A candidate's parse, empty when SymPy cannot build its literal."""
    from sympy import SympifyError  # noqa: PLC0415

    try:
        return parse()
    except (SympifyError, SyntaxError):
        return []


def _members_match(expected: list[list], candidate: list[list]) -> bool:
    return all(
        bool(parsed_candidate) and _verify(parsed_expected, parsed_candidate)
        for parsed_expected, parsed_candidate in zip(expected, candidate, strict=True)
    )


def _additive_constant_match(expected: list, candidate: list) -> bool:
    """Compare finite scalar expressions modulo a finite additive constant."""
    from math_verify.utils import timeout  # noqa: PLC0415
    from sympy import Expr, exp, nan, oo, simplify, zoo  # noqa: PLC0415
    from sympy.matrices.expressions import MatrixExpr  # noqa: PLC0415

    @timeout(_timeout())
    def difference_of(gold, prediction):
        return simplify((gold - prediction).rewrite(exp))

    for gold in expected:
        for prediction in candidate:
            if not all(isinstance(value, Expr) and not isinstance(value, MatrixExpr) for value in (gold, prediction)):
                continue
            if any(value.has(nan, zoo, oo, -oo) for value in (gold, prediction)):
                continue
            difference = difference_of(gold, prediction)
            if not difference.free_symbols and difference.is_finite is True:
                return True
    return False


def _exponential_identity(expected: list, candidate: list) -> bool:
    """Prove equivalence of expanded powers with symbolic exponents."""
    from math_verify.utils import timeout  # noqa: PLC0415
    from sympy import Add, Expr, Mul, Pow, exp, expand_log, simplify  # noqa: PLC0415

    @timeout(_timeout())
    def agrees(gold: Expr, answer: Expr) -> bool:
        difference = Add(gold.rewrite(exp), Mul(-1, answer.rewrite(exp)))
        return simplify(expand_log(difference)).is_zero is True

    return any(
        agrees(gold, answer)
        for gold in expected
        for answer in candidate
        if isinstance(gold, Expr)
        and isinstance(answer, Expr)
        and gold.free_symbols == answer.free_symbols
        and any(power.exp.free_symbols and power.base.is_positive for power in gold.atoms(Pow) | answer.atoms(Pow))
    )


def _positive_symbol_match(expected: list, candidate: list, positive_symbols: tuple[str, ...]) -> bool:
    """Prove scalar equality after applying only the contract's positive assumptions."""
    from math_verify.utils import timeout  # noqa: PLC0415
    from sympy import Eq, Expr, Symbol, simplify  # noqa: PLC0415
    from sympy.matrices.expressions import MatrixExpr  # noqa: PLC0415

    def value_of(target, gold):
        # A single equation can label the scalar result with a symbol absent from the reference.
        if isinstance(target, Eq) and isinstance(target.lhs, Symbol) and target.lhs not in gold.free_symbols:
            return target.rhs
        return target

    @timeout(_timeout())
    def equal_under_assumptions(gold, target) -> bool:
        replacements = {
            symbol: Symbol(symbol.name, positive=True)
            for symbol in gold.free_symbols | target.free_symbols
            if symbol.name in positive_symbols
        }
        return simplify(gold.xreplace(replacements) - target.xreplace(replacements)) == 0

    return any(
        equal_under_assumptions(gold, target)
        for gold in expected
        if isinstance(gold, Expr)
        and not isinstance(gold, MatrixExpr)
        and gold.is_commutative
        and not _is_undefined(gold)
        for target in (value_of(reply, gold) for reply in candidate)
        if isinstance(target, Expr)
        and not isinstance(target, MatrixExpr)
        and target.is_commutative
        and not _is_undefined(target)
    )


def validate_math(spec: MathSpec) -> None:
    """Check the parsing policy; the reference itself is parsed only when grading."""
    empty_output_policy(spec)
    if type(spec.allow_additive_constant) is not bool:
        raise InvalidTask("allow_additive_constant must be boolean")
    if not isinstance(spec.reject_conflicting_boxes, bool):
        raise InvalidTask("reject_conflicting_boxes must be boolean")
    if not isinstance(spec.profile, MathProfile) or not isinstance(spec.math_type, MathType):
        raise InvalidTask("unknown math parsing profile or math_type")
    if (
        not isinstance(spec.positive_symbols, tuple)
        or any(
            not isinstance(name, str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", name)
            for name in spec.positive_symbols
        )
        or len(set(spec.positive_symbols)) != len(spec.positive_symbols)
    ):
        raise InvalidTask("positive_symbols must contain unique symbol names")
    if spec.positive_symbols and spec.math_type is not MathType.SCALAR:
        raise InvalidTask("positive_symbols requires scalar math_type")


def grade_math_candidate(spec: MathSpec, candidate: str) -> Reward:
    """Score extracted math content under the task's parsing profile."""
    return _grade_extracted_math(spec, candidate, _parse)


def _grade_extracted_math(
    spec: MathSpec, candidate: str, parse_candidate: Callable[[str, bool], list], other_claims: tuple[str, ...] = ()
) -> Reward:
    validate_math(spec)
    if threading.current_thread() is threading.main_thread():
        return _grade_with_deadlines(spec, candidate, parse_candidate, other_claims)
    return _grade_in_child(spec, candidate, parse_candidate, other_claims)


def _grade_with_deadlines(
    spec: MathSpec, candidate: str, parse_candidate: Callable[[str, bool], list], other_claims: tuple[str, ...] = ()
) -> Reward:
    from math_verify.errors import TimeoutException  # noqa: PLC0415

    try:
        verdict = _grade_math_candidate(spec, candidate, parse_candidate)
        if verdict.reward == 1.0:
            for box in other_claims:
                if box != candidate and (not box or _grade_math_candidate(spec, box, parse_candidate).reward != 1.0):
                    return scored(0.0, reason="conflicting_boxed_answers", expected=spec.expected)
        return verdict
    except _ComparisonDeadline:
        # A reply SymPy cannot compare in time is not shown equal to the reference.
        return scored(
            0.0,
            reason=MATH_VERIFIER_DEADLINE,
            phase=MATH_DEADLINE_COMPARISON,
            extracted=candidate,
            expected=spec.expected,
        )
    except TimeoutException as error:
        # This backend exception inherits BaseException, unlike Python's TimeoutError.
        # Phase-tagged deadlines are raised by _deadline_phase below; this catch is the
        # fallback for any site outside a tagged phase.
        raise GradingInfraError("math verifier deadline exhausted", code=MATH_VERIFIER_DEADLINE) from error


def _grade_in_child(
    spec: MathSpec, candidate: str, parse_candidate: Callable[[str, bool], list], other_claims: tuple[str, ...] = ()
) -> Reward:
    """Grade in a forked child, whose main thread arms math-verify's timeouts.

    A thread running SymPy cannot be stopped, so a child that misses
    ``GRADE_PROCESS_TIMEOUT`` is killed. The kill does not say whether the reference,
    the reply or the host ran long, so it raises ``GradingInfraError``.
    """
    try:
        return call_forked(
            _grade_with_deadlines,
            spec,
            candidate,
            parse_candidate,
            other_claims,
            timeout=GRADE_PROCESS_TIMEOUT,
            preload=(__name__, "math_verify"),
        )
    except DeadlineExceeded as error:
        raise GradingInfraError("math grading process missed its deadline", code=MATH_VERIFIER_DEADLINE) from error
    except ForkFailure as error:
        raise GradingInfraError("math grading process ended without a result") from error


class _ComparisonDeadline(Exception):
    """math-verify ran out of time comparing a parsed reply with the reference."""


@contextmanager
def _deadline_phase(phase: str):
    """Re-raise a math-verify deadline from one grading step with its phase tagged.

    The reference parse is a property of the task; the candidate parse and the
    comparison follow the reply. A comparison deadline scores the reply 0.
    """
    from math_verify.errors import TimeoutException  # noqa: PLC0415

    try:
        yield
    except TimeoutException as error:
        if phase == MATH_DEADLINE_COMPARISON:
            raise _ComparisonDeadline from error
        raise GradingInfraError("math verifier deadline exhausted", code=MATH_VERIFIER_DEADLINE, phase=phase) from error


def _grade_raw_math(spec: MathSpec, candidate: str) -> Reward:
    from math_verify.errors import TimeoutException  # noqa: PLC0415
    from math_verify.parser import ExprExtractionConfig, LatexExtractionConfig  # noqa: PLC0415
    from math_verify.utils import timeout  # noqa: PLC0415

    @timeout(_timeout())
    def strings_of(values):
        return [str(value) for value in values]

    if spec.math_type is not MathType.SCALAR:
        raise InvalidTask("raw math profile requires scalar math_type")
    if BOXED in candidate:
        boxed = extract_boxed(candidate)
        candidate = f"\\boxed{{{boxed}}}" if boxed else ""
    gold_text = f"\\boxed{{{spec.expected}}}"
    with _deadline_phase(MATH_DEADLINE_REFERENCE_PARSE):
        expected = _math_verify_parse(
            gold_text, extraction_config=[LatexExtractionConfig()], parsing_timeout=_timeout(), raise_on_error=True
        )
    if not _is_expression(expected):
        raise InvalidTask("raw math profile could not parse the reference")
    with _deadline_phase(MATH_DEADLINE_CANDIDATE_PARSE):
        parsed = _math_verify_parse(
            candidate,
            extraction_config=[ExprExtractionConfig(), LatexExtractionConfig()],
            parsing_timeout=_timeout(),
            raise_on_error=True,
        )
    with _deadline_phase(MATH_DEADLINE_COMPARISON):
        match = bool(parsed) and _verify(expected, parsed)
        if not match and spec.positive_symbols:
            match = _positive_symbol_match(expected, parsed, spec.positive_symbols)
        chosen = None
        if parsed:
            try:
                gold_strings = strings_of(expected)
                prediction_strings = strings_of(parsed)
                chosen = next(
                    (value for value in prediction_strings if any(_verify(gold, value) for gold in gold_strings)),
                    prediction_strings[0],
                )
            except TimeoutException:
                # parsed_candidate is a diagnostic; running out of time on it leaves the verdict as is.
                chosen = None
        if not match and spec.allow_additive_constant:
            latex_prediction = _math_verify_parse(
                candidate, extraction_config=[LatexExtractionConfig()], parsing_timeout=_timeout(), raise_on_error=True
            )
            match = _additive_constant_match(expected, latex_prediction)
            if match:
                chosen = next(
                    strings_of([value])[0] for value in latex_prediction if _additive_constant_match(expected, [value])
                )
    return scored(float(match), extracted=candidate, expected=spec.expected, parsed_candidate=chosen)


def _grade_math_candidate(spec: MathSpec, candidate: str, parse_candidate: Callable[[str, bool], list]) -> Reward:
    if spec.profile is MathProfile.RAW:
        return _grade_raw_math(spec, candidate)
    if spec.profile is MathProfile.BOXED:

        if spec.math_type is not MathType.SCALAR:
            raise InvalidTask("boxed math profile requires scalar math_type")
        with _deadline_phase(MATH_DEADLINE_REFERENCE_PARSE):
            expected = _math_verify_parse(f"\\boxed{{{spec.expected}}}", parsing_timeout=_timeout(), raise_on_error=True)
        if not expected:
            raise InvalidTask("math-verify cannot parse boxed reference")
        with _deadline_phase(MATH_DEADLINE_CANDIDATE_PARSE):
            parsed = _candidate_parse(
                lambda: _math_verify_parse(f"\\boxed{{{candidate}}}", parsing_timeout=_timeout(), raise_on_error=True)
            )
        if not parsed:
            return scored(0.0, reason="missing_parse", expected_parsed=bool(expected), candidate_parsed=bool(parsed))
        with _deadline_phase(MATH_DEADLINE_COMPARISON):
            match = bool(_verify(expected, parsed)) or _exponential_identity(expected, parsed)
            if not match and spec.positive_symbols:
                match = _positive_symbol_match(expected, parsed, spec.positive_symbols)
            if not match and spec.allow_additive_constant:
                match = _additive_constant_match(expected, parsed)
        return scored(float(match), extracted=candidate, expected=spec.expected)
    choice = math_reference_choice(spec.expected)
    if choice is not None:
        return _grade_math_choice(spec, candidate, choice, parse_candidate)
    references = _parse_anchored_reference(spec, spec.expected)
    return _grade_parsed_math(spec, candidate, references, parse_candidate, extracted=candidate)


def _parse_anchored_reference(spec: MathSpec, reference: str) -> list[tuple[list, bool]]:
    if spec.math_type is MathType.LIST:
        # A connector after a list comma normalizes to another leading comma.
        members = [LEADING_LIST_CONNECTOR.sub("", member) for member in _split_members(reference)]
    else:
        members = [reference]
    with _deadline_phase(MATH_DEADLINE_REFERENCE_PARSE):
        references = [_parse_reference(member) for member in members]
        for parsed, _ in references:
            if not _is_expression(parsed):
                raise InvalidTask(f"math-verify cannot parse expected {spec.expected!r}")
            for value in parsed:
                _check_defined_reference(value)
    return references


def _grade_math_choice(
    spec: MathSpec, candidate: str, choice: tuple[str, str], parse_candidate: Callable[[str, bool], list]
) -> Reward:
    label, reference = choice
    try:
        references = _parse_anchored_reference(spec, reference)
    except InvalidTask:
        # The source label still identifies the option when the parser rejects its value.
        references = None

    answer = _unwrap_choice_text(_CHOICE_ANSWER_PREFIX.sub("", candidate.strip()))
    selection = _split_choice(answer, _CHOICE_CANDIDATE)
    if selection:
        selected_label, answer = selection
        if selected_label != label or not answer:
            return scored(float(selected_label == label), extracted=candidate, expected=spec.expected)
        answer = _unwrap_choice_text(answer)
    if references is None:
        text = _choice_value_text(answer)
        match = bool(text) and text == _choice_value_text(reference)
        return scored(float(match), extracted=candidate, expected=spec.expected)
    return _grade_parsed_math(spec, answer, references, parse_candidate, extracted=candidate)


def _grade_parsed_math(
    spec: MathSpec,
    answer: str,
    references: list[tuple[list, bool]],
    parse_candidate: Callable[[str, bool], list],
    *,
    extracted: str,
) -> Reward:
    expected = [parsed for parsed, _ in references]
    is_list = spec.math_type is MathType.LIST
    candidate_members = _split_members(answer) if is_list else [answer]
    if len(candidate_members) != len(expected):
        return scored(0.0, extracted=extracted, expected=spec.expected)
    with _deadline_phase(MATH_DEADLINE_CANDIDATE_PARSE):
        parsed = _candidate_parse(
            lambda: [
                parse_candidate(member, strip_units)
                for member, (_, strip_units) in zip(candidate_members, references, strict=True)
            ]
        )
    if not any(parsed):
        return scored(0.0, reason="unparsable", extracted=extracted, expected=spec.expected)

    with _deadline_phase(MATH_DEADLINE_COMPARISON):
        if is_list:
            match = _members_match(expected, parsed)
        else:
            match = _verify(expected[0], parsed[0], allow_set_relation_comp=spec.math_type in SET_TYPES)
            if not match and spec.math_type is MathType.SCALAR:
                match = _exponential_identity(expected[0], parsed[0])
            if not match and spec.positive_symbols:
                match = _positive_symbol_match(expected[0], parsed[0], spec.positive_symbols)
        if not match and spec.allow_additive_constant and not is_list:
            match = _additive_constant_match(expected[0], parsed[0])
    return scored(float(bool(match)), extracted=extracted, expected=spec.expected)


def _grade_symbolic(spec: MathSpec, workspace: Path) -> Reward:
    text = read_output(spec, workspace)
    if text is None:
        # Validate the reference even when no candidate was submitted.
        grade_math_candidate(spec, "")
        return scored(0.0, reason="no_output")
    return grade_math_text_candidate(spec, text)


def _trailing_displays(text: str) -> tuple[re.Match[str], ...]:
    """Read the connected displays at the end, leaving unrelated worked steps alone."""
    end = len(text.rstrip(" \t\r\n.,"))
    displays = []
    for match in reversed(tuple(_DISPLAY_MATH.finditer(text))):
        if match.end() != end and (not displays or not _DISPLAY_CLAIM_GAP.fullmatch(text[match.end() : end])):
            break
        displays.append(match)
        end = match.start()
    return tuple(reversed(displays))


def _display_body(match: re.Match[str]) -> str:
    return (match[1] if match[1] is not None else match[2]).strip()


def _display_claims(text: str, displays: tuple[re.Match[str], ...]) -> tuple[str, ...]:
    """Keep assertions of the answer, including wrong values before a conclusion."""
    if not displays:
        return ()
    final = _display_body(displays[-1])
    final_value = extract_boxed(final) or final
    final_label = final_value.partition("=")[0].strip() if "=" in final_value else ""
    claims = []
    for current, following in pairwise(displays):
        value = _display_body(current)
        left, equals, _ = value.partition("=")
        left = left.strip()
        prefix = text[: current.start()].rstrip().splitlines()
        labelled = bool(prefix and math_claim_introducer(prefix[-1]))
        # A bare value or an explicit/boxed answer before a conclusion is still a claim.
        derivation = (
            _DERIVATION_CONNECTIVE.fullmatch(text[current.end() : following.start()])
            and equals
            and left
            and left != final_label
            and not _ANSWER_VARIABLE.fullmatch(left)
            and not boxed_expressions(value)
            and not labelled
        )
        if not derivation:
            claims.append(value)
    return (*claims, final)


def _strict_math_value(spec: MathSpec, claim: str) -> str:
    value = _unwrap_math_delimiters(claim.replace("∠", r"\angle "))
    if spec.math_type is MathType.SCALAR and "=" not in spec.expected and value.count("=") == 1:
        label, expression = (part.strip() for part in value.split("=", 1))
        if (
            expression
            and _SYMBOLIC_LABEL.fullmatch(label)
            and any(c.isalpha() for c in label)
            and not any(c.isdecimal() for c in label)
        ):
            return expression
    return value


def _strict_math_claims(text: str, boxes: tuple[str, ...], displays: tuple[re.Match[str], ...]) -> tuple[str, ...]:
    display = _display_claims(text, displays)
    introductions = {len(text[: match.start()].rstrip().splitlines()) - 1 for match in displays} if display else set()
    lines, marked_lines = [], []
    for index, raw in enumerate(text.splitlines()):
        if not (line := raw.strip()):
            continue
        # Read through a counted display as its scalar value for the adjacent bare-claim check.
        if display and (match := _DISPLAY_MATH.fullmatch(line.rstrip(".,"))):
            value = (match[1] if match[1] is not None else match[2]).strip()
            if value in display:
                line = value
        lines.append(line)
        if index not in introductions or not math_claim_introducer(line):
            marked_lines.append(line)
    marked = tuple(extract_boxed(claim) or claim for claim in labelled_numeric_or_math_claims(marked_lines))
    return (*boxes, *display, *marked, *trailing_numeric_literals(lines))


@dataclass(frozen=True, slots=True)
class _MathReply:
    expression: str
    parse: Callable[[str, bool], list]
    alternatives: tuple[str, ...]


def _math_reply(spec: MathSpec, text: str) -> _MathReply:
    alternatives = ()
    if spec.reject_conflicting_boxes and spec.profile is not MathProfile.RAW:
        boxes = boxed_expressions(text)
        displays = _trailing_displays(text)
        claims = _strict_math_claims(text, boxes, displays)
        alternatives = tuple(dict.fromkeys(_strict_math_value(spec, claim) for claim in claims))
        if boxes:
            return _MathReply(_strict_math_value(spec, boxes[-1]), _parse, alternatives)
        if displays:
            return _MathReply(
                _strict_math_value(spec, _display_body(displays[-1])), _parse_unboxed_candidate, alternatives
            )
    if spec.profile is MathProfile.RAW:
        boxes = boxed_expressions(text) if spec.reject_conflicting_boxes else ()
        alternatives = _strict_math_claims(text, boxes, ()) if spec.reject_conflicting_boxes else ()
        return _MathReply(boxes[-1] if boxes else text, _parse, alternatives)
    if BOXED in text:
        return _MathReply(extract_boxed(text) or "", _parse, alternatives)
    line = last_line(text) or ""
    if spec.profile is not MathProfile.ANCHORED:
        value = _strict_math_value(spec, line) if spec.reject_conflicting_boxes else line
        return _MathReply(value, _parse, alternatives)
    claim = final_math_claim(line)
    value = _strict_math_value(spec, claim) if spec.reject_conflicting_boxes else claim
    return _MathReply(value, _parse_unboxed_candidate, alternatives)


def final_math_answer(spec: MathSpec, text: str) -> str:
    """Extract the expression chosen by runtime math grading, before scoring."""
    return _math_reply(spec, text).expression


def grade_math_text_candidate(spec: MathSpec, text: str) -> Reward:
    """Extract math under the task's parsing profile and grade the result."""
    reply = _math_reply(spec, text)
    return _grade_extracted_math(spec, reply.expression, reply.parse, reply.alternatives)


def grade_numeric_candidate_float(expected: float, value: float | None, *, tolerance_abs: float) -> Reward:
    """Compare source-normalized binary floats with an absolute tolerance."""
    if not math.isfinite(expected):
        raise InvalidTask("numeric reference must be finite")
    if not math.isfinite(tolerance_abs) or tolerance_abs < 0:
        raise InvalidTask("numeric tolerance must be finite and nonnegative")
    if value is None or not math.isfinite(value):
        return scored(0.0, reason="nonfinite_candidate", extracted=None, expected=expected)
    return scored(float(abs(value - expected) <= tolerance_abs), extracted=value, expected=expected)


def _sech(x: float) -> float:
    """1/cosh(x), written so large |x| underflows to 0.0 instead of raising OverflowError."""
    e = math.exp(-abs(x))
    return 2.0 * e / (1.0 + e * e)


def _sech_reward(error: Fraction, reference: Fraction, scale: float) -> float:
    """1/cosh(scale * error/reference), or the scaled absolute error when the reference is zero.

    The exact error keeps a huge literal from overflowing a float conversion and keeps a tiny nonzero
    reference from rounding to zero and taking the absolute-error branch. Past ``SECH_ZERO_ERROR`` the
    reward is zero, so no candidate needs a float conversion that could overflow.
    """
    scaled = (abs(error / reference) if reference else abs(error)) * Fraction(scale)
    if scaled >= SECH_ZERO_ERROR:
        return 0.0
    return _sech(float(scaled))


def _validate_sech_scale(scale: float | None) -> None:
    if scale is not None and (not math.isfinite(scale) or scale <= 0):
        raise InvalidTask("sech_scale must be finite and positive")


def grade_numeric_candidate(spec: NumericSpec, value: Fraction) -> Reward:
    """Compare an exact scalar against validated private literals and tolerances."""
    empty_output_policy(spec)
    tolerance = numeric_tolerance(spec)
    if not isinstance(value, Fraction):
        raise TypeError("numeric candidate must be an exact Fraction")
    expected = numeric_literal(spec.expected)
    _validate_sech_scale(spec.sech_scale)
    if spec.sech_scale is not None:
        return scored(
            round(_sech_reward(value - expected, expected, spec.sech_scale), 4),
            extracted=str(value),
            expected=spec.expected,
            sech_scale=spec.sech_scale,
        )
    match = abs(value - expected) <= tolerance
    return scored(
        float(match),
        extracted=str(value),
        expected=spec.expected,
        tolerance_abs=spec.tolerance_abs,
        tolerance_rel=spec.tolerance_rel,
    )


def validate_numeric(spec: NumericSpec) -> None:
    empty_output_policy(spec)
    if not isinstance(spec.require_single_answer, bool):
        raise InvalidTask("numeric require_single_answer must be boolean")
    numeric_tolerance(spec)
    _validate_sech_scale(spec.sech_scale)


def grade_numeric_text_candidate(spec: NumericSpec, text: str) -> Reward:
    """Extract one exact numeric literal and apply the task's tolerances."""
    try:
        value = extract_numeric_candidate(text, require_single_answer=spec.require_single_answer)
    except NumericCandidateError as error:
        return scored(0.0, reason="invalid_numeric_candidate", error=str(error))
    return grade_numeric_candidate(spec, value)


def _grade_numeric(spec: NumericSpec, workspace: Path) -> Reward:
    validate_numeric(spec)
    text = read_output(spec, workspace)
    if text is None:
        return scored(0.0, reason="no_output")
    return grade_numeric_text_candidate(spec, text)


def grade(spec: MathSpec | NumericSpec, tests_dir: Path, workspace: Path) -> Reward:
    if isinstance(spec, NumericSpec):
        return _grade_numeric(spec, workspace)
    return _grade_symbolic(spec, workspace)
