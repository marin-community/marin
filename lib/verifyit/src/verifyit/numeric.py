# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Exact scalar literals and final-answer extraction for numeric grading."""

import re
from fractions import Fraction

from verifyit.modes.extract import (
    BOXED,
    boxed_expressions,
    explicit_math_claims,
    extract_boxed,
    last_line,
    strip_math_delimiters,
)

MAX_NUMERIC_DIGITS = 4096
MAX_LITERAL_LENGTH = 2 * (MAX_NUMERIC_DIGITS + (MAX_NUMERIC_DIGITS - 1) // 3) + 32
INTEGER = r"[+-]?(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)"
DECIMAL = rf"(?:{INTEGER}(?:\.[0-9]*)?|[+-]?\.[0-9]+)(?:[eE][+-]?[0-9]+)?"
LITERAL = re.compile(rf"(?:{INTEGER}\s*/\s*{INTEGER}|{DECIMAL})")
# Boundaries keep malformed numbers and numbers embedded in words from yielding partial literals.
NUMERIC_TOKEN = re.compile(rf"(?<![\w.,/]){LITERAL.pattern}(?![\w/]|[.,][\w.,])")
NUMERIC_START = re.compile(r"(?<!\w)(?:[0-9]|\.[0-9])")


class NumericCandidateError(ValueError):
    """The submitted final answer does not contain one supported numeric literal."""


def numeric_literal(text: str) -> Fraction:
    """Parse an integer, decimal, scientific notation or integer fraction exactly.

    Thousands separators require groups of three digits. Literal components and
    expanded decimal powers are bounded before Fraction allocates large integers.
    """
    if not isinstance(text, str):
        raise ValueError("numeric values require literal strings")
    value = text.strip()
    if len(value) > MAX_LITERAL_LENGTH or LITERAL.fullmatch(value) is None:
        raise ValueError("numeric value requires one finite scalar literal")
    value = value.replace(",", "")
    if "/" in value:
        numerator, denominator = (part.strip() for part in value.split("/"))
        if any(len(part.lstrip("+-")) > MAX_NUMERIC_DIGITS for part in (numerator, denominator)):
            raise ValueError("numeric literal exceeds the digit limit")
        divisor = int(denominator)
        if divisor == 0:
            raise ValueError("numeric fraction denominator is zero")
        return Fraction(int(numerator), divisor)
    parts = re.split("[eE]", value)
    mantissa = parts[0]
    exponent_text = parts[1] if len(parts) == 2 else "0"
    if len(exponent_text.lstrip("+-")) > len(str(MAX_NUMERIC_DIGITS)):
        raise ValueError("numeric exponent exceeds the digit limit")
    exponent = int(exponent_text)
    digits = sum(character.isdigit() for character in mantissa)
    if digits + abs(exponent) > MAX_NUMERIC_DIGITS:
        raise ValueError("numeric literal exceeds the digit limit")
    return Fraction(value)


def _line_literal(line: str) -> str:
    matches = list(NUMERIC_TOKEN.finditer(line))
    if len(matches) != 1:
        raise NumericCandidateError("final numeric line requires exactly one literal")
    match = matches[0]
    if any(NUMERIC_START.search(part) for part in (line[: match.start()], line[match.end() :])):
        raise NumericCandidateError("final numeric line contains another or malformed number")
    return match.group()


def trailing_numeric_literals(lines: list[str]) -> tuple[str, ...]:
    """Read a contiguous final block of bare scalar claims, newest first."""
    trailing = []
    for line in reversed(lines):
        if LITERAL.fullmatch(literal := strip_math_delimiters(line)) is None:
            break
        trailing.append(literal)
    return tuple(trailing)


def _numeric_claims(text: str) -> tuple[str, ...]:
    boxes = tuple(strip_math_delimiters(box) for box in boxed_expressions(text))
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    labelled = tuple(
        _line_literal(claim)
        for line in lines
        for claim in explicit_math_claims(line)
        if BOXED not in claim or extract_boxed(claim) is not None
    )
    return (*boxes, *labelled, *trailing_numeric_literals(lines))


def extract_numeric_candidate(text: str, *, require_single_answer: bool = False) -> Fraction:
    """Read the final scalar and optionally require all explicit claims to agree."""
    if BOXED in text:
        candidate = extract_boxed(text)
        if not candidate:
            raise NumericCandidateError("final numeric box is empty or malformed")
    else:
        candidate = _line_literal(last_line(text) or "")
    try:
        value = numeric_literal(strip_math_delimiters(candidate))
        conflicting = require_single_answer and any(numeric_literal(claim) != value for claim in _numeric_claims(text))
    except NumericCandidateError:
        raise
    except ValueError as error:
        raise NumericCandidateError(str(error)) from error
    if conflicting:
        raise NumericCandidateError("conflicting final numeric answers")
    return value
