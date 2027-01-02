# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

r"""Grade mathematical answers, either symbolically or as a number with tolerance.

The default anchored profile takes the last ``\boxed{}`` expression or reads a final answer from
the last non-empty line. References and unboxed final answers parse as whole LaTeX expressions.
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
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from typing import Any, NamedTuple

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
    extract_boxed,
    final_math_claim,
    last_line,
    strip_math_delimiters,
    strip_trailing_sentence_punctuation,
)
from verifyit.numeric import LITERAL, NumericCandidateError, extract_numeric_candidate, numeric_literal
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
ELLIPSIS = re.compile(r"\.\.\.|\u2026|\\(?:l|c|v|d)?dots(?![A-Za-z])")
UNICODE_DEGREE = re.compile(r"\^\s*\{\s*\u00b0\s*\}|\^\s*\u00b0|\u00b0")
NUMERIC_BARE_CIRC = re.compile(r"(?<=\d)\\circ(?=\s*(?:[,;)\]}!=<>+\-*/]|$))")
DEGREE_MARKER = re.compile(r"\^\s*(?:\{\s*\\circ\s*\}|\\circ(?![A-Za-z]))|\u00b0|\\degree(?![A-Za-z])")
PERCENT_MARKER = re.compile(r"\\?%|\bpercent(?:age)?\b", re.IGNORECASE)
PERCENT_SUFFIX = re.compile(r"(?:\\?%|\s+percent)$", re.IGNORECASE)
CURRENCY_AMOUNT = re.compile(rf"\$\s*({LITERAL.pattern})")
PLAIN_QUANTITY = re.compile(rf"({LITERAL.pattern})\s+(?:mm|cm|m|km|mg|g|kg|mL|L)")
TEXT_CONNECTOR_CONTENT = r"\s*(?:and|or)\s*"
TEXT_GROUP_COMMAND = r"\\(?:text|mbox|mathrm)"
TEXT_COMMAND_OPEN = re.compile(r"\\(?:text(?:normal|bf|it|rm)?|mbox|math(?:rm|it|bf))\s*\{")
UNIT_TEXT_ALLOWED = re.compile(r"[A-Za-z\s/.\-'\u00b0]+")
NON_UNIT_TEXT_WORDS = frozenset(
    {
        "and",
        "are",
        "be",
        "because",
        "been",
        "but",
        "cannot",
        "except",
        "if",
        "is",
        "minus",
        "never",
        "no",
        "nor",
        "not",
        "only",
        "or",
        "plus",
        "since",
        "than",
        "that",
        "unless",
        "was",
        "were",
        "when",
        "where",
        "which",
        "with",
        "without",
    }
)
TEXT_MATH_OPERATOR = re.compile(r"[+\-*/^=<>]|\\(?:[dt]?frac|over|sqrt)(?![A-Za-z])")
TEXT_MATH_DISALLOWED = re.compile(r'[;?!"\'$]')
TEXT_MATH_NAMES = frozenset(
    {
        "abs",
        "arccos",
        "arcsin",
        "arctan",
        "cos",
        "cosh",
        "cot",
        "csc",
        "det",
        "exp",
        "gcd",
        "inf",
        "infty",
        "lcm",
        "ln",
        "log",
        "max",
        "min",
        "mod",
        "pi",
        "sec",
        "sin",
        "sinh",
        "sqrt",
        "tan",
        "tanh",
    }
)
MAX_TEX_OVER_DEPTH = 64
TEX_OVER_RELATION = re.compile(r"\\(?:leqslant|geqslant|leq?|geq?|lt|gt|neq?)(?![A-Za-z])")
TEX_OVER_TOKEN = re.compile(
    r"\\left(?![A-Za-z])\s*(?:\\(?:[A-Za-z]+|.)|.)"
    r"|\\right(?![A-Za-z])\s*(?:\\(?:[A-Za-z]+|.)|.)"
    r"|\\over(?![A-Za-z])"
    r"|\\(?:leqslant|geqslant|leq?|geq?|lt|gt|neq?)(?![A-Za-z])"
    r"|\\.|[{}]"
)
TEXT_ALTERNATIVE = re.compile(TEXT_GROUP_COMMAND + r"\s*\{\s*(?:and|or)\s+[^}]+\}", re.IGNORECASE)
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
TERMINAL_TEXT_TAIL = re.compile(r"\}(?:" + TERMINAL_UNIT_POWER + r")?\s*$")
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


class _ParsedReference(NamedTuple):
    text: str
    parsed: list
    strip_units: bool


def _normalize_degrees(text: str) -> str:
    value = UNICODE_DEGREE.sub(r"^{\\circ}", text)
    return NUMERIC_BARE_CIRC.sub(r"^{\\circ}", value)


def _is_unit_word_count(words: list[str]) -> bool:
    if len(words) <= 3:
        return True
    lower = [word.lower() for word in words]
    if lower.count("per") == 1:
        per_index = lower.index("per")
        return 1 <= per_index <= 2 and 1 <= len(words) - per_index - 1 <= 2
    return False


def _is_unit_text(content: str) -> bool:
    cleaned = content.replace("~", " ").replace(r"\ ", " ").strip()
    if cleaned.startswith("(") and cleaned.endswith(")"):
        cleaned = cleaned[1:-1].strip()
    if not cleaned:
        return True
    if not UNIT_TEXT_ALLOWED.fullmatch(cleaned):
        return False
    words = cleaned.split()
    if not _is_unit_word_count(words):
        return False
    return all(word.rstrip(".").lower() not in NON_UNIT_TEXT_WORDS for word in words)


class _OverGroup(NamedTuple):
    text: str
    index: int
    rewrote: bool
    close: str


def _text_group_body(text: str, open_brace: int) -> tuple[str, int] | None:
    """Return ``(content, close_index)`` for the braced group starting at ``open_brace``."""
    if open_brace < 0 or open_brace >= len(text) or text[open_brace] != "{":
        return None
    depth = 0
    index = open_brace
    length = len(text)
    while index < length:
        char = text[index]
        if char == "\\":
            index += 2
            continue
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return text[open_brace + 1 : index], index
        index += 1
    return None


def _has_non_unit_text_suffix(text: str) -> bool:
    """Whether an expression ending in a text group contains any non-leading non-unit text group."""
    if not TERMINAL_TEXT_TAIL.search(text):
        return False
    first_nonspace = len(text) - len(text.lstrip())
    pos = 0
    while (match := TEXT_COMMAND_OPEN.search(text, pos)) is not None:
        group = _text_group_body(text, match.end() - 1)
        if group is None:
            pos = match.end()
            continue
        content, close_index = group
        pos = close_index + 1
        if match.start() <= first_nonspace:
            continue
        if re.fullmatch(TEXT_CONNECTOR_CONTENT, content, re.IGNORECASE):
            continue
        if not _is_unit_text(content):
            return True
    return False


def _unwrap_math_text(text: str) -> str:
    """Unwrap one enclosing ``\\text{...}`` when its body is a symbolic math expression."""
    match = TEXT_COMMAND_OPEN.match(text)
    if match is None:
        return text
    group = _text_group_body(text, match.end() - 1)
    if group is None or group[1] != len(text) - 1:
        return text
    inner = group[0].strip()
    if not inner or TEXT_MATH_DISALLOWED.search(inner) or not TEXT_MATH_OPERATOR.search(inner):
        return text
    without_commands = re.sub(r"\\[A-Za-z]+", " ", inner)
    words = re.findall(r"[A-Za-z]{2,}", without_commands)
    if any(word.lower() not in TEXT_MATH_NAMES for word in words):
        return text
    return inner


def _rewrite_tex_over(text: str) -> str:
    """Convert unambiguous TeX infix ``\\over`` groups into ``\\frac{num}{den}``."""
    if r"\over" not in text:
        return text

    def rewrite_group(start: int, closer: str | None, depth: int) -> _OverGroup:
        if depth > MAX_TEX_OVER_DEPTH:
            raise SyntaxError("excessive nesting in LaTeX \\over expression")
        parts: list[str] = []
        over_index: int | None = None
        ambiguous = False
        closing_token = ""
        index = start
        while index < len(text):
            token = TEX_OVER_TOKEN.search(text, index)
            if token is None:
                chunk = text[index:]
                if any(ch in chunk for ch in ",=<>"):
                    ambiguous = True
                parts.append(chunk)
                index = len(text)
                break
            chunk = text[index : token.start()]
            if any(ch in chunk for ch in ",=<>"):
                ambiguous = True
            if chunk:
                parts.append(chunk)
            tok = token.group()
            index = token.end()
            if (closer == "}" and tok == "}") or (closer == r"\}" and tok == r"\}"):
                closing_token = tok
                break
            if closer == r"\right" and tok.startswith(r"\right"):
                closing_token = tok
                break
            if tok == "{":
                prev_index = token.start() - 1
                while prev_index >= 0 and text[prev_index].isspace():
                    prev_index -= 1
                prev = text[prev_index] if prev_index >= 0 else ""
                group = rewrite_group(index, "}", depth + 1)
                index = group.index
                keep_braces = not group.rewrote or not group.close or (bool(prev) and (prev in "^_}]" or prev.isalpha()))
                parts.append(f"{{{group.text}{group.close}" if keep_braces else group.text)
            elif tok == r"\{":
                group = rewrite_group(index, r"\}", depth + 1)
                index = group.index
                parts.append(rf"\{{{group.text}{group.close}")
            elif tok.startswith(r"\left"):
                group = rewrite_group(index, r"\right", depth + 1)
                index = group.index
                parts.append(f"{tok}{group.text}{group.close}")
            elif tok == r"\over":
                if over_index is None:
                    over_index = len(parts)
                else:
                    ambiguous = True
                parts.append(tok)
            elif TEX_OVER_RELATION.fullmatch(tok):
                ambiguous = True
                parts.append(tok)
            else:
                parts.append(tok)

        if over_index is None or ambiguous or (closer is not None and not closing_token):
            return _OverGroup("".join(parts), index, False, closing_token)
        numerator = "".join(parts[:over_index]).strip()
        denominator = "".join(parts[over_index + 1 :]).strip()
        if (
            not numerator
            or not denominator
            or numerator.count("(") != numerator.count(")")
            or denominator.count("(") != denominator.count(")")
            or numerator.count("[") != numerator.count("]")
            or denominator.count("[") != denominator.count("]")
        ):
            return _OverGroup("".join(parts), index, False, closing_token)
        return _OverGroup(rf"\frac{{{numerator}}}{{{denominator}}}", index, True, closing_token)

    return rewrite_group(0, None, 0).text


def _has_degree_percent_mismatch(reference: str, candidate: str) -> bool:
    ref = _normalize_degrees(reference)
    cand = _normalize_degrees(candidate)
    ref_degree = bool(DEGREE_MARKER.search(ref))
    ref_percent = bool(PERCENT_MARKER.search(ref))
    cand_degree = bool(DEGREE_MARKER.search(cand))
    cand_percent = bool(PERCENT_MARKER.search(cand))
    return (ref_degree and not ref_percent and cand_percent and not cand_degree) or (
        ref_percent and not ref_degree and cand_degree and not cand_percent
    )


def _has_ellipsis_mismatch(reference: _ParsedReference, candidate: str, *, is_set: bool) -> bool:
    from sympy import FiniteSet  # noqa: PLC0415

    if not ELLIPSIS.search(candidate) or ELLIPSIS.search(reference.text):
        return False
    return is_set or any(isinstance(value, FiniteSet) for value in reference.parsed)


def _prepare_math_latex(text: str) -> str:
    # Keep the full integer argument when the LaTeX normalizer repairs adjacent operators.
    value = DELIMITER_SIZE.sub("", _unwrap_math_delimiters(text))
    value = _unwrap_math_text(value)
    value = _normalize_degrees(value)
    value = _rewrite_tex_over(value)
    return UNBRACED_LOG_INTEGER.sub(BRACED_LOG_INTEGER, value)


def _prepare_candidate_for_parse(text: str, strip_units: bool) -> tuple[str, bool, bool]:
    value = _prepare_math_latex(text)
    has_non_unit = _has_non_unit_text_suffix(value)
    if strip_units and has_non_unit:
        strip_units = False
    return value, strip_units, has_non_unit


def _parse(text: str, strip_units: bool) -> list:
    """Parse a candidate as anchored LaTeX, else as written."""
    from math_verify.parser import ExprExtractionConfig, LatexExtractionConfig  # noqa: PLC0415
    from math_verify.utils import timeout as with_timeout  # noqa: PLC0415

    parse_timeout = _timeout()
    value, strip_units, has_non_unit = with_timeout(parse_timeout)(_prepare_candidate_for_parse)(text, strip_units)
    latex = LatexExtractionConfig()
    if not strip_units:
        latex = replace(latex, normalization_config=replace(latex.normalization_config, units=False))
    extraction_config = [latex] if has_non_unit else [latex, ExprExtractionConfig()]
    return _math_verify_parse(
        f"${value}$",
        extraction_config=extraction_config,
        parsing_timeout=parse_timeout,
        raise_on_error=True,
    ) or _math_verify_parse(
        DELIMITER_SIZE.sub("", text),
        extraction_config=extraction_config,
        parsing_timeout=parse_timeout,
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
    if strip_units and _has_non_unit_text_suffix(value):
        strip_units = False
    text_groups = list(NON_CONNECTOR_TEXT_GROUP.finditer(value))
    symbolic_text_group = False
    if re.search(r"(?<!\\)\$", value) or any(delimiter in value for delimiter in (r"\(", r"\)", r"\[", r"\]")):
        return None
    for text_group in text_groups:
        # Unit normalization removes a terminal text-group suffix. It can
        # also swallow any intervening expression up to the final closing brace.
        group = _text_group_body(value, text_group.end() - 1)
        if group is None:
            return None
        group_contents, close_index = group
        suffix = value[close_index + 1 :].strip()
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


def _has_inequality(value: Any) -> bool:
    from sympy import Eq  # noqa: PLC0415
    from sympy.core.relational import Relational  # noqa: PLC0415

    if isinstance(value, Relational):
        return not isinstance(value, Eq)
    return _is_relation_chain(value) and any(not isinstance(arg, Eq) for arg in value.args)


def _is_closed_lhs(lhs: Any) -> bool:
    from sympy import Basic  # noqa: PLC0415
    from sympy.core.function import AppliedUndef  # noqa: PLC0415

    return isinstance(lhs, Basic) and not lhs.free_symbols and not lhs.atoms(AppliedUndef)


def _is_true_closed_equation(target: Any) -> bool:
    from math_verify.utils import timeout  # noqa: PLC0415
    from sympy import Add, Expr, Float, Rational, simplify  # noqa: PLC0415

    if not isinstance(target.lhs, Expr) or not isinstance(target.rhs, Expr):
        return False
    if _is_undefined(target.lhs) or _is_undefined(target.rhs):
        return False
    if target.lhs == target.rhs:
        return True

    @timeout(_timeout())
    def holds() -> bool:
        lhs, rhs = target.lhs, target.rhs
        floats = {atom for expr in (lhs, rhs) for atom in expr.atoms(Float) if atom.is_finite}
        if floats:
            replacements = {
                atom: Rational(value.numerator, value.denominator)
                for atom in floats
                if (value := numeric_literal(str(atom))) is not None
            }
            lhs = lhs.xreplace(replacements)
            rhs = rhs.xreplace(replacements)
        difference = Add(lhs, -rhs)
        if simplify(difference, doit=False).is_zero is True:
            return True
        return simplify(difference).is_zero is True

    return holds()


def _finite_set_matches_inequality(finite_set: Any, relation: Any, allow_set_relation_comp: bool) -> bool:
    """Compare a finite set against an inequality using its actual real solution set."""
    from math_verify.utils import timeout  # noqa: PLC0415
    from sympy import FiniteSet  # noqa: PLC0415

    if len(relation.free_symbols) != 1:
        return False

    @timeout(_timeout())
    def solve_set() -> Any:
        try:
            return relation.as_set()
        except (NotImplementedError, ValueError, TypeError):
            return None

    solution = solve_set()
    if not isinstance(solution, FiniteSet):
        return False
    return _verify_pair(finite_set, solution, allow_set_relation_comp)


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
    from sympy import Eq, FiniteSet, Ne, Set  # noqa: PLC0415

    # math-verify turns an open inequality chain into Interval.open(a, b) and equates
    # any open interval with a two-element FiniteSet. Resolve the inequality's real solution
    # set directly so finite-solution inequalities (e.g. x^2 <= 0) still match {0} while
    # intervals (e.g. -1 < x < 3) never match {-1, 3}.
    if isinstance(gold, FiniteSet) and _has_inequality(target):
        return _finite_set_matches_inequality(gold, target, allow_set_relation_comp)
    if isinstance(target, FiniteSet) and _has_inequality(gold):
        return _finite_set_matches_inequality(target, gold, allow_set_relation_comp)
    # math-verify drops the LHS of any candidate equation against a non-equation reference,
    # even for false closed equations such as 2 = 13/3. Reject false symbol-free equations
    # while preserving true closed identities (e.g. 7! = 5040) and symbolic assignments.
    if isinstance(target, Eq) and not isinstance(gold, Eq) and _is_closed_lhs(target.lhs):
        if not _is_true_closed_equation(target):
            return False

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


def _grade_extracted_math(spec: MathSpec, candidate: str, parse_candidate: Callable[[str, bool], list]) -> Reward:
    validate_math(spec)
    if threading.current_thread() is threading.main_thread():
        return _grade_with_deadlines(spec, candidate, parse_candidate)
    return _grade_in_child(spec, candidate, parse_candidate)


def _grade_with_deadlines(spec: MathSpec, candidate: str, parse_candidate: Callable[[str, bool], list]) -> Reward:
    from math_verify.errors import TimeoutException  # noqa: PLC0415

    try:
        return _grade_math_candidate(spec, candidate, parse_candidate)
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


def _grade_in_child(spec: MathSpec, candidate: str, parse_candidate: Callable[[str, bool], list]) -> Reward:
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
        from math_verify.parser import ExprExtractionConfig, LatexExtractionConfig  # noqa: PLC0415
        from math_verify.utils import timeout as with_timeout  # noqa: PLC0415

        if spec.math_type is not MathType.SCALAR:
            raise InvalidTask("boxed math profile requires scalar math_type")
        if _has_degree_percent_mismatch(spec.expected, candidate):
            return scored(0.0, extracted=candidate, expected=spec.expected)
        parse_timeout = _timeout()
        with _deadline_phase(MATH_DEADLINE_REFERENCE_PARSE):
            try:
                expected_text = with_timeout(parse_timeout)(_prepare_math_latex)(spec.expected)
            except SyntaxError as error:
                raise InvalidTask(f"math-verify cannot parse boxed reference {spec.expected!r}") from error
            expected = _math_verify_parse(
                f"\\boxed{{{expected_text}}}", parsing_timeout=parse_timeout, raise_on_error=True
            )
        if not expected:
            raise InvalidTask("math-verify cannot parse boxed reference")
        if _has_ellipsis_mismatch(_ParsedReference(spec.expected, expected, True), candidate, is_set=False):
            return scored(0.0, extracted=candidate, expected=spec.expected)

        def parse_boxed_candidate() -> list:
            prepared, strip_units, has_non_unit = with_timeout(parse_timeout)(_prepare_candidate_for_parse)(
                candidate, True
            )
            latex = LatexExtractionConfig()
            if not strip_units:
                latex = replace(latex, normalization_config=replace(latex.normalization_config, units=False))
            extraction_config = [latex] if has_non_unit else [latex, ExprExtractionConfig()]
            return _math_verify_parse(
                f"\\boxed{{{prepared}}}",
                extraction_config=extraction_config,
                parsing_timeout=parse_timeout,
                raise_on_error=True,
            )

        with _deadline_phase(MATH_DEADLINE_CANDIDATE_PARSE):
            parsed = _candidate_parse(parse_boxed_candidate)
        if not parsed:
            return scored(0.0, reason="missing_parse", expected_parsed=bool(expected), candidate_parsed=bool(parsed))
        with _deadline_phase(MATH_DEADLINE_COMPARISON):
            match = bool(_verify(expected, parsed))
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


def _parse_anchored_reference(spec: MathSpec, reference: str) -> list[_ParsedReference]:
    if spec.math_type is MathType.LIST:
        # A connector after a list comma normalizes to another leading comma.
        members = [LEADING_LIST_CONNECTOR.sub("", member) for member in _split_members(reference)]
    else:
        members = [reference]
    with _deadline_phase(MATH_DEADLINE_REFERENCE_PARSE):
        references: list[_ParsedReference] = []
        for member in members:
            parsed, strip_units = _parse_reference(member)
            if not _is_expression(parsed):
                raise InvalidTask(f"math-verify cannot parse expected {spec.expected!r}")
            for value in parsed:
                _check_defined_reference(value)
            references.append(_ParsedReference(member, parsed, strip_units))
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
    references: list[_ParsedReference],
    parse_candidate: Callable[[str, bool], list],
    *,
    extracted: str,
) -> Reward:
    expected = [ref.parsed for ref in references]
    is_list = spec.math_type is MathType.LIST
    candidate_members = _split_members(answer) if is_list else [answer]
    if len(candidate_members) != len(expected):
        return scored(0.0, extracted=extracted, expected=spec.expected)
    is_set = spec.math_type is MathType.SET
    if any(
        _has_degree_percent_mismatch(ref.text, member) or _has_ellipsis_mismatch(ref, member, is_set=is_set)
        for ref, member in zip(references, candidate_members, strict=True)
    ):
        return scored(0.0, extracted=extracted, expected=spec.expected)
    with _deadline_phase(MATH_DEADLINE_CANDIDATE_PARSE):
        parsed = _candidate_parse(
            lambda: [
                parse_candidate(member, ref.strip_units)
                for member, ref in zip(candidate_members, references, strict=True)
            ]
        )
    if not any(parsed):
        return scored(0.0, reason="unparsable", extracted=extracted, expected=spec.expected)

    with _deadline_phase(MATH_DEADLINE_COMPARISON):
        if is_list:
            match = _members_match(expected, parsed)
        else:
            match = _verify(expected[0], parsed[0], allow_set_relation_comp=spec.math_type in SET_TYPES)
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


def grade_math_text_candidate(spec: MathSpec, text: str) -> Reward:
    """Extract math under the task's parsing profile and grade the result."""
    if spec.profile is MathProfile.RAW:
        return grade_math_candidate(spec, text)
    if BOXED in text:
        return grade_math_candidate(spec, extract_boxed(text) or "")
    line = last_line(text) or ""
    if spec.profile is not MathProfile.ANCHORED:
        return grade_math_candidate(spec, line)

    return _grade_extracted_math(spec, final_math_claim(line), _parse_unboxed_candidate)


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
    numeric_tolerance(spec)
    _validate_sech_scale(spec.sech_scale)


def grade_numeric_text_candidate(spec: NumericSpec, text: str) -> Reward:
    """Extract one exact numeric literal and apply the task's tolerances."""
    try:
        value = extract_numeric_candidate(text)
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
