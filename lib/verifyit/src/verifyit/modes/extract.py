# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

r"""Pulling a final answer out of free-form model output.

The answer-file modes share a few ways of narrowing an output file to one candidate string: the
body of a fenced code block, the last ``\boxed{}`` expression, the last non-empty line, and
whitespace normalization. Nothing here inspects a spec or decides a reward; each mode composes
these as its own extraction rule.
"""

import re

BOXED = r"\boxed{"

_FENCE = re.compile(r"```(?:[a-zA-Z0-9_+-]*)?\s*(.*?)```", re.DOTALL)
_WHITESPACE = re.compile(r"\s+")
# Longest-first: ``$$`` must be tried before ``$``.
_MATH_DELIMITERS = ((r"\[", r"\]"), (r"\(", r"\)"), ("$$", "$$"), ("$", "$"))
_DOLLAR_CONTENT = re.compile(r"(?:\\.|[^\\$])*", re.DOTALL)
_LATEX_BRACE = re.compile(r"\\.|[{}]")

CLAIM_QUALIFIERS = r"(?:the\s+)?(?:final\s+)?"
_CLAIM_MARKER = r"(?:\s+(?:is|equals)\b(?:\s*:)?|\s*:)"
_ANSWER_LABEL = rf"{CLAIM_QUALIFIERS}(?:correct\s+)?answer{_CLAIM_MARKER}"
_CLAIM_LABEL = rf"(?:{_ANSWER_LABEL}|{CLAIM_QUALIFIERS}result{_CLAIM_MARKER}|####(?=\s|$))"
_CLAIM_PREFIX = rf"(?:\*\*{_CLAIM_LABEL}\*\*|{_CLAIM_LABEL})"
_SENTENCE_GAP = r"(?:(?<=\.)|(?<=\.\*\*))\s+"
_FINAL_CLAIM = re.compile(
    rf"(?:^|(?<=[?!,;])\s+|{_SENTENCE_GAP})(?:(?:so|therefore|thus|hence|actually)\b[,\s]+)?"
    rf"{_CLAIM_PREFIX}(?:\s+{_CLAIM_PREFIX})*",
    re.IGNORECASE,
)
_CLAIM_EXPLANATION = re.compile(
    rf"\s+(?:because|since)\b|,\s*which\b|{_SENTENCE_GAP}(?=(?:this|that|it|the|i|we)\s)",
    re.IGNORECASE,
)
_ANSWER_RESTATEMENT = re.compile(rf"\b{_ANSWER_LABEL}", re.IGNORECASE)
_COUNTING_ANSWER = re.compile(r"there\s+(?:is|are)\s+(.+?)\s+ways?", re.IGNORECASE)
_BOLD_ANSWER = re.compile(r"\*\*((?:(?!\*\*).)+)\*\*(?:\s*\.)?")

ANSWER_HEADING = re.compile(r"(?im)^#{1,6}\s*answer\s*$")
NEXT_SECTION = re.compile(r"(?m)^(?:#{1,6}\s|---\s*$|```)")
EMPHASIS = ("**", "__", "*", "_", "`")


def unwrap_fence(text: str) -> str:
    """The body of the first fenced code block, or the whole text when there is no fence."""
    match = _FENCE.search(text)
    return match.group(1) if match else text


def unwrap_enclosing_fence(text: str) -> str:
    """Unwrap one code fence only when it encloses the entire text."""
    stripped = text.strip()
    match = _FENCE.match(stripped)
    if match is None or match.end() != len(stripped):
        return stripped
    return unwrap_fence(stripped)


def extract_boxed(text: str) -> str | None:
    """The brace-balanced content of the last ``\\boxed{...}``, or ``None`` when there is none.

    An unterminated ``\\boxed{`` reads as no boxed expression.
    """
    start = text.rfind(BOXED)
    if start < 0:
        return None
    body = start + len(BOXED)
    depth = 0
    for index in range(body, len(text)):
        char = text[index]
        if char == "{":
            depth += 1
        elif char == "}":
            if depth == 0:
                return text[body:index].strip()
            depth -= 1
    return None


def last_line(text: str) -> str | None:
    """The last non-empty line, stripped, or ``None`` when the text is blank."""
    for line in reversed(text.splitlines()):
        stripped = line.strip()
        if stripped:
            return stripped
    return None


def _outside_braces(text: str) -> str:
    """Mask LaTeX groups while retaining the offsets of surrounding prose."""
    if "{" not in text:
        return text
    result = list(text)
    depth = start = 0
    for token in _LATEX_BRACE.finditer(text):
        if token[0] == "{":
            if depth == 0:
                start = token.start()
            depth += 1
        elif token[0] == "}" and depth:
            depth -= 1
            if depth == 0:
                result[start : token.end()] = "\0" * (token.end() - start)
    if depth:
        result[start:] = "\0" * (len(text) - start)
    return "".join(result)


def _unwrap_bold_answer(text: str) -> str:
    value = text.strip()
    bold = _BOLD_ANSWER.fullmatch(value)
    return bold[1].strip() if bold else value


def final_math_claim(line: str) -> str:
    """Normalize the last explicit claim or, in its absence, the whole final line."""
    line = _unwrap_bold_answer(line)
    outside = _outside_braces(line)
    if claims := list(_FINAL_CLAIM.finditer(outside)):
        claim = claims[-1]
        explanation = _CLAIM_EXPLANATION.search(outside, claim.end())
        end = explanation.start() if explanation else len(line)
        # A later answer label outside the supported claim boundaries can retract the value.
        if _ANSWER_RESTATEMENT.search(outside, end):
            return ""
        line = line[claim.end() : end]
    elif counting := _COUNTING_ANSWER.fullmatch(outside.removesuffix(".")):
        line = line[counting.start(1) : counting.end(1)]

    return _unwrap_bold_answer(line).removesuffix(".").rstrip()


def collapse_whitespace(text: str) -> str:
    """Every run of whitespace becomes a single space, and the result is stripped."""
    return _WHITESPACE.sub(" ", text).strip()


def strip_math_delimiters(text: str) -> str:
    """Remove the LaTeX math delimiters that wrap the whole expression, however many layers deep.

    ``$...$`` and ``$$...$$`` are only stripped when the text holds exactly that one pair, so an
    expression such as ``$a$ + $b$`` is left alone.
    """
    value = text.strip()
    changed = True
    while changed:
        changed = False
        for left, right in _MATH_DELIMITERS:
            if len(value) <= len(left) + len(right):
                continue
            if not (value.startswith(left) and value.endswith(right)):
                continue
            content = value[len(left) : -len(right)]
            if left.startswith("$") and _DOLLAR_CONTENT.fullmatch(content) is None:
                continue
            value = content.strip()
            changed = True
            break
    return value


def extract_markdown_answer(text: str) -> str | None:
    """Return the last explicit Markdown answer section."""
    headings = list(ANSWER_HEADING.finditer(text))
    if not headings:
        return None
    section = text[headings[-1].end() :].strip()
    boundary = NEXT_SECTION.search(section)
    section = section[: boundary.start()].strip() if boundary else section
    if not section:
        return None
    plain = section
    for marker in EMPHASIS:
        if plain.startswith(marker) and plain.endswith(marker) and len(plain) > 2 * len(marker):
            plain = plain[len(marker) : -len(marker)].strip()
            break
    return plain
