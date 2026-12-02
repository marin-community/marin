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
_CLAIM_VERB = r"\s+(?:is|equals)(?:\b|(?=__))"
_CLAIM_MARKER = rf"(?:{_CLAIM_VERB}(?:\s*:)?|\s*:)"
_BOLD_MARKERS = (r"\*\*", "__")
_BOLD_DELIMITER = "|".join(_BOLD_MARKERS)


def _claim_prefix(subject: str) -> str:
    plain = subject + _CLAIM_MARKER
    bold = "|".join(
        rf"{marker}{subject}(?:{marker}{_CLAIM_MARKER}|{_CLAIM_VERB}{marker}\s*:|{_CLAIM_MARKER}{marker})"
        for marker in _BOLD_MARKERS
    )
    return rf"(?:{plain}|{bold})"


def _punctuation_gap(punctuation: str) -> str:
    boundaries = "|".join(rf"(?<={punctuation}{marker})" for marker in ("", *_BOLD_MARKERS))
    return rf"(?:{boundaries})\s+"


_ANSWER_PREFIX = _claim_prefix(rf"{CLAIM_QUALIFIERS}(?:correct\s+)?answer")
_RESULT_PREFIX = _claim_prefix(rf"{CLAIM_QUALIFIERS}result")
_CLAIM_PREFIX = rf"(?:{_ANSWER_PREFIX}|{_RESULT_PREFIX}|####(?=\s|$))"
_SENTENCE_GAP = _punctuation_gap(r"\.")
_CLAIM_GAP = _punctuation_gap(r"[.?!,;]")
_CORRECTION_LABEL = r"(?:correction|(?:in\s+)?conclusion|(?:wait,\s+)?i\s+(?:was\s+wrong|made\s+an\s+error))"
_BOLD_CORRECTION = "|".join(rf"{marker}{_CORRECTION_LABEL}(?:\s*:{marker}|{marker}\s*:)" for marker in _BOLD_MARKERS)
_CORRECTION_INTRO = rf"(?:{_CORRECTION_LABEL}\s*:|{_BOLD_CORRECTION})"
_FINAL_CLAIM = re.compile(
    rf"(?:(?:^|{_CLAIM_GAP})(?:{_CORRECTION_INTRO}\s*)?|(?P<colon>(?<=:)\s*))"
    rf"(?:(?:so|therefore|thus|hence|actually)\b[,\s]+)?"
    rf"(?:{_CLAIM_PREFIX}\s+)*(?:{_CLAIM_PREFIX}|(?P<claim_bold>{_BOLD_DELIMITER}){_CLAIM_PREFIX})",
    re.IGNORECASE,
)
_CLAIM_EXPLANATION = re.compile(
    rf"(?:,\s*|\s+)(?:because|since)\b|,\s*which\b|{_SENTENCE_GAP}(?=(?:this|that|it|the|i|we)\s)",
    re.IGNORECASE,
)
MATH_ALTERNATIVE = r"\b(?:and|or|versus|alternatively)\b"
_WRAPPED_ALTERNATIVE = re.compile(rf"{MATH_ALTERNATIVE}\s*$", re.IGNORECASE)
_ANSWER_RESTATEMENT = re.compile(rf"(?<!\w)(?:{_BOLD_DELIMITER})?{_ANSWER_PREFIX}", re.IGNORECASE)
_COUNTING_ANSWER = re.compile(r"there\s+(?:is|are)\s+(.+?)\s+ways?", re.IGNORECASE)
_BOLD_ANSWER = re.compile(rf"(?P<marker>{_BOLD_DELIMITER})(?P<value>(?:(?!(?P=marker)).)+)(?P=marker)(?:\s*\.)?")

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
    return bold["value"].strip() if bold else value


def _last_explicit_claim(text: str) -> re.Match[str] | None:
    claim = None
    for match in _FINAL_CLAIM.finditer(text):
        # After a claim, a colon in prose can introduce an incidental value.
        if match["colon"] is not None and claim:
            continue
        claim = match
    return claim


def final_math_claim(line: str, *, allow_explanation: bool = True) -> str:
    """Read a labelled claim, counting reply, or bare expression from the final line."""
    line = _unwrap_bold_answer(line)
    outside = _outside_braces(line)
    if claim := _last_explicit_claim(outside):
        if marker := claim["claim_bold"]:
            closing = outside.find(marker, claim.end())
            if closing == -1:
                return ""
            # Remove the closing marker from both views so trailing text stays in the candidate.
            after = closing + len(marker)
            line = line[:closing] + line[after:]
            outside = outside[:closing] + outside[after:]
        explanation = _CLAIM_EXPLANATION.search(outside, claim.end()) if allow_explanation else None
        end = explanation.start() if explanation else len(line)
        # A later answer label outside the supported claim boundaries can retract the value.
        if _ANSWER_RESTATEMENT.search(outside, end):
            return ""
        line = line[claim.end() : end]
    elif counting := _COUNTING_ANSWER.fullmatch(outside.removesuffix(".")):
        line = line[counting.start(1) : counting.end(1)]

    return _unwrap_bold_answer(line).removesuffix(".").rstrip()


def _final_math_line_start(text: str) -> int:
    line = last_line(text) or ""
    start = len(text) - len(line)
    for opening, closing in ((r"\[", r"\]"), ("$$", "$$")):
        if text.endswith(closing) and (display_start := text.rfind(opening, 0, len(text) - len(closing))) >= 0:
            start = min(start, text.rfind("\n", 0, display_start) + 1)
    return start


def single_math_claim(text: str) -> tuple[str, str]:
    """Return the final claim and preceding line or block, or two blanks for competing claims."""
    text = text.strip().removesuffix(".").rstrip()
    start = _final_math_line_start(text)
    previous = text[:start].rstrip()
    claims = [
        match
        for match in re.finditer(_FINAL_CLAIM.pattern, _outside_braces(text), re.IGNORECASE | re.MULTILINE)
        if match["colon"] is None
    ]
    if len(claims) > 1 or text.count(BOXED) > 1 or _WRAPPED_ALTERNATIVE.search(previous):
        return "", ""
    if claims and claims[0].start() < start and text[claims[0].end() : start].strip():
        return "", ""

    candidate = final_math_claim(text[start:], allow_explanation=False)
    if BOXED in text:
        value = strip_math_delimiters(candidate)
        boxed = extract_boxed(value)
        if (
            not boxed
            or not value.startswith(BOXED)
            or value[len(BOXED) : -1].strip() != boxed
            or not value.endswith("}")
        ):
            return "", ""
        candidate = boxed
    return candidate, final_math_claim(previous[_final_math_line_start(previous) :], allow_explanation=False)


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
