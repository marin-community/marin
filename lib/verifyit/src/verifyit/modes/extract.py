# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

r"""Pulling a final answer out of free-form model output.

The answer-file modes share a few ways of narrowing an output file to one candidate string: the
body of a fenced code block, the last ``\boxed{}`` expression, the last non-empty line, and
whitespace normalization. Nothing here inspects a spec or decides a reward; each mode composes
these as its own extraction rule.
"""

import re
from collections.abc import Sequence

BOXED = r"\boxed{"

_FENCE = re.compile(r"```(?:[a-zA-Z0-9_+-]*)?\s*(.*?)```", re.DOTALL)
_WHITESPACE = re.compile(r"\s+")
# Longest-first: ``$$`` must be tried before ``$``.
_MATH_DELIMITERS = ((r"\[", r"\]"), (r"\(", r"\)"), ("$$", "$$"), ("$", "$"))
_DOLLAR_CONTENT = re.compile(r"(?:\\.|[^\\$])*", re.DOTALL)
_LATEX_BRACE = re.compile(r"\\.|[{}]")
_ESCAPED_SUFFIX = re.compile(r"(?:^|[^\\])(?:\\\\)*\\$")
_INVISIBLE_DELIMITER = re.compile(r"\\(?:left|right|middle|(?:big|Big|bigg|Bigg)[lrm]?)\s*\.$")

CLAIM_QUALIFIERS = r"(?:the\s+)?(?:final\s+)?"
_CLAIM_VERB = r"\s+(?:is|equals)(?:\b|(?=__))"
_CLAIM_MARKER = rf"(?:{_CLAIM_VERB}(?:\s*:)?|\s*:)"
BOLD_MARKERS = (r"\*\*", "__")
_BOLD_DELIMITER = "|".join(BOLD_MARKERS)


def _claim_prefix(subject: str) -> str:
    plain = subject + _CLAIM_MARKER
    bold = "|".join(
        rf"{marker}{subject}(?:{marker}{_CLAIM_MARKER}|{_CLAIM_VERB}{marker}\s*:|{_CLAIM_MARKER}{marker})"
        for marker in BOLD_MARKERS
    )
    return rf"(?:{plain}|{bold})"


def _punctuation_gap(punctuation: str) -> str:
    boundaries = "|".join(rf"(?<={punctuation}{marker})" for marker in ("", *BOLD_MARKERS))
    return rf"(?:{boundaries})\s+"


_ANSWER_PREFIX = _claim_prefix(rf"{CLAIM_QUALIFIERS}(?:correct\s+)?answer")
_RESULT_PREFIX = _claim_prefix(rf"{CLAIM_QUALIFIERS}result")
_CLAIM_PREFIX = rf"(?:{_ANSWER_PREFIX}|{_RESULT_PREFIX}|####(?=\s|$))"
_SENTENCE_GAP = _punctuation_gap(r"\.")
_CLAIM_GAP = _punctuation_gap(r"[.?!,;]")
_CORRECTION_LABEL = r"(?:correction|(?:in\s+)?conclusion|(?:wait,\s+)?i\s+(?:was\s+wrong|made\s+an\s+error))"
_BOLD_CORRECTION = "|".join(rf"{marker}{_CORRECTION_LABEL}(?:\s*:{marker}|{marker}\s*:)" for marker in BOLD_MARKERS)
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


def brace_end(text: str, body: int) -> int:
    """Index of the ``}`` closing a group whose content starts at ``body``, or ``-1``."""
    depth = 0
    for index in range(body, len(text)):
        char = text[index]
        if char == "{":
            depth += 1
        elif char == "}":
            if depth == 0:
                return index
            depth -= 1
    return -1


def extract_boxed(text: str) -> str | None:
    """The brace-balanced content of the last ``\\boxed{...}``, or ``None`` when there is none.

    An unterminated ``\\boxed{`` reads as no boxed expression.
    """
    start = text.rfind(BOXED)
    if start < 0:
        return None
    body = start + len(BOXED)
    end = brace_end(text, body)
    return None if end < 0 else text[body:end].strip()


def boxed_spans(text: str) -> list[tuple[int, int]]:
    """Start and end index of each outermost brace-balanced ``\\boxed{...}`` in ``text``, in order."""
    spans: list[tuple[int, int]] = []
    pos = 0
    while (start := text.find(BOXED, pos)) >= 0:
        end = brace_end(text, start + len(BOXED))
        if end < 0:
            break
        spans.append((start, end + 1))
        pos = end + 1
    return spans


def boxed_expressions(text: str) -> tuple[str, ...]:
    """Read each outermost box, using an empty entry for an unterminated final box."""
    spans = boxed_spans(text)
    expressions = tuple(text[start + len(BOXED) : end - 1].strip() for start, end in spans)
    offset = spans[-1][1] if spans else 0
    return (*expressions, "") if text.find(BOXED, offset) >= 0 else expressions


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


def unwrap_bold_answer(text: str) -> str:
    """The text inside one ``**`` or ``__`` pair that encloses the whole stripped text, with an optional final
    period after it, or else the stripped text."""
    value = text.strip()
    bold = _BOLD_ANSWER.fullmatch(value)
    return bold["value"].strip() if bold else value


def _explicit_claims(text: str) -> list[re.Match[str]]:
    claims = []
    for match in _FINAL_CLAIM.finditer(text):
        # After a claim, a colon in prose can introduce an incidental value.
        if match["colon"] is None or not claims:
            claims.append(match)
    return claims


def math_claim_introducer(line: str) -> bool:
    """Recognize a complete answer label whose expression is on the next line."""
    return _FINAL_CLAIM.fullmatch(unwrap_bold_answer(line).strip()) is not None


def explicit_math_claims(line: str) -> tuple[str, ...]:
    """Read every explicitly labelled math answer on the line."""
    value = unwrap_bold_answer(line)
    claims = _explicit_claims(_outside_braces(value))
    if not claims:
        return ()
    end_positions = [match.start() for match in claims[1:]] + [len(value)]
    return tuple(
        final_math_claim(value[claim.start() : end].strip()) for claim, end in zip(claims, end_positions, strict=True)
    )


def labelled_numeric_or_math_claims(lines: Sequence[str]) -> tuple[str, ...]:
    """Read explicit final claims, with malformed boxes left to the box extractor."""
    return tuple(
        claim
        for line in lines
        for claim in explicit_math_claims(line)
        if BOXED not in claim or extract_boxed(claim) is not None
    )


def final_math_claim(line: str) -> str:
    """Read a labelled claim, counting reply, or bare expression from the final line."""
    line = unwrap_bold_answer(line)
    outside = _outside_braces(line)
    if claims := _explicit_claims(outside):
        claim = claims[-1]
        if marker := claim["claim_bold"]:
            closing = outside.find(marker, claim.end())
            if closing == -1:
                return ""
            # Remove the closing marker from both views so trailing text stays in the candidate.
            after = closing + len(marker)
            line = line[:closing] + line[after:]
            outside = outside[:closing] + outside[after:]
        explanation = _CLAIM_EXPLANATION.search(outside, claim.end())
        end = explanation.start() if explanation else len(line)
        # A later answer label outside the supported claim boundaries can retract the value.
        if _ANSWER_RESTATEMENT.search(outside, end):
            return ""
        line = line[claim.end() : end]
    elif counting := _COUNTING_ANSWER.fullmatch(outside.removesuffix(".")):
        line = line[counting.start(1) : counting.end(1)]

    return strip_trailing_sentence_punctuation(unwrap_bold_answer(line), ".")


def collapse_whitespace(text: str) -> str:
    """Every run of whitespace becomes a single space, and the result is stripped."""
    return _WHITESPACE.sub(" ", text).strip()


def strip_trailing_sentence_punctuation(text: str, punctuation: str = ".,") -> str:
    """Drop one trailing sentence mark, keeping ellipses, LaTeX escapes, and invisible delimiters."""
    value = text.strip()
    if not value or value[-1] not in punctuation:
        return value
    if _ESCAPED_SUFFIX.search(value[:-1]) or _INVISIBLE_DELIMITER.search(value):
        return value
    stem = value[:-1].rstrip()
    if stem and stem[-1] in ".," and not _ESCAPED_SUFFIX.search(stem[:-1]):
        return value
    return stem


def strip_math_delimiters(text: str) -> str:
    """Remove the LaTeX math delimiters that wrap the whole expression, however many layers deep.

    A pair is only stripped when it is the one pair in the text, so expressions such as ``$a$ + $b$``
    and ``\\(a\\) and \\(b\\)`` are left alone.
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
            if left.startswith("$"):
                if _DOLLAR_CONTENT.fullmatch(content) is None:
                    continue
            elif left in content or right in content:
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
