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
_INTERSECTION_PREFIX = _claim_prefix(r"(?:the\s+)?(?:point\s+of\s+)?intersection")
_CLAIM_PREFIX = rf"(?:{_ANSWER_PREFIX}|{_RESULT_PREFIX}|{_INTERSECTION_PREFIX}|####(?=\s|$))"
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
_ANSWER_RESTATEMENT = re.compile(
    rf"(?<!\w)(?:{_BOLD_DELIMITER})?(?:{_ANSWER_PREFIX}|{_INTERSECTION_PREFIX})", re.IGNORECASE
)
_COUNTING_ANSWER = re.compile(r"there\s+(?:is|are)\s+(.+?)\s+ways?", re.IGNORECASE)
_MARKDOWN_ANSWER = re.compile(
    rf"(?P<marker>{_BOLD_DELIMITER}|`)(?P<value>(?:(?!(?P=marker)).)+)(?P=marker)(?:\s*\.)?", re.DOTALL
)
_BOX_CORRECTION = re.compile(rf"^(?:{_CORRECTION_INTRO}|that was wrong,\s*actually\b)", re.IGNORECASE)
_BOX_OPENING = re.compile(r"(?:\s|\$|\\[\[(]|\*\*|__|`)+$")
_BOX_CLOSING = re.compile(r"^(?:\s|\$|\\[\])\\]|\*\*|__|`|\\end\{[A-Za-z*]+\}|[.,;:](?![0-9]))*")
_BOX_CONTINUATION = re.compile(
    r"(?:\b(?:or|either|and|versus|not|rather than|instead of)|"
    r"\\(?:text|mbox|mathrm)\s*\{\s*(?:or|and)\s*\}|[+*/^<>{\N{MINUS SIGN}-])\s*$",
    re.IGNORECASE,
)
_BOX_EXPLANATION = re.compile(r"\(?[A-Za-z]{2,}\b")
_BOX_RETRACTION = re.compile(r"^(?:is|was|would be)\s+(?:wrong|incorrect|not)\b", re.IGNORECASE)
_ALTERNATIVE_START = re.compile(r"^(?:or|and|alternatively|instead|versus|but|plus|minus|times)\b", re.IGNORECASE)
_ALTERNATIVE_SENTENCE = re.compile(r"(?:[.?!;]\s+|\n\s*)(?:or\b|alternatively\b)", re.IGNORECASE)
_CONTINUED_ALTERNATIVE = re.compile(r"\b(?:or|either)$", re.IGNORECASE)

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
    end = _box_end(text, start)
    return text[start + len(BOXED) : end - 1].strip() if end is not None else None


def _box_end(text: str, start: int) -> int | None:
    """Return the index after the box's closing brace, or None if the box stays open."""
    body = start + len(BOXED)
    depth = 0
    for token in _LATEX_BRACE.finditer(text, body):
        if token[0] == "{":
            depth += 1
        elif token[0] == "}":
            if depth == 0:
                return token.end()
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


def _unwrap_markdown_answer(text: str) -> str:
    value = text.strip()
    wrapped = _MARKDOWN_ANSWER.fullmatch(value)
    return wrapped["value"].strip() if wrapped else value


def _last_explicit_claim(text: str) -> re.Match[str] | None:
    claim = None
    for match in _FINAL_CLAIM.finditer(text):
        # After a claim, a colon in prose can introduce an incidental value.
        if match["colon"] is not None and claim:
            continue
        claim = match
    return claim


def final_math_claim(text: str) -> str:
    """Read a labelled claim, counting reply, or bare expression from the final line."""
    lines = text.rstrip().splitlines()
    line = _unwrap_markdown_answer(lines.pop()) if lines else ""
    previous_line = next((prior.strip() for prior in reversed(lines) if prior.strip()), "")
    if _CONTINUED_ALTERNATIVE.search(previous_line):
        return ""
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
        explanation = _CLAIM_EXPLANATION.search(outside, claim.end())
        end = explanation.start() if explanation else len(line)
        # A later answer label outside the supported claim boundaries can retract the value.
        if _ANSWER_RESTATEMENT.search(outside, end) or _ALTERNATIVE_SENTENCE.search(outside, end):
            return ""
        line = line[claim.end() : end]
    elif counting := _COUNTING_ANSWER.fullmatch(outside.removesuffix(".")):
        line = line[counting.start(1) : counting.end(1)]

    return _unwrap_markdown_answer(line).removesuffix(".").rstrip()


def final_boxed_math_claim(text: str) -> str:
    """Read a final claim containing one whole box, with earlier boxes allowed after a correction."""
    start = text.rfind(BOXED)
    end = _box_end(text, start)
    if end is None:
        return ""

    history, _, line = text[:start].rpartition("\n")
    if BOXED in line or (BOXED in history and not _BOX_CORRECTION.match(line.lstrip())):
        return ""
    if _BOX_CONTINUATION.search(_BOX_OPENING.sub("", text[:start])):
        return ""

    # A box can close a derivation or precede a prose explanation. Check its
    # surroundings for operators and other claims before using the box alone.
    suffix = _BOX_CLOSING.sub("", text[end:])
    if suffix and (
        not _BOX_EXPLANATION.match(suffix)
        or _ALTERNATIVE_START.match(suffix)
        or _ALTERNATIVE_SENTENCE.search(suffix)
        or _BOX_RETRACTION.match(suffix)
        or _FINAL_CLAIM.search(suffix)
    ):
        return ""
    return _unwrap_markdown_answer(text[start + len(BOXED) : end - 1]).removesuffix(".").rstrip()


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
