# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Detect translation damage in Nemotron multilingual v2 math replies.

The translated replies lose closing braces (``\\begin{aligned`` without ``}``,
``w^{2=``, an unclosed ``\\boxed{``), keep literal ``\\n`` escapes in place of
line breaks, or stay in English. Each check reads only the visible reply.
"""

import re
from collections import Counter
from collections.abc import Iterator
from enum import StrEnum
from types import MappingProxyType

_FENCED = re.compile(r"(?ms)^ {0,3}(`{3,}|~{3,})[^\n]*\n.*?^ {0,3}\1[\t ]*$")
_GROUP = re.compile(r"\\.|[{}]", re.S)
_BOX = re.compile(r"(?<!\\)\\boxed\s*\{")
_BEGIN = re.compile(r"\\begin\{([A-Za-z*]+)\}")
_END = re.compile(r"\\end\{([A-Za-z*]+)\}")
_BARE_ENVIRONMENT = re.compile(r"\\(?:begin|end)(?!\{[A-Za-z*]+\})")
_ESCAPED_PARAGRAPH = re.compile(r"(?<!\\)\\n\\n")
_SCRIPTS = MappingProxyType(
    {
        "hi": re.compile(r"[\u0900-\u097f]"),
        "ja": re.compile(r"[\u3040-\u30ff\u3400-\u9fff]"),
        "ko": re.compile(r"[\uac00-\ud7af\u1100-\u11ff\u3130-\u318f]"),
    }
)
_MATH_SPAN = re.compile(r"\$\$.*?\$\$|\$[^$]*\$|\\\(.*?\\\)|\\\[.*?\\\]", re.S)
_LATEX_COMMAND = re.compile(r"\\[A-Za-z]+")
_LETTER = re.compile(r"[^\W\d_]")
MIN_LETTERS_FOR_LANGUAGE = 40
MULTILINGUAL_V2_LANGUAGES = ("hi", "ja", "ko", "pt")


class MathReplyDefect(StrEnum):
    FLATTENED_NEWLINES = "flattened_newlines"
    BROKEN_LATEX = "broken_latex"
    MISSING_SCRIPT = "missing_script"


def _has_flattened_newlines(reply: str) -> bool:
    return "\n" not in reply and len(_ESCAPED_PARAGRAPH.findall(reply)) >= 2


def _brace_steps(text: str, start: int = 0) -> Iterator[int]:
    """Yield +1 for each unescaped ``{`` and -1 for each unescaped ``}`` from ``start``."""
    for token in _GROUP.finditer(text, start):
        if token[0] in "{}":
            yield 1 if token[0] == "{" else -1


def _has_unclosed_box(text: str) -> bool:
    for box in _BOX.finditer(text):
        depth = 1
        for step in _brace_steps(text, box.end()):
            depth += step
            if depth == 0:
                break
        else:
            return True
    return False


def _has_unbalanced_braces(text: str) -> bool:
    depth = 0
    for step in _brace_steps(text):
        depth += step
        if depth < 0:
            return True
    return depth != 0


def _has_broken_latex(reply: str) -> bool:
    text = _FENCED.sub("", reply)
    if _has_unbalanced_braces(text):
        return True
    if _BARE_ENVIRONMENT.search(text) or Counter(_BEGIN.findall(text)) != Counter(_END.findall(text)):
        return True
    return _has_unclosed_box(text)


def _is_missing_script(reply: str, language: str) -> bool:
    script = _SCRIPTS.get(language)
    if script is None:
        return False
    prose = _LATEX_COMMAND.sub(" ", _MATH_SPAN.sub(" ", _FENCED.sub(" ", reply)))
    letters = len(_LETTER.findall(prose))
    return letters >= MIN_LETTERS_FOR_LANGUAGE and not script.search(prose)


def multilingual_math_defect(reply: str, language: str) -> MathReplyDefect | None:
    """Return the first translation defect found in a visible math reply, or None.

    ``language`` is one of the multilingual v2 codes: ``hi``, ``ja``, ``ko`` or ``pt``. Portuguese shares the Latin
    script with English, so it gets no script check.
    """
    if language not in MULTILINGUAL_V2_LANGUAGES:
        raise ValueError(
            f"Unsupported multilingual v2 language {language!r}; expected one of {MULTILINGUAL_V2_LANGUAGES}"
        )
    if _has_flattened_newlines(reply):
        return MathReplyDefect.FLATTENED_NEWLINES
    if _has_broken_latex(reply):
        return MathReplyDefect.BROKEN_LATEX
    if _is_missing_script(reply, language):
        return MathReplyDefect.MISSING_SCRIPT
    return None
