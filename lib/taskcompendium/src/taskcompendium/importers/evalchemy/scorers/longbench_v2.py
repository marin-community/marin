# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""LongBench v2 answer extraction.

The prompt asks for "The correct answer is (X)". Upstream ``pred.py`` matches that sentence case-sensitively:
https://github.com/THUDM/LongBench/blob/2e00731f8d0bff23dc4325161044d0ed8af94c1e/pred.py
This extractor also reads the forms that models write in its place: any case of the sentence, "The answer is",
a colon or "Choice"/"Option" before the letter, a "Final answer: X" line, and a reply whose last line is only the letter.
"""

import re

from verifyit.grade import InvalidTask, Reward, scored

LONGBENCH_V2_CHOICES = ("A", "B", "C", "D")
_SENTENCE = r"(?i:the\s+(?:correct\s+)?answer\s+is)\s*:?\s*(?:(?i:choice|option)\s+)?"
_PARENTHESIZED = re.compile(_SENTENCE + r"\(([A-D])\)")
_BARE = re.compile(_SENTENCE + r"([A-D])(?!\w)")
_FINAL_ANSWER = re.compile(r"(?i:final\s+answer)\s*:?\s*\(?([A-D])\)?(?!\w)")
_LETTER_LINE = re.compile(r"\(?([A-D])\)?\.?")
_REASONING_END = "</think>"


def extract_answer(response: str) -> str | None:
    """Return the stated choice letter, ignoring Markdown emphasis.

    The answer sentence wins, and its first parenthesized ``(X)`` wins over an earlier bare ``is X``. Without the
    sentence, the last "Final answer: X" counts, then a last line that holds only the letter.
    """
    response = response.replace("*", "")
    match = _PARENTHESIZED.search(response) or _BARE.search(response)
    if match:
        return match.group(1)
    finals = _FINAL_ANSWER.findall(response)
    if finals:
        return finals[-1]
    lines = [line.strip() for line in response.splitlines() if line.strip()]
    match = _LETTER_LINE.fullmatch(lines[-1]) if lines else None
    return match.group(1) if match else None


def grade_longbench_v2(expected: str, response: str) -> Reward:
    """Score exact choice-letter accuracy after the last inline ``</think>`` tag."""
    if expected not in LONGBENCH_V2_CHOICES:
        raise InvalidTask(f"LongBench v2 requires a gold letter in A-D, got {expected!r}")
    answer = extract_answer(response.rsplit(_REASONING_END, 1)[-1])
    return scored(
        float(answer == expected),
        metrics={"accuracy": float(answer == expected)},
        model_answer=answer,
        answer_extraction_errors=[] if answer is not None else ["failed_to_parse"],
    )
