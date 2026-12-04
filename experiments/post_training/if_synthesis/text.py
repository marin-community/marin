# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Text units that constraint checkers count: words, sentences, paragraphs, lines and list items.

Every instruction that counts one of these units states the same definition to the model, so the
checker and the instruction never disagree about what a unit is.
"""

import re

WORD = re.compile(r"\w+(?:['\u2019-]\w+)*", re.UNICODE)
SENTENCE_END = re.compile(r"(?<=[.!?])[\"'\u201d\u2019)\]]*\s+")
PARAGRAPH_BREAK = re.compile(r"\n[ \t]*\n")
BULLET_LINE = re.compile(r"^[ \t]*[-*•][ \t]+\S", re.MULTILINE)
TOP_BULLET_LINE = re.compile(r"^[-*•][ \t]+\S", re.MULTILINE)
NUMBERED_LINE = re.compile(r"^[ \t]*(\d+)[.)][ \t]+\S", re.MULTILINE)
HEADING_LINE = re.compile(r"^(#{1,6})[ \t]+\S.*$", re.MULTILINE)
FENCE = re.compile(r"^```[^\n]*\n.*?^```[ \t]*$", re.MULTILINE | re.DOTALL)

# Unit definitions repeated in instructions that count the unit.
WORD_DEF = "a word is any run of letters or digits, and hyphenated or apostrophe words count once"
SENTENCE_DEF = "a sentence ends with a period, question mark or exclamation mark"
PARAGRAPH_DEF = "paragraphs are separated by one blank line"


def words(text: str) -> list[str]:
    return WORD.findall(text)


def sentences(text: str) -> list[str]:
    """Split on terminal punctuation followed by whitespace; each non-empty line break also ends a sentence."""
    out = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        out.extend(part.strip() for part in SENTENCE_END.split(line) if part.strip())
    return [s for s in out if words(s)]


def paragraphs(text: str) -> list[str]:
    return [p.strip() for p in PARAGRAPH_BREAK.split(text.strip()) if p.strip()]


def nonempty_lines(text: str) -> list[str]:
    return [line for line in text.splitlines() if line.strip()]


def strip_code(text: str) -> str:
    return FENCE.sub("", text)
