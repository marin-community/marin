# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Detect placeholder tool-call arguments in converted Harmony SFT chats.

The patterns and grounding rules are the ones measured in the agentic tool-call audit (issue 11723).
"""

import json
import re
from collections.abc import Iterator, Sequence

# Whole-value patterns, tried after stripping whitespace: your_* fill-ins, *_here fill-ins,
# <name>/{{name}}/[NAME] templates, dummy digits, dummy words, and example identities.
PLACEHOLDER_PATTERNS = (
    re.compile(r"^\W*your[\s_\-]?[a-z0-9_\-\s]*\W*$", re.I),
    re.compile(r"^[A-Za-z0-9_\-]*[_\-]here$", re.I),
    re.compile(r'^\s*(<[^<>:"]{2,60}>|\{\{?[^{}:"]{2,60}\}?\}|\[[A-Z0-9_ \-]{2,60}\])\s*$'),
    re.compile(
        r"^(1234|12345|123456|1234567|12345678|123456789|1234567890|0000|000000|0123456789|"
        r"123-456-7890|555-555-5555|\(555\) ?555-5555|555-1234|4111111111111111|9999)$"
    ),
    re.compile(
        r"^(placeholder|placeholder[_\-]\w+|x{3,}|dummy|dummy[_\-]\w+|sample[_\-]\w+|abc123|abcdef|"
        r"test[_\-]?api[_\-]?key|api[_\-]?key|apikey|my[_\-]?api[_\-]?key|insert[_\-\s]\w+.*|"
        r"replace[_\-\s]with.*|enter[_\-\s]\w+.*|todo|tbd|n/a)$",
        re.I,
    ),
    re.compile(
        r"^(john[_\.\s]?doe|jane[_\.\s]?doe|(user|test|example|john\.doe|jane\.doe|name)@example\.(com|org)|"
        r"example\.com|https?://(www\.)?example\.com\S*)$",
        re.I,
    ),
)
MAX_VALUE_CHARS = 80
_DIGITS = re.compile(r"[\d\s\-()./]+")
_DIGIT_SEPARATORS = re.compile(r"[\s\-()./]")
_BLACK = re.compile(r"#?0{6}")


def _argument_values(value: object, path: str = "") -> Iterator[tuple[str, str]]:
    if isinstance(value, dict):
        for key, item in value.items():
            yield from _argument_values(item, f"{path}.{key}" if path else key)
    elif isinstance(value, list):
        for index, item in enumerate(value):
            yield from _argument_values(item, f"{path}[{index}]")
    elif isinstance(value, str) or (isinstance(value, int | float) and not isinstance(value, bool)):
        yield path, str(value)


def _text(message: dict) -> str:
    return "".join(part["text"] for part in message["content"])


def has_placeholder_argument(messages: Sequence[dict]) -> bool:
    """Return whether an assistant tool call has a placeholder value absent from its context.

    ``messages`` are converted Harmony messages, as produced by ``row_to_chat_doc``: content is a list of
    text parts and a tool call is an assistant message whose ``recipient`` starts with ``functions.``.
    A value is grounded if it occurs, case-insensitively, in any system or developer message or in an
    earlier user or tool message. Values made only of digits and separators are also grounded when the
    digits occur in that context with separators removed. Values longer than 80 characters, all-zero
    ``*color*`` arguments (black), and calls whose arguments are not a JSON object are skipped.
    """
    system_text = "\n".join(_text(message) for message in messages if message["role"] in ("system", "developer"))
    context = [system_text.lower()]
    for message in messages:
        role = message["role"]
        if role in ("user", "tool"):
            context.append(_text(message).lower())
        if role != "assistant" or not (message.get("recipient") or "").startswith("functions."):
            continue
        try:
            arguments = json.loads(_text(message))
        except json.JSONDecodeError:
            continue
        if not isinstance(arguments, dict):
            continue
        for path, value in _argument_values(arguments):
            value = value.strip()
            if len(value) > MAX_VALUE_CHARS or ("color" in path.lower() and _BLACK.fullmatch(value)):
                continue
            if not any(pattern.match(value) for pattern in PLACEHOLDER_PATTERNS):
                continue
            value = value.lower()
            if any(value in text for text in context):
                continue
            if _DIGITS.fullmatch(value):
                digits = _DIGIT_SEPARATORS.sub("", value)
                if any(digits in _DIGIT_SEPARATORS.sub("", text) for text in context):
                    continue
            return True
    return False
