# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Detect and repair deterministic conversion artifacts in OpenAI-format SFT chats.

Two artifacts are covered:

- Terminus harness warnings that no longer apply. The Terminus converter re-serializes each assistant command as
  bare JSON and drops incidental prose around it, but the next observation still carries the harness complaint
  about that prose. :func:`drop_stale_json_warnings` removes only the complaints the converted turn cannot trigger.
- Explicit placeholder tool arguments, such as ``"YOUR_API_KEY"`` or an ungrounded ``"123456"``, that the
  assistant invented instead of taking from the conversation. :func:`placeholder_tool_arguments` reports them.
"""

import json
import re
from collections.abc import Iterator
from dataclasses import dataclass

WARNING_HEADER = "Previous response had warnings:\nWARNINGS: "
EXTRA_BEFORE_JSON = "Extra text detected before JSON object"
EXTRA_AFTER_JSON = "Extra text detected after JSON object"

PLACEHOLDER_TEXT = re.compile(
    r"(?i)[<{\[]?\s*(?:your|insert|enter)[_\s-]*(?:[a-z]+[_\s-]*){0,3}?"
    r"(?:api[_\s-]?key|access[_\s-]?key|key|token|secret|password)(?:[_\s-]*here)?\s*[>}\]]?"
    r"|(?:api[_\s-]?key|token|secret|password)[_\s-]*here"
    r"|<[A-Z][A-Z0-9_]*(?:KEY|TOKEN|SECRET|PASSWORD)>"
    r"|x{6,}"
)
SEQUENTIAL_DIGITS = frozenset("1234567890"[:length] for length in range(4, 11))


@dataclass(frozen=True)
class PlaceholderArgument:
    """An explicit placeholder value in an assistant tool call."""

    message_index: int
    tool: str
    path: str
    value: str


def drop_stale_json_warnings(messages: list[dict]) -> tuple[list[dict], int]:
    """Remove Terminus "extra text" warnings that the preceding converted assistant turn cannot trigger.

    A warning about text after the JSON object is stale when the assistant content is a bare JSON object. A warning
    about text before it is stale only when the turn also kept no reasoning, since rendered reasoning precedes the
    JSON. Other warnings, and observations that report an error, are kept. Returns the messages and the number of
    observations rewritten.
    """
    repaired = []
    rewritten = 0
    for index, message in enumerate(messages):
        previous = messages[index - 1] if index else None
        content = message.get("content")
        if (
            message.get("role") == "user"
            and isinstance(content, str)
            and content.startswith(WARNING_HEADER)
            and previous is not None
            and previous.get("role") == "assistant"
            and _is_bare_json_object(previous.get("content"))
        ):
            stale = {EXTRA_AFTER_JSON}
            if not previous.get("reasoning_content"):
                stale.add(EXTRA_BEFORE_JSON)
            new_content = _without_warnings(content, stale)
            if new_content != content:
                message = {**message, "content": new_content}
                rewritten += 1
        repaired.append(message)
    return repaired, rewritten


def _is_bare_json_object(content: object) -> bool:
    if not isinstance(content, str):
        return False
    try:
        return isinstance(json.loads(content), dict)
    except json.JSONDecodeError:
        return False


def _without_warnings(content: str, stale: set[str]) -> str:
    """Drop stale items from a harness warning list, or the whole header when none remain."""
    warnings_text, separator, terminal_output = content.removeprefix(WARNING_HEADER).partition("\n\n")
    if not separator:
        return content
    items = warnings_text.split("\n")
    if not all(item.startswith("- ") for item in items):
        return content
    kept = [item for item in items if item.removeprefix("- ") not in stale]
    if len(kept) == len(items):
        return content
    if not kept:
        return terminal_output
    return f"{WARNING_HEADER}{chr(10).join(kept)}\n\n{terminal_output}"


def placeholder_tool_arguments(messages: list[dict]) -> list[PlaceholderArgument]:
    """Return explicit placeholder values in assistant tool calls that no earlier non-assistant turn supplies.

    A value counts as a placeholder when it is a fill-in token such as ``YOUR_API_KEY``, ``api_key_here`` or
    ``<ACCESS_TOKEN>``, or an ascending digit run such as ``1234`` or ``123456``. A value that appears in an earlier
    system, user, or tool turn is grounded and not reported. Invented values that look plausible are out of scope.
    """
    findings = []
    context = ""
    for index, message in enumerate(messages):
        role = message.get("role")
        if role != "assistant":
            content = message.get("content")
            if isinstance(content, str):
                context += "\n" + content.casefold()
            continue
        for call in message.get("tool_calls") or []:
            function = call.get("function") or {}
            arguments = function.get("arguments")
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments)
                except json.JSONDecodeError:
                    continue
            for path, value in _scalar_arguments(arguments, ""):
                if _is_placeholder(value) and value.casefold() not in context:
                    findings.append(PlaceholderArgument(index, str(function.get("name", "")), path, value))
    return findings


def _scalar_arguments(value: object, path: str) -> Iterator[tuple[str, str]]:
    if isinstance(value, dict):
        for key, item in value.items():
            yield from _scalar_arguments(item, f"{path}.{key}" if path else str(key))
    elif isinstance(value, list):
        for position, item in enumerate(value):
            yield from _scalar_arguments(item, f"{path}[{position}]")
    elif isinstance(value, str):
        yield path, value.strip()
    elif isinstance(value, int) and not isinstance(value, bool):
        yield path, str(value)


def _is_placeholder(value: str) -> bool:
    return value in SEQUENTIAL_DIGITS or PLACEHOLDER_TEXT.fullmatch(value) is not None
