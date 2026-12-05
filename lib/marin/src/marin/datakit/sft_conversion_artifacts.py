# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Repair stale Terminus warnings and detect placeholder arguments in OpenAI-format SFT chats."""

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

    The Terminus converter serializes commands as bare JSON objects, making trailing-text warnings stale.
    A leading-text warning is also stale if the turn has no retained reasoning, which would render before the JSON.
    Preserve other warnings and error observations. When the last warning is removed, keep only the terminal output.
    Return the messages and the number of rewritten observations.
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
    """Return ungrounded placeholder values in assistant tool calls.

    Placeholders include fill-in tokens such as ``YOUR_API_KEY`` and ``<ACCESS_TOKEN>``, and prefixes of
    ``1234567890`` with at least four digits. A case-insensitive substring match in earlier non-assistant text
    grounds the value.
    Tool-call arguments that are not valid JSON raise ``json.JSONDecodeError``.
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
                arguments = json.loads(arguments)
            for path, value in _string_and_int_arguments(arguments, ""):
                if _is_placeholder(value) and value.casefold() not in context:
                    findings.append(PlaceholderArgument(index, str(function.get("name", "")), path, value))
    return findings


def _string_and_int_arguments(value: object, path: str) -> Iterator[tuple[str, str]]:
    if isinstance(value, dict):
        for key, item in value.items():
            yield from _string_and_int_arguments(item, f"{path}.{key}" if path else str(key))
    elif isinstance(value, list):
        for position, item in enumerate(value):
            yield from _string_and_int_arguments(item, f"{path}[{position}]")
    elif isinstance(value, str):
        yield path, value.strip()
    elif isinstance(value, int) and not isinstance(value, bool):
        yield path, str(value)


def _is_placeholder(value: str) -> bool:
    return value in SEQUENTIAL_DIGITS or PLACEHOLDER_TEXT.fullmatch(value) is not None
