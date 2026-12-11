# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Accept a Terminus-2 JSON reply exactly as the agent's plain JSON parser accepts it.

This ports the acceptance rules of ``rolloutengine.agents.terminus.terminus_json_plain_parser``
(adapted from Harbor's Terminus-2 agent, Apache-2.0) without its warnings, so a grader accepts the
replies the agent would execute. verifyit cannot import rolloutengine; rolloutengine's tests check
that both parsers accept the same replies.
"""

import json
import re
from dataclasses import dataclass

REQUIRED_FIELDS = ("analysis", "plan", "commands")
_TRUE_STRINGS = ("true", "1", "yes")
_FLAT_OBJECT = re.compile(r"\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}", re.DOTALL)


@dataclass(frozen=True)
class TerminusReply:
    """The keystrokes of each command and whether the reply declares the task complete."""

    keystrokes: tuple[str, ...]
    task_complete: bool


class TerminusReplyError(ValueError):
    """The agent would reject the reply and execute nothing."""


def parse_terminus_reply(text: str) -> TerminusReply:
    """Parse a reply, applying the agent's two auto-fixes when the plain parse fails.

    Raises ``TerminusReplyError`` with the plain parse's error when no fix produces a valid reply.
    """
    try:
        return _parse(text)
    except TerminusReplyError as error:
        for fixed in (_close_braces(text, str(error)), _flat_object(text)):
            if fixed is None:
                continue
            try:
                return _parse(fixed)
            except TerminusReplyError:
                continue
        raise


def _parse(text: str) -> TerminusReply:
    content = _first_object(text)
    if not content:
        raise TerminusReplyError("No valid JSON found in response")
    try:
        data = json.loads(content)
    except json.JSONDecodeError as error:
        raise TerminusReplyError(f"Invalid JSON: {error!s}") from error
    if not isinstance(data, dict):
        raise TerminusReplyError("Response must be a JSON object")
    if missing := [name for name in REQUIRED_FIELDS if name not in data]:
        raise TerminusReplyError(f"Missing required fields: {', '.join(missing)}")
    commands = data["commands"]
    if not isinstance(commands, list):
        raise TerminusReplyError("Field 'commands' must be an array")
    complete = data.get("task_complete", False)
    if isinstance(complete, str):
        complete = complete.lower() in _TRUE_STRINGS
    complete = bool(complete)
    try:
        keystrokes = _keystrokes(commands)
    except TerminusReplyError:
        # The agent treats a malformed command list as a warning when the reply completes the task.
        if complete:
            return TerminusReply(keystrokes=(), task_complete=True)
        raise
    return TerminusReply(keystrokes=keystrokes, task_complete=complete)


def _keystrokes(commands: list) -> tuple[str, ...]:
    keystrokes = []
    for index, command in enumerate(commands, start=1):
        if not isinstance(command, dict):
            raise TerminusReplyError(f"Command {index} must be an object")
        if "keystrokes" not in command:
            raise TerminusReplyError(f"Command {index} missing required 'keystrokes' field")
        if not isinstance(command["keystrokes"], str):
            raise TerminusReplyError(f"Command {index} 'keystrokes' must be a string")
        keystrokes.append(command["keystrokes"])
    return tuple(keystrokes)


def _first_object(text: str) -> str:
    """The first balanced top-level JSON object, scanning strings and escapes as the agent does."""
    start = -1
    depth = 0
    in_string = False
    escaped = False
    for index, char in enumerate(text):
        if escaped:
            escaped = False
            continue
        if char == "\\":
            escaped = True
            continue
        if char == '"':
            in_string = not in_string
            continue
        if in_string:
            continue
        if char == "{":
            if depth == 0:
                start = index
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0 and start != -1:
                return text[start : index + 1]
    return ""


def _close_braces(text: str, error: str) -> str | None:
    if not any(marker in error for marker in ("Invalid JSON", "Expecting", "Unterminated", "No valid JSON found")):
        return None
    missing = text.count("{") - text.count("}")
    return text + "}" * missing if missing > 0 else None


def _flat_object(text: str) -> str | None:
    for match in _FLAT_OBJECT.findall(text):
        try:
            json.loads(match)
        except json.JSONDecodeError:
            continue
        return match
    return None
