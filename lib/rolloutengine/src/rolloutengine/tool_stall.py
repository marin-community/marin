# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Detect repeated batches of tool actions and observations."""

import json
import re
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

# The 16-copy Mochi replay caught cycles of up to five tool turns. Eight leaves
# room for longer cycles while bounding the history.
MAX_TOOL_PERIOD = 8
_WAIT_COMMANDS = frozenset({"ps", "sleep", "wait"})
_JOBS_LIST_ARGUMENT = re.compile(r"--|-[lnprs]+|%\S*")
_SHELL_SYNTAX = re.compile(r"[;&|<>`$()\\\n\r]")
_QUOTED_SHELL_VARIABLE = re.compile(r'(?<!\S)"\$(?:[A-Za-z_]\w*|\{[A-Za-z_]\w*\})"(?=\s|$)', re.ASCII)


def is_wait_command(command: str) -> bool:
    """Recognize an empty command, a simple wait, or a process poll."""
    command = command.strip()
    if not command:
        return True
    executable, *arguments = command.split()
    if executable == "jobs":
        is_poll = all(_JOBS_LIST_ARGUMENT.fullmatch(argument) for argument in arguments)
    else:
        is_poll = executable in _WAIT_COMMANDS
    return is_poll and _SHELL_SYNTAX.search(_QUOTED_SHELL_VARIABLE.sub("", command)) is None


@dataclass(frozen=True)
class ToolAction:
    """A completed tool call identified by its name and canonical JSON arguments."""

    name: str
    arguments_json: str
    is_wait: bool


type ToolBatch = tuple[tuple[ToolAction, str], ...]
"""The ordered calls and exact result contents of one completed tool turn."""


def completed_batch(
    actions: tuple[ToolAction, ...],
    observations: tuple[Mapping[str, Any], ...],
) -> ToolBatch | None:
    """Pair a turn's calls with its results.

    When the turn has one observation per call, each call pairs with its own content. Otherwise every call
    shares the joined contents of the turn's observations, which is how an agent harness reports the messages
    that answered its turn.
    """
    if not actions:
        return None
    contents = [_content(observation) for observation in observations]
    if len(contents) == len(actions):
        return tuple(zip(actions, contents, strict=True))
    joined = json.dumps({"observations": contents})
    return tuple((action, joined) for action in actions)


def _content(observation: Mapping[str, Any]) -> str:
    content = observation.get("content")
    return content if isinstance(content, str) else json.dumps(content, default=str)


class ToolStallWindow:
    """Check the tail of completed tool batches for identical cycles."""

    def __init__(self, copies: int):
        self.copies = copies
        self.batches: deque[ToolBatch] = deque(maxlen=MAX_TOOL_PERIOD * copies)

    def record(self, batch: ToolBatch | None) -> None:
        """Advance the window once the next model request is recorded."""
        if batch is None:
            self.batches.clear()
        else:
            self.batches.append(batch)

    def stalls_with(self, batch: ToolBatch) -> bool:
        """Check whether the pending batch closes a repeated cycle with an action beyond waiting."""
        if len(self.batches) + 1 < self.copies:
            return False

        batches = [*self.batches, batch]
        for period in range(1, min(MAX_TOOL_PERIOD, len(batches) // self.copies) + 1):
            cycle = batches[-period:]
            if batches[-period * self.copies :] == cycle * self.copies and any(
                not action.is_wait for batch in cycle for action, _ in batch
            ):
                return True
        return False
