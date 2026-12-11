# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Detect repeated batches of tool actions and observations."""

import re
from collections import deque
from dataclasses import dataclass

MAX_TOOL_PERIOD = 8
SHELL_WAIT_COMMANDS = frozenset({"jobs", "ps", "sleep", "wait"})
_JOBS_LIST_ARGUMENT = re.compile(r"--|-[lnprs]+|%\S*")
_SHELL_SYNTAX = re.compile(r"[;&|<>`$()\\\n\r]")
_QUOTED_SHELL_VARIABLE = re.compile(r'(?<!\S)"\$(?:[A-Za-z_]\w*|\{[A-Za-z_]\w*\})"(?=\s|$)', re.ASCII)


def is_wait_command(command: str) -> bool:
    """Recognize a simple shell wait or process poll."""
    command = command.strip()
    if not command:
        return True
    executable, *arguments = command.split()
    if executable not in SHELL_WAIT_COMMANDS:
        return False
    if executable == "jobs" and any(_JOBS_LIST_ARGUMENT.fullmatch(argument) is None for argument in arguments):
        return False
    return _SHELL_SYNTAX.search(_QUOTED_SHELL_VARIABLE.sub("", command)) is None


@dataclass(frozen=True)
class ToolAction:
    """A completed tool call identified by its name and canonical JSON arguments."""

    name: str
    arguments_json: str
    is_wait: bool


@dataclass(frozen=True)
class ToolBatch:
    """The ordered calls and exact result contents of one completed tool turn."""

    actions: tuple[ToolAction, ...]
    observations: tuple[str, ...]


class ToolStallWindow:
    """Check the tail of completed tool batches for identical cycles."""

    def __init__(self, copies: int):
        self.copies = copies
        self.batches: deque[ToolBatch] = deque(maxlen=MAX_TOOL_PERIOD * copies)

    def record(self, batch: ToolBatch | None) -> None:
        """Advance the window once the turn's transition is recorded."""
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
                not action.is_wait for batch in cycle for action in batch.actions
            ):
                return True
        return False
