# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Detect repeated batches of tool actions and observations."""

import json
import logging
import re
from collections import deque
from dataclasses import dataclass
from typing import Any

from taskcompendium.chat import assistant_message
from taskcompendium.models import AssistantToolCalls

logger = logging.getLogger(__name__)

MAX_TOOL_PERIOD = 8
SHELL_WAIT_COMMANDS = frozenset({"jobs", "ps", "sleep", "wait"})
_SHELL_SYNTAX = re.compile(r"[;&|<>`$()\\\n\r]")
_QUOTED_SHELL_VARIABLE = re.compile(r'(?<!\S)"\$(?:[A-Za-z_]\w*|\{[A-Za-z_]\w*\})"(?=\s|$)', re.ASCII)


def is_wait_command(command: str) -> bool:
    """Recognize a simple shell wait or process poll."""
    command = command.strip()
    if not command:
        return True
    if command.split(maxsplit=1)[0] not in SHELL_WAIT_COMMANDS:
        return False
    return _SHELL_SYNTAX.search(_QUOTED_SHELL_VARIABLE.sub("", command)) is None


@dataclass(frozen=True)
class ToolBatch:
    """The identity of an executed batch with its observations."""

    actions: tuple[tuple[str, str], ...]
    observations: tuple[str, ...]
    wait_only: bool


def chat_tool_batch(
    message: dict[str, Any],
    observations: tuple[dict[str, Any], ...],
    *,
    shell_arguments: dict[str, str],
) -> ToolBatch | None:
    """Match chat tool results to the calls that produced them."""
    if not message.get("tool_calls") or not observations:
        return None
    try:
        action = assistant_message(message)
    except (TypeError, ValueError) as error:
        # A malformed message breaks the chain of confirmed tool batches.
        logger.debug("Tool stall check skipped a malformed assistant message (%s)", type(error).__name__)
        return None
    if not isinstance(action, AssistantToolCalls):
        return None
    results = [observation for observation in observations if observation.get("role") == "tool"]
    if tuple(observation.get("tool_call_id") for observation in results) != tuple(call.call_id for call in action.calls):
        return None

    actions = []
    waits = []
    for call in action.calls:
        actions.append((call.name, json.dumps(call.arguments, sort_keys=True)))
        shell_argument = shell_arguments.get(call.name)
        command = (
            call.arguments.get(shell_argument)
            if shell_argument is not None and isinstance(call.arguments, dict)
            else None
        )
        waits.append(isinstance(command, str) and is_wait_command(command))

    # Call IDs are transport bookkeeping. Keep the exact content of all messages.
    contents = tuple(
        json.dumps({key: observation[key] for key in ("role", "name", "content") if key in observation}, sort_keys=True)
        for observation in observations
    )
    return ToolBatch(tuple(actions), contents, all(waits))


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

    def stalls_with(self, batch: ToolBatch | None) -> bool:
        """Check whether the pending batch closes a repeated cycle with an action beyond waiting."""
        if batch is None or len(self.batches) + 1 < self.copies:
            return False

        batches = [*self.batches, batch]
        for period in range(1, min(MAX_TOOL_PERIOD, len(batches) // self.copies) + 1):
            cycle = batches[-period:]
            if any(not batch.wait_only for batch in cycle) and batches[-period * self.copies :] == cycle * self.copies:
                return True
        return False
