# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Eligibility filters that drop Terminal-Pivot v1 pivot points the v2 source cannot grade."""

import json
import re
from typing import TypedDict

from taskcompendium.models import ConversationEvent, TaskSpec, TextMessage
from taskcompendium.runtime.resources import resource_bytes

from experiments.post_training.task_curation.datasets.terminus_pivot import REFERENCE_PATH

TERMINAL_OUTPUT_PREFIX = "New Terminal Output:"
PROMPT_SUFFIX = re.compile(r"[#$]\s*$")
CONTINUATION_TOKENS = frozenset({">", '"', "'", "`", "|", "&&", "||", ")", "(", "\\"})


class ReferenceCommand(TypedDict, total=False):
    """One entry of the reference action's ``commands`` array in either harness shape."""

    keystrokes: str
    duration: float
    is_blocking: bool
    timeout_sec: float


class ReferenceAction(TypedDict, total=False):
    """The recorded teacher action, keyed as the Terminus-1 or the Terminus-2 action schema."""

    commands: list[ReferenceCommand]
    task_complete: bool
    is_task_complete: bool


def reference_action(task: TaskSpec) -> ReferenceAction:
    """The pinned teacher action stored as the oracle resource ``solution/reference.json``."""
    for resource in task.resources.oracle:
        if resource.path == REFERENCE_PATH:
            return json.loads(resource_bytes(resource).decode("utf-8"))
    raise ValueError(f"task {task.id} carries no {REFERENCE_PATH} oracle resource")


def reference_keystrokes(reference: ReferenceAction) -> str:
    """The concatenated reference keystrokes ("" when the action has none)."""
    return "".join(command.get("keystrokes", "") for command in reference.get("commands") or [])


def is_wait_reference(reference: ReferenceAction) -> bool:
    """No non-empty keystroke batch and no completion declaration => wait/empty pivot."""
    if reference_keystrokes(reference).strip():
        return False
    return not (reference.get("task_complete") or reference.get("is_task_complete"))


def prefix_declares_completion(events: tuple[ConversationEvent, ...]) -> bool:
    """Check for a completion declaration in an assistant turn."""
    for event in events:
        if not isinstance(event, TextMessage) or event.role != "assistant":
            continue
        content = event.content
        if '"task_complete": true' in content or "'task_complete': true" in content:
            return True
        if '"is_task_complete": true' in content:
            return True
    return False


def degenerate_final_state(events: tuple[ConversationEvent, ...]) -> bool:
    """Detect an unterminated final terminal state.

    Keep plain command echoes because interrupting a hung command can make progress.
    """
    output = next(
        (
            event.content
            for event in reversed(events)
            if isinstance(event, TextMessage)
            and event.role == "user"
            and event.content.startswith(TERMINAL_OUTPUT_PREFIX)
        ),
        None,
    )
    if output is None:
        return False
    lines = [line for line in output[len(TERMINAL_OUTPUT_PREFIX) :].split("\n") if line.strip()]
    if not lines:
        return False
    last = lines[-1]
    if PROMPT_SUFFIX.search(last):
        return False
    if last.strip() in CONTINUATION_TOKENS:
        return True
    if last.rstrip().endswith("\\"):
        return True
    for quote in ('"', "'"):
        if last.count(quote) % 2 == 1:
            return True
    return last.count("(") != last.count(")")


def drop_reason(task: TaskSpec) -> str | None:
    """The primary filter reason that drops this pivot, in evidence priority order."""
    if prefix_declares_completion(task.context.events):
        return "leak_prefix"
    if is_wait_reference(reference_action(task)):
        return "wait_reference"
    if degenerate_final_state(task.context.events):
        return "degenerate_final_state"
    return None
