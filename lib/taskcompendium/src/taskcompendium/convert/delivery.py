# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Move a source's file-delivery wording into the assistant reply and record the rewrite.

Many sources were written for a shell agent that writes its answer to a file. A conversation task
asks for the same answer in its reply instead; the rewrite is kept as a normalization change, so the
audit retains the source's original wording.
"""

from collections.abc import Sequence

from taskcompendium.models import TaskSpec, TextMessage
from taskcompendium.pipeline.models import NormalizationChange, NormalizedTask


def replace_phrases(text: str, phrases: Sequence[tuple[str, str]]) -> str:
    """Apply each ``(original, replacement)`` rewrite in order."""
    for original, replacement in phrases:
        text = text.replace(original, replacement)
    return text


def rewritten_task(
    task: TaskSpec, *, original: str, reason: str, changes: tuple[NormalizationChange, ...] = ()
) -> TaskSpec | NormalizedTask:
    """Preserve prior changes and append any substantive first-message rewrite.

    Return the bare task when there are no edits. Outer whitespace alone does not count.
    """
    prompt = task.context.events[0]
    assert isinstance(prompt, TextMessage)
    if prompt.content.strip() != original.strip():
        changes += (
            NormalizationChange(field="instruction", original=original, replacement=prompt.content, reason=reason),
        )
    return NormalizedTask(task, changes) if changes else task
