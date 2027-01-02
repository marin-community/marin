# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Classify reasoning-span markup in completed assistant text.

A reply may hold one reasoning span before its answer, in any of the delimiter syntaxes below. When
the chat template opens a span in the prompt, a reply's first closing marker may close it without an
opening marker; otherwise that closing marker is stray.
"""

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import NamedTuple

from verifyit.compat import StrEnum

REASONING_DELIMITERS = (
    ("<think>", "</think>"),
    ("<thinking>", "</thinking>"),
    ("<|start_think|>", "<|end_think|>"),
)
EOT_MARKER = "<|eot_id|>"
"""The end-of-turn marker a completed reply may carry after its answer."""
TURN_END_MARKERS = frozenset({EOT_MARKER, "<|im_end|>"})


def answer_text(text: str, *, strip: bool = True, unfinished_error: str | None = None) -> str:
    """A reply with its reasoning spans removed.

    Closed spans are removed wherever they appear, so text around an inline span is preserved. Text
    before the last closing delimiter is dropped, because a chat template may open the span in the
    prompt. A reply that still holds an opening delimiter after that point has no final answer and
    becomes empty; ``unfinished_error`` raises that message instead when the caller treats unfinished
    reasoning as a grading fault. A trailing :data:`EOT_MARKER` is always removed. With ``strip``,
    outer whitespace around the result is removed too; modes that assign meaning to whitespace pass
    ``strip=False``.
    """
    for opening, closing in REASONING_DELIMITERS:
        text = re.sub(re.escape(opening) + ".*?" + re.escape(closing), "", text, flags=re.DOTALL)
    last_closing = max(
        (text.rfind(closing) + len(closing) for _, closing in REASONING_DELIMITERS if closing in text), default=0
    )
    text = text[last_closing:]
    if any(opening in text for opening, _ in REASONING_DELIMITERS):
        if unfinished_error is not None:
            raise RuntimeError(unfinished_error)
        return ""
    if strip:
        text = text.strip()
        text = text.removesuffix(EOT_MARKER)
        return text.strip()
    return _without_trailing_eot(text)


def _without_trailing_eot(text: str) -> str:
    """Remove a trailing end-of-turn marker while keeping the whitespace that follows it."""
    body = text.rstrip()
    if not body.endswith(EOT_MARKER):
        return text
    return body[: -len(EOT_MARKER)] + text[len(body) :]


_TRUNCATED_STOP_REASONS = frozenset({"length", "repetition"})
COMPLETED_STOP_REASON = "stop"


def reasoning_closer_from_prompt(text: str) -> str | None:
    """Return the closer for a reasoning span opened at the prompt's end."""
    return next((close for opening, close in REASONING_DELIMITERS if text.rstrip().endswith(opening)), None)


def span_cut_short(stop_reason: str) -> bool:
    """Whether the stop reason cuts the reply short, excusing a span left open at the end."""
    return stop_reason in _TRUNCATED_STOP_REASONS


_CLOSING_MARKER = dict(REASONING_DELIMITERS)
_REASONING_MARKER = re.compile("|".join(re.escape(marker) for pair in REASONING_DELIMITERS for marker in pair))


class ReasoningViolation(StrEnum):
    """A malformed reasoning span in one model reply."""

    UNCLOSED = "unclosed"
    SECOND_SPAN = "second_span"
    STRAY_END = "stray_end"


@dataclass(frozen=True)
class ReasoningReply:
    """A sampled reply's text, reasoning markers retained, and the reason its generation stopped."""

    text: str
    stop_reason: str


class ReasoningSpanError(NamedTuple):
    violation: ReasoningViolation
    marker_index: int | None
    """Position of the second opening or stray closing marker; ``None`` for a span left open."""


def first_reasoning_violation(
    markers: Sequence[str], stop_reason: str, *, prompt_opens_span: bool
) -> ReasoningSpanError | None:
    """Find the first malformed marker among a reply's reasoning markers, in order.

    A closing marker must match the opening marker of its span. Length and repetition cutoffs excuse an open span.
    ``prompt_opens_span`` says whether the prompt ends inside a span, which only a leading closing
    marker may close.
    """
    if markers and markers[0] not in _CLOSING_MARKER and not prompt_opens_span:
        return ReasoningSpanError(ReasoningViolation.STRAY_END, 0)
    expected_close = _CLOSING_MARKER.get(markers[0]) if markers else None
    for index, marker in enumerate(markers[1:], start=1):
        if marker == expected_close:
            expected_close = None
        elif marker in _CLOSING_MARKER:
            return ReasoningSpanError(ReasoningViolation.SECOND_SPAN, index)
        else:
            return ReasoningSpanError(ReasoningViolation.STRAY_END, index)
    if expected_close is not None and not span_cut_short(stop_reason):
        return ReasoningSpanError(ReasoningViolation.UNCLOSED, None)
    return None


def reasoning_span_violation(text: str, stop_reason: str, *, prompt_opens_span: bool) -> ReasoningViolation | None:
    """Name the malformed reasoning span in a reply decoded with its special tokens."""
    error = first_reasoning_violation(_REASONING_MARKER.findall(text), stop_reason, prompt_opens_span=prompt_opens_span)
    return None if error is None else error.violation
