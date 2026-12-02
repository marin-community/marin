# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Route Grug output between reasoning and content as text arrives, with every think span as reasoning.

``grug_multi_think.py`` loads this file by path inside vLLM processes; it does not import vLLM.
"""

from enum import Enum, auto


class _Mode(Enum):
    # No marker seen yet: reasoning if an end marker closes it, else content.
    UNMARKED = auto()
    REASONING = auto()
    CONTENT = auto()
    # Everything left is content, markers included.
    RAW = auto()


def partial_marker_length(text: str, marker: str) -> int:
    """Length of the longest proper prefix of ``marker`` that ends ``text``."""
    for length in range(min(len(marker) - 1, len(text)), 0, -1):
        if text.endswith(marker[:length]):
            return length
    return 0


class ThinkSpanScanner:
    """Route Grug output between reasoning and content as text arrives.

    Every ``start...end`` think span is reasoning and a stray end marker is dropped. Text before any marker is
    reasoning when ``unmarked_is_reasoning`` and an end marker closes it. With ``tool_call_start``, routing stops
    at the first tool call: ``tool_call_text`` holds the text from that marker to the end of the text that
    revealed it. Each ``feed`` takes the whole text so far and returns only the newly routed reasoning and
    content, so total work is linear.
    """

    def __init__(self, *, start: str, end: str, unmarked_is_reasoning: bool, tool_call_start: str | None):
        self._start = start
        self._end = end
        self._markers = (start, end) + ((tool_call_start,) if tool_call_start else ())
        self._tool_call_start = tool_call_start
        self._mode = _Mode.UNMARKED if unmarked_is_reasoning else _Mode.CONTENT
        # Text before ``_pos`` is routed; no marker starts before ``_scan``.
        self._pos = 0
        self._scan = 0
        # Text from the first tool call onward, once one appears.
        self.tool_call_text: str | None = None

    def feed(self, text: str, *, final: bool, raw_after_end: bool) -> tuple[str, str]:
        """Route the unrouted end of ``text`` as ``(reasoning, content)``; hold a partial marker unless ``final``.

        With ``raw_after_end``, text after the first end marker is content.
        """
        reasoning: list[str] = []
        content: list[str] = []
        while self._mode is not _Mode.RAW and self.tool_call_text is None:
            found = self._next_marker(text)
            if found is None:
                break
            index, marker = found
            to_reasoning = self._mode is _Mode.REASONING or (self._mode is _Mode.UNMARKED and marker == self._end)
            (reasoning if to_reasoning else content).append(text[self._pos : index])
            self._pos = self._scan = index + len(marker)
            if marker == self._tool_call_start:
                self.tool_call_text = text[index:]
                self._pos = len(text)
            elif marker == self._start:
                self._mode = _Mode.REASONING
            else:
                self._mode = _Mode.RAW if raw_after_end else _Mode.CONTENT
        if self.tool_call_text is not None:
            return "".join(reasoning), "".join(content)
        tail_end = len(text)
        if not final and self._mode is not _Mode.RAW:
            longest = max(len(marker) for marker in self._markers)
            window = text[max(self._pos, len(text) - longest) :]
            tail_end -= max(partial_marker_length(window, marker) for marker in self._markers)
            self._scan = max(self._scan, tail_end)
        if self._mode is _Mode.REASONING:
            reasoning.append(text[self._pos : tail_end])
            self._pos = tail_end
        elif self._mode is not _Mode.UNMARKED or final:
            content.append(text[self._pos : tail_end])
            self._pos = tail_end
        return "".join(reasoning), "".join(content)

    def _next_marker(self, text: str) -> tuple[int, str] | None:
        hits = [(i, m) for m in self._markers if (i := text.find(m, self._scan)) >= 0]
        return min(hits) if hits else None
