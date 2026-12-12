# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Detect looping chain-of-thought in rendered SFT conversations.

Two deterministic screens from the SFT looping audit run on the reasoning of the final assistant turn:

- The prose screen counts restart phrases ("wait", "let me recheck", ...) and recheck verbs. A thought loops
  when it has at least 6 restarts or 7 rechecks (``recheck_density``) or repeats the same restart opening at
  least 3 times (``repeated_restart``).
- The answer-restatement screen finds the last ``\\boxed{...}`` answer of the visible reply in the thought. It
  fires when the answer first appears in the first half of the thought and recurs at least 5 more times.

The prose screen alone flags looping where there is no checkable answer. For math, the audit drops a row
only when both screens fire, which keeps legitimate verification. Results carry every signal, so they can
also select rows for a later model-judged pass.
"""

import re
import zlib
from collections import Counter
from dataclasses import dataclass, field
from enum import StrEnum

ASSISTANT_HEADER = "<|start_header_id|>assistant<|end_header_id|>"
USER_HEADER = "<|start_header_id|>user<|end_header_id|>"
TURN_HEADER = "<|start_header_id|>"
END_OF_TURN = "<|eot_id|>"
END_OF_TEXT = "<|end_of_text|>"
THOUGHT_MARKERS = (("<|start_think|>", "<|end_think|>"), ("<think>", "</think>"))
_CONTROL_TOKEN = re.compile(r"<\|[^\n<>]+\|>")

# Prose screen.
_RESTART = re.compile(
    r"(?im)(?:^|(?<=[.!?])\s+)(?:wait\b|hold on\b|let me (?:re[ -]?(?:check|think|consider|calculate|evaluate)|"
    r"try again)|(?:no|hmm|actually),\s+(?:let|that|this|wait))[^\n.!?]{0,180}"
)
_RECHECK = re.compile(
    r"(?i)\b(?:re[- ]?(?:read|check|verify|derive|calculate|compute|examin\w+|consider|visit)|"
    r"try (?:again|another time)|check (?:again|one more time)|maybe .*?maybe)\b"
)
_WORDS = re.compile(r"[^\W\d_]+", re.UNICODE)
_SENTENCE = re.compile(r"(?<![^\n.!?])[^\n.!?]{32,}[.!?]")
_DELIMITER = re.compile(r"(?:[^\w\s]|_){64,}")
_TAIL_BYTES = 6000
LOOPING_PROSE_SIGNALS = frozenset({"recheck_density", "repeated_restart"})

# Answer-restatement screen.
_ANSWER_NOISE = re.compile(r"\\(?:displaystyle|left|right|[,;:!]|quad|qquad)|\s+|\$")
MAX_FIRST_ANSWER_POSITION = 0.5
MIN_ANSWER_RESTATEMENTS = 5


class CotLoopingRule(StrEnum):
    """Which screens must fire for a row to count as looping."""

    PROSE = "prose"
    """The prose screen alone, for sources without a checkable final answer."""
    PROSE_AND_ANSWER_RESTATED = "prose_and_answer_restated"
    """Both screens, for math sources whose replies end in a boxed answer."""


@dataclass(frozen=True)
class AnswerRestatement:
    """Where the final boxed answer occurs in the thought, after removing spacing and math delimiters."""

    answer: str
    first_position: float | None
    """Offset of the first occurrence as a fraction of the thought length; ``None`` if absent."""
    restatements: int
    """Occurrences after the first."""

    @property
    def found_early_then_restated(self) -> bool:
        return (
            self.first_position is not None
            and self.first_position <= MAX_FIRST_ANSWER_POSITION
            and self.restatements >= MIN_ANSWER_RESTATEMENTS
        )


@dataclass(frozen=True)
class CotLoopingResult:
    """The decision for one rendered conversation and the evidence behind it."""

    looping: bool
    skipped_reason: str | None = None
    """Why the final turn was not screened, e.g. it has no reasoning. Skipped rows never count as looping."""
    prose_signals: dict[str, int] = field(default_factory=dict)
    answer: AnswerRestatement | None = None


@dataclass(frozen=True)
class FinalTurn:
    thought: str
    visible: str


def final_assistant_turn(text: str) -> FinalTurn | str:
    """Split the last assistant turn of a rendered conversation into reasoning and visible reply.

    Returns the reason as a string when the turn does not have the expected shape: a closed, non-empty
    thought directly after the assistant header, then a non-empty reply ending the conversation.
    """
    prior, header, last = text.rpartition(ASSISTANT_HEADER)
    if not header or USER_HEADER not in prior:
        return "missing_chat_turn"
    if TURN_HEADER in last:
        return "assistant_not_terminal"
    body = last.lstrip()
    markers = [(start, end) for start, end in THOUGHT_MARKERS if body.startswith(start)]
    if len(markers) != 1:
        return "missing_open_thought"
    start, end = markers[0]
    thought, closing, remaining = body[len(start) :].partition(end)
    if not closing or not thought.strip():
        return "unclosed_or_empty_thought"
    if any(marker in thought for pair in THOUGHT_MARKERS for marker in pair):
        return "nested_thought"
    visible, boundary, after = remaining.partition(END_OF_TURN)
    if not boundary or after.strip() not in ("", END_OF_TEXT) or not visible.strip():
        return "incomplete_final_turn"
    if any(marker in visible for pair in THOUGHT_MARKERS for marker in pair):
        return "unexpected_thought_marker"
    if _CONTROL_TOKEN.search(visible):
        return "unexpected_final_control"
    return FinalTurn(thought, visible)


def _periodic_suffix(data: bytes) -> bool:
    tail = data[-_TAIL_BYTES:]
    if len(tail) < 300 or len(zlib.compress(tail)) / len(tail) >= 0.28:
        return False
    # Tolerate a partial final period, as in generations cut off by a length limit.
    for period in range(2, min(400, len(tail) // 8) + 1):
        run = tail[-period * 8 :]
        if run == run[:period] * 8 and len(set(run)) >= 2:
            return True
    return False


def prose_signals(prose: str) -> dict[str, int]:
    """Return the repetition signals present in reasoning prose, with their counts.

    ``recheck_density`` and ``repeated_restart`` decide looping. The tail and sentence signals catch
    degenerate repetition and are reported for inspection.
    """
    signals: dict[str, int] = {}
    data = prose.encode()
    if _periodic_suffix(data):
        signals["periodic_tail"] = 1
    if len(data) >= 3000 and len(zlib.compress(data[-_TAIL_BYTES:])) / min(len(data), _TAIL_BYTES) < 0.2:
        signals["compressed_tail"] = 1
    if any(len(set(m[0].strip())) <= 4 and len(m[0].strip()) >= 64 for m in _DELIMITER.finditer(prose)):
        signals["delimiter_run"] = 1
    if len(prose) < 400:
        return signals
    restarts = _RESTART.findall(prose)
    openings = [" ".join(_WORDS.findall(item.lower())[:14]) for item in restarts]
    same = max(Counter(opening for opening in openings if len(opening.split()) >= 6).values(), default=0)
    if same >= 3:
        signals["repeated_restart"] = same
    rechecks = len(_RECHECK.findall(prose))
    if len(restarts) >= 6 or rechecks >= 7:
        signals["recheck_density"] = max(len(restarts), rechecks)
    if len(prose) >= 1200:
        counts = Counter(" ".join(m[0].lower().split()) for m in _SENTENCE.finditer(prose))
        most = max(counts.values(), default=0)
        if most >= 5:
            signals["repeated_sentence"] = most
    return signals


def last_boxed_answer(text: str) -> str | None:
    """Return the contents of the last ``\\boxed{...}``, or ``None`` if there is none or it is unbalanced."""
    start = text.rfind("\\boxed")
    if start < 0:
        return None
    brace = text.find("{", start)
    if brace < 0:
        return None
    depth = 0
    for index in range(brace, len(text)):
        depth += text[index] == "{"
        depth -= text[index] == "}"
        if depth == 0:
            return text[brace + 1 : index]
    return None


def _canonical_math(text: str) -> str:
    return _ANSWER_NOISE.sub("", text).replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")


def answer_restatement(thought: str, visible: str) -> AnswerRestatement | None:
    """Locate the visible reply's final boxed answer in the thought; ``None`` if the reply has no answer.

    Both texts lose all whitespace, ``$`` and LaTeX spacing commands before matching, and an occurrence must
    not touch a letter or digit. So "x = 42" and "$42$" count, but "is 42" does not, because it becomes
    "is42". The counts are therefore lower than a plain text search would give.
    """
    answer = last_boxed_answer(visible)
    if not answer:
        return None
    canonical_answer = _canonical_math(answer)
    if not canonical_answer:
        return AnswerRestatement(answer, None, 0)
    canonical_thought = _canonical_math(thought)
    pattern = re.compile(r"(?<![0-9A-Za-z])" + re.escape(canonical_answer) + r"(?![0-9A-Za-z])")
    hits = [match.start() for match in pattern.finditer(canonical_thought)]
    if not hits:
        return AnswerRestatement(answer, None, 0)
    return AnswerRestatement(answer, round(hits[0] / max(1, len(canonical_thought)), 3), len(hits) - 1)


def detect_cot_looping(text: str, rule: CotLoopingRule) -> CotLoopingResult:
    """Screen the final assistant turn of a rendered conversation for looping reasoning."""
    turn = final_assistant_turn(text)
    if isinstance(turn, str):
        return CotLoopingResult(looping=False, skipped_reason=turn)
    signals = prose_signals(turn.thought)
    prose_looping = not LOOPING_PROSE_SIGNALS.isdisjoint(signals)
    match rule:
        case CotLoopingRule.PROSE:
            return CotLoopingResult(looping=prose_looping, prose_signals=signals)
        case CotLoopingRule.PROSE_AND_ANSWER_RESTATED:
            answer = answer_restatement(turn.thought, turn.visible)
            looping = prose_looping and answer is not None and answer.found_early_then_restated
            return CotLoopingResult(looping=looping, prose_signals=signals, answer=answer)
