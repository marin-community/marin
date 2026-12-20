# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Text assembly: token counting, haystack excerpts, and budgeted stream building.

The generators build a conversation out of *units* (a user turn plus its reply).
A unit's token cost is measured once, so a 1M-token sample never re-tokenizes its
own haystack to decide when to stop. The finished conversation is then encoded
exactly once, which is what ``actual_tokens`` reports.

The tokenizer is injected: production uses the Marin tokenizer, tests use a
whitespace counter, and neither the generators nor the verifiers branch on which
one is present.
"""

from __future__ import annotations

import random
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from typing import Protocol

from transformers import AutoTokenizer

TURN_SEPARATOR = "\n\n"
CHARS_PER_TOKEN_ESTIMATE = 3.6


class TokenCounter(Protocol):
    """The slice of a tokenizer the generators need."""

    name: str

    def count(self, text: str) -> int:
        """Number of tokens in ``text`` with no special tokens added."""


class WhitespaceCounter:
    """A deterministic test double: one token per whitespace split."""

    name = "whitespace-test-counter"

    def count(self, text: str) -> int:
        return len(text.split())


class HFTokenCounter:
    """A Hugging Face fast tokenizer wrapped to count without special tokens."""

    def __init__(self, model_name: str):
        self._tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.name = model_name

    def count(self, text: str) -> int:
        return len(self._tokenizer.encode(text, add_special_tokens=False))

    def encode(self, text: str) -> list[int]:
        return self._tokenizer.encode(text, add_special_tokens=False)

    def decode(self, ids: Sequence[int]) -> str:
        return self._tokenizer.decode(list(ids), skip_special_tokens=True)

    def count_many(self, texts: Sequence[str]) -> list[int]:
        encoded = self._tokenizer(list(texts), add_special_tokens=False)
        return [len(ids) for ids in encoded["input_ids"]]

    def encode_many(self, texts: Sequence[str]) -> list[list[int]]:
        """Batch-encode, which the fast tokenizer parallelizes across CPU cores."""
        encoded = self._tokenizer(list(texts), add_special_tokens=False)
        return encoded["input_ids"]


@dataclass(frozen=True)
class Turn:
    """One chat turn. ``quotable`` is False for text the generator did not write."""

    role: str
    text: str
    quotable: bool = True
    tag: str = ""


@dataclass(frozen=True)
class Unit:
    """A user turn and its reply, costed as a single assembly step."""

    turns: tuple[Turn, ...]
    tokens: int


def flatten_turns(turns: Sequence[Turn]) -> str:
    """The flattened conversation text that char offsets refer to."""
    return TURN_SEPARATOR.join(turn.text for turn in turns)


class UnitFactory:
    """Costs units once and reuses the measurement."""

    def __init__(self, counter: TokenCounter):
        self.counter = counter
        self._separator_tokens = counter.count(TURN_SEPARATOR)

    def cost(self, turns: Sequence[Turn]) -> int:
        return sum(self.counter.count(turn.text) for turn in turns) + self._separator_tokens * len(turns)

    def make(self, turns: Sequence[Turn]) -> Unit:
        return Unit(turns=tuple(turns), tokens=self.cost(turns))


def target_bounds(target_tokens: int) -> tuple[int, int]:
    """The accepted rendered-length band for a requested target (7% each side)."""
    return int(target_tokens * 0.93), int(target_tokens * 1.07)


class StreamAssembler:
    """Fills a conversation to a token budget around a fixed set of placed units.

    ``slots`` is a list of units or ``None``; ``None`` slots are filled with
    filler units until the budget is reached, and any tail filler is dropped to
    stay inside the band. Needle slots are never dropped.
    """

    def __init__(self, factory: UnitFactory, target_tokens: int, slots: list[Unit | None]):
        if target_tokens <= 0:
            raise ValueError("target_tokens must be positive")
        self._factory = factory
        self.target_tokens = target_tokens
        self._low, self._high = target_bounds(target_tokens)
        # Fill just under the target, then trim: stopping at the low bound would
        # land every sample 5% short.
        self._fill_target = int(target_tokens * 0.995)
        self._slots = slots
        # Placed units are needles: they may never be trimmed, or the needle's
        # position band stops meaning anything.
        self._keep = frozenset(index for index, unit in enumerate(slots) if unit is not None)

    @property
    def slots(self) -> list[Unit | None]:
        return list(self._slots)

    def fill(self, filler: Callable[[int], Unit], *, max_units: int = 1_000_000) -> list[Unit]:
        """Fill empty slots and append filler until the budget is met."""
        units: list[Unit] = [unit if unit is not None else filler(i) for i, unit in enumerate(self._slots)]
        total = sum(unit.tokens for unit in units)
        index = len(units)
        guard = 0
        while total < self._fill_target:
            unit = filler(index + guard)
            units.append(unit)
            total += unit.tokens
            guard += 1
            if guard > max_units:
                raise RuntimeError(f"filler could not reach {self.target_tokens} tokens; stopped at {total}")
        # Trim filler from the end to get under the high bound; needles are kept.
        while total > self._high:
            index = len(units) - 1
            while index >= 0 and index in self._keep:
                index -= 1
            if index < 0:
                break
            total -= units.pop(index).tokens
            # Popping shifts every later index down by one, so the keep set has to move too.
            self._keep = frozenset(item - 1 if item > index else item for item in self._keep)
        return units


def iter_turns(units: Sequence[Unit]) -> Iterator[Turn]:
    for unit in units:
        yield from unit.turns


def mean_unit_tokens(factory: UnitFactory, sample_unit: Unit) -> int:
    """A conservative unit-size estimate used to pre-plan slot counts."""
    return max(sample_unit.tokens, 1)


def planned_slot_count(target_tokens: int, unit_tokens: int, *, max_slots: int = 200_000) -> int:
    """How many units fit in ``target_tokens`` at ``unit_tokens`` each."""
    return max(1, min(max_slots, target_tokens // max(unit_tokens, 1)))


def excerpt_chunks(text: str, *, target_tokens: int, counter: TokenCounter) -> list[str]:
    """Split ``text`` into paragraph-aligned excerpts of roughly ``target_tokens``.

    Nothing is cut inside a line: a chunk boundary is always a blank-line
    boundary, so no excerpt ends mid-sentence.
    """
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    if not paragraphs:
        return []
    chunks: list[str] = []
    current: list[str] = []
    current_tokens = 0
    for paragraph in paragraphs:
        paragraph_tokens = counter.count(paragraph)
        if current and current_tokens + paragraph_tokens > target_tokens:
            chunks.append("\n\n".join(current))
            current = []
            current_tokens = 0
        current.append(paragraph)
        current_tokens += paragraph_tokens
    if current:
        chunks.append("\n\n".join(current))
    return chunks


def pick_without_replacement(rng: random.Random, items: Sequence[object], count: int) -> list[object]:
    """``count`` distinct items, drawn in random order; short pools are allowed to cycle once."""
    pool = list(items)
    if count <= len(pool):
        return rng.sample(pool, count)
    picked = list(pool)
    rng.shuffle(picked)
    return picked


def shuffled(sequence: Sequence[object], rng: random.Random) -> list[object]:
    copy = list(sequence)
    rng.shuffle(copy)
    return copy
