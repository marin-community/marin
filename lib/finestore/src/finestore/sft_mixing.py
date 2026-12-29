# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Measure an SFT source's mixing shape from its retained conversations.

Mixing policy (what a mixture does with a source) reads one summary of what the
source contains: how many conversations it holds, how many reply turns they carry,
how long they are, which languages they are in, and how much of each conversation
is supervised. This module derives that summary from per-conversation measurements
and nothing else, so the same numbers are reproducible from a re-run audit and the
receipt carries them without the reader re-reading the dataset.

Percentiles are the nearest-rank definition over the measured population, so a
value is always one the population actually contains. Shares count conversations,
not tokens, and ``share_over_32k`` counts strictly more than 32,768 tokens.
"""

from collections import Counter
from dataclasses import dataclass, field

from finestore.sft import (
    OVER_32K_TOKENS,
    OVER_65K_TOKENS,
    SftMixingStats,
    TokenLengthDistribution,
    TurnStatistics,
)


@dataclass(frozen=True)
class ConversationMeasurement:
    """One retained conversation: its tokens, its supervised tokens, its turns and its language."""

    token_length: int
    supervised_tokens: int
    turns: int
    language_id: str

    def __post_init__(self) -> None:
        if self.token_length <= 0:
            raise ValueError("A measured conversation carries at least one token")
        if not 0 <= self.supervised_tokens <= self.token_length:
            raise ValueError("Supervised tokens must lie within the conversation's tokens")
        if self.turns < 0:
            raise ValueError("A measured conversation cannot have negative turns")
        if not self.language_id.strip():
            raise ValueError("A measured conversation needs a language label")


def percentile(counts: Counter[int], total: int, target: int) -> int:
    """The nearest-rank ``target`` percentile of a population held as value counts."""
    if total <= 0:
        raise ValueError("A percentile needs a nonempty population")
    if not 0 < target <= 100:
        raise ValueError(f"Percentile must lie in (0, 100]: {target}")
    rank = (target * total + 99) // 100
    seen = 0
    for value in sorted(counts):
        seen += counts[value]
        if seen >= rank:
            return value
    raise ValueError(f"Value counts cover {seen} of {total} measured conversations")


def _shares(counts: Counter[str], total: int) -> dict[str, float]:
    return {label: count / total for label, count in sorted(counts.items())}


@dataclass
class SftMixingMeasurements:
    """A streaming mixing measurement that counts distinct values instead of keeping every row."""

    token_lengths: Counter[int] = field(default_factory=Counter)
    turns: Counter[int] = field(default_factory=Counter)
    languages: Counter[str] = field(default_factory=Counter)
    conversations: int = 0
    total_tokens: int = 0
    supervised_tokens: int = 0
    total_turns: int = 0

    def add(self, conversation: ConversationMeasurement) -> None:
        self.token_lengths[conversation.token_length] += 1
        self.turns[conversation.turns] += 1
        self.languages[conversation.language_id] += 1
        self.conversations += 1
        self.total_tokens += conversation.token_length
        self.supervised_tokens += conversation.supervised_tokens
        self.total_turns += conversation.turns

    def stats(self, rows: int) -> SftMixingStats:
        """Return the mixing summary, describing the retained conversations over ``rows`` payload rows."""
        if self.conversations == 0:
            raise ValueError("SFT mixing requires at least one retained conversation")
        return SftMixingStats(
            rows=rows,
            conversations=self.conversations,
            turns_per_conversation=TurnStatistics(
                mean=self.total_turns / self.conversations,
                p50=percentile(self.turns, self.conversations, 50),
                p90=percentile(self.turns, self.conversations, 90),
            ),
            token_length_distribution=TokenLengthDistribution(
                p50=percentile(self.token_lengths, self.conversations, 50),
                p90=percentile(self.token_lengths, self.conversations, 90),
                p99=percentile(self.token_lengths, self.conversations, 99),
                share_over_32k=self._share_longer_than(OVER_32K_TOKENS),
                share_over_65k=self._share_longer_than(OVER_65K_TOKENS),
            ),
            language_id_mix=_shares(self.languages, self.conversations),
            supervised_token_share=self.supervised_tokens / self.total_tokens,
        )

    def _share_longer_than(self, tokens: int) -> float:
        longer = sum(count for length, count in self.token_lengths.items() if length > tokens)
        return longer / self.conversations
