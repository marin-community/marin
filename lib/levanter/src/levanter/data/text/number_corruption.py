# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Corrupt numbers in training sequences at the token level, for controlled data-corruption experiments.

A number is a maximal run of pure-digit tokens (Llama-3-style tokenizers split digit strings into chunks
of one to three digits, with no attached space). Each number is corrupted with probability ``probability``
by replacing every chunk with a uniformly random different chunk of the same digit length, so the corrupted
number keeps its length and always changes value. Non-digit tokens, including special and chat-template tokens, are never changed. The
draw for each example is seeded by ``(seed, example index)``, so a resumed run sees the same corruption.
"""

import dataclasses
from collections.abc import Sequence
from dataclasses import dataclass

import jax.numpy as jnp
import numpy as np

from levanter.data.dataset import AsyncDataset
from levanter.data.text.examples import GrugLmExample

MAX_DIGIT_CHUNK = 3


@dataclass(frozen=True)
class NumberCorruptionConfig:
    probability: float
    """Probability that each number (maximal run of digit tokens) is replaced."""
    components: tuple[str, ...]
    """Training components whose sequences are corrupted; other components are left intact."""
    seed: int = 0

    def __post_init__(self):
        if not 0.0 <= self.probability <= 1.0:
            raise ValueError(f"probability must be in [0, 1], got {self.probability}")
        if not self.components:
            raise ValueError("components must name at least one training component")


@dataclass(frozen=True)
class DigitTokenTable:
    digit_length: np.ndarray
    """Per token id, the number of digits it spells (0 for any token that is not purely ASCII digits)."""
    by_length: tuple[np.ndarray, ...]
    """Token ids spelling exactly ``k`` digits, at index ``k - 1``."""
    rank: np.ndarray
    """Per digit token id, its position in ``by_length``; 0 for other tokens."""

    @staticmethod
    def from_decoded(vocab: Sequence[str]) -> "DigitTokenTable":
        lengths = np.zeros(len(vocab), dtype=np.int8)
        for token_id, text in enumerate(vocab):
            if text.isascii() and text.isdigit() and len(text) <= MAX_DIGIT_CHUNK:
                lengths[token_id] = len(text)
        by_length = tuple(np.flatnonzero(lengths == k) for k in range(1, MAX_DIGIT_CHUNK + 1))
        if any(len(ids) < 2 for ids in by_length):
            raise ValueError("tokenizer lacks a digit chunk length; number corruption assumes 1-3 digit chunks")
        rank = np.zeros(len(vocab), dtype=np.int64)
        for ids in by_length:
            rank[ids] = np.arange(len(ids))
        return DigitTokenTable(lengths, by_length, rank)


def corrupt_numbers(tokens: np.ndarray, table: DigitTokenTable, probability: float, rng: np.random.Generator) -> np.ndarray:
    """Return a copy of ``tokens`` with each number replaced, independently, with probability ``probability``."""
    lengths = table.digit_length[tokens]
    is_digit = lengths > 0
    starts = is_digit & ~np.concatenate([[False], is_digit[:-1]])
    run_index = np.cumsum(starts) - 1
    hit = rng.random(int(starts.sum())) < probability
    selected = is_digit & hit[np.where(is_digit, run_index, 0)] if hit.size else np.zeros_like(is_digit)
    out = tokens.copy()
    for k, choices in enumerate(table.by_length, start=1):
        positions = selected & (lengths == k)
        # A uniform draw over the other chunks of this length, so every corrupted chunk changes.
        offsets = rng.integers(1, len(choices), size=int(positions.sum()))
        out[positions] = choices[(table.rank[tokens[positions]] + offsets) % len(choices)]
    return out


class NumberCorruptedDataset(AsyncDataset[GrugLmExample]):
    """Wrap a dataset of examples, corrupting the numbers in each example's tokens."""

    def __init__(self, dataset: AsyncDataset[GrugLmExample], table: DigitTokenTable, probability: float, seed: int):
        super().__init__()
        self.dataset = dataset
        self.table = table
        self.probability = probability
        self.seed = seed

    async def async_len(self) -> int:
        return await self.dataset.async_len()

    def is_finite(self) -> bool:
        return self.dataset.is_finite()

    def first_readable_index(self) -> int:
        return self.dataset.first_readable_index()

    def _corrupt(self, index: int, example: GrugLmExample) -> GrugLmExample:
        rng = np.random.default_rng([self.seed, index])
        tokens = corrupt_numbers(np.asarray(example.tokens), self.table, self.probability, rng)
        return dataclasses.replace(example, tokens=jnp.asarray(tokens, dtype=example.tokens.dtype))

    async def get_batch(self, indices: Sequence[int]) -> Sequence[GrugLmExample]:
        items = await self.dataset.get_batch(indices)
        return [self._corrupt(i, item) for i, item in zip(indices, items, strict=True)]
