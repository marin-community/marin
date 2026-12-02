# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest

from levanter.data.text.number_corruption import DigitTokenTable, corrupt_numbers

# A toy Llama-3-style vocabulary: every 1-3 digit chunk, plus words, punctuation and a special token.
WORDS = ["<|special|>", "x", " =", " ", ",", ".", " the", "-"]
DIGITS = [str(d) for d in range(10)] + [f"{n:02d}" for n in range(100)] + [f"{n:03d}" for n in range(1000)]
VOCAB = WORDS + DIGITS
TABLE = DigitTokenTable.from_decoded(VOCAB)
ID = {text: i for i, text in enumerate(VOCAB)}


def encode(chunks: list[str]) -> np.ndarray:
    return np.array([ID[c] for c in chunks], dtype=np.int32)


def numbers(tokens: np.ndarray) -> list[str]:
    """Decode maximal digit runs back to digit strings."""
    out, current = [], ""
    for t in tokens:
        text = VOCAB[t]
        if TABLE.digit_length[t]:
            current += text
        elif current:
            out.append(current)
            current = ""
    return out + ([current] if current else [])


def test_corruption_changes_only_digits_and_keeps_number_lengths():
    tokens = encode(["<|special|>", "x", " =", " ", "123", "456", "7", ",", " the", " ", "3", ".", "141", "-", "12"])
    out = corrupt_numbers(tokens, TABLE, 1.0, np.random.default_rng(0))
    non_digit = TABLE.digit_length[tokens] == 0
    np.testing.assert_array_equal(out[non_digit], tokens[non_digit])
    np.testing.assert_array_equal(TABLE.digit_length[out], TABLE.digit_length[tokens])
    assert [len(n) for n in numbers(out)] == [len(n) for n in numbers(tokens)]


def test_probability_zero_is_identity():
    tokens = encode(["x", " =", " ", "123", "456", ",", " ", "9"])
    np.testing.assert_array_equal(corrupt_numbers(tokens, TABLE, 0.0, np.random.default_rng(0)), tokens)


@pytest.mark.parametrize("probability", [0.25, 0.5, 0.75])
def test_each_number_is_corrupted_whole_at_the_requested_rate(probability):
    # 4,000 six-digit numbers separated by commas; a corrupted number has both chunks redrawn.
    rng = np.random.default_rng(1)
    chunks = []
    for _ in range(4000):
        chunks += [f"{rng.integers(1000):03d}", f"{rng.integers(1000):03d}", ","]
    tokens = encode(chunks)
    out = corrupt_numbers(tokens, TABLE, probability, np.random.default_rng(2))
    before, after = numbers(tokens), numbers(out)
    changed = np.array([a != b for a, b in zip(before, after, strict=True)])
    assert abs(changed.mean() - probability) < 0.03
    # Both chunks of a number are corrupted together, and a corrupted chunk always changes.
    np.testing.assert_array_equal(out[0::3] != tokens[0::3], out[1::3] != tokens[1::3])


def test_single_digit_numbers_always_change_when_corrupted():
    tokens = encode(["7", ",", "0", ",", "5"] * 200)
    out = corrupt_numbers(tokens, TABLE, 1.0, np.random.default_rng(3))
    digits = TABLE.digit_length[tokens] > 0
    assert np.all(out[digits] != tokens[digits])
