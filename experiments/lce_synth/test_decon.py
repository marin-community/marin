# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Decontamination tests: a leaked span is found, unrelated text is not."""

from __future__ import annotations

import numpy as np

from experiments.lce_synth.decon import NGRAM_SIZE, DeconChecker, hash_ngrams


def test_a_span_hidden_in_longer_text_is_detected() -> None:
    leaked = np.arange(5000, 5000 + 80, dtype=np.int32)
    haystack = np.concatenate([np.arange(0, 900, dtype=np.int32), leaked, np.arange(3000, 3600, dtype=np.int32)])
    checker = DeconChecker({"mrcr": hash_ngrams(leaked)})

    assert checker.check_ids(haystack)["mrcr"] > 0


def test_unrelated_tokens_have_no_hits() -> None:
    checker = DeconChecker({"ruler": hash_ngrams(np.arange(10_000, 10_400, dtype=np.int32))})

    assert checker.check_ids(np.arange(20_000, 20_400, dtype=np.int32)) == {"ruler": 0}


def test_sequences_shorter_than_the_gram_produce_no_hashes() -> None:
    assert hash_ngrams(np.arange(NGRAM_SIZE - 1, dtype=np.int32)).size == 0
    single = hash_ngrams(np.arange(NGRAM_SIZE, dtype=np.int32))
    assert single.size <= 1


def test_shifted_sequences_share_no_grams() -> None:
    left = hash_ngrams(np.arange(1000, dtype=np.int32))
    right = hash_ngrams(np.arange(1001, 1101, dtype=np.int32))

    assert not set(left.tolist()) & set(right.tolist())
