# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Decontamination tests: a leaked span is found, unrelated text is not."""

from __future__ import annotations

import numpy as np

from experiments.lce_synth.decon import NGRAM_SIZE, DeconChecker, build_manifest, hash_ngrams


def test_a_span_hidden_in_longer_text_is_detected() -> None:
    leaked = np.arange(5000, 5000 + 80, dtype=np.int32)
    haystack = np.concatenate([np.arange(0, 900, dtype=np.int32), leaked, np.arange(3000, 3600, dtype=np.int32)])
    checker = DeconChecker({"mrcr": (hash_ngrams(leaked), 64)})

    assert checker.check_ids(haystack)["mrcr"] > 0


def test_unrelated_tokens_have_no_hits() -> None:
    checker = DeconChecker({"ruler": (hash_ngrams(np.arange(10_000, 10_400, dtype=np.int32)), 64)})

    assert checker.check_ids(np.arange(20_000, 20_400, dtype=np.int32)) == {"ruler": 0}


def test_sequences_shorter_than_the_gram_produce_no_hashes() -> None:
    assert hash_ngrams(np.arange(NGRAM_SIZE - 1, dtype=np.int32)).size == 0
    single = hash_ngrams(np.arange(NGRAM_SIZE, dtype=np.int32))
    assert single.size <= 1


def test_shifted_sequences_share_no_grams() -> None:
    left = hash_ngrams(np.arange(1000, dtype=np.int32))
    right = hash_ngrams(np.arange(1001, 1101, dtype=np.int32))

    assert not set(left.tolist()) & set(right.tolist())


class _ByteCounter:
    """A tiny stand-in for the tokenizer: one token per byte, batched."""

    name = "byte-test-counter"

    def encode_many(self, texts):
        return [[byte + 1 for byte in text.encode()] for text in texts]


def test_a_written_manifest_round_trips_through_load(tmp_path) -> None:
    text = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron"
    meta = build_manifest(
        name="fake",
        revision="r1",
        texts=[text],
        output_prefix=str(tmp_path),
        counter=_ByteCounter(),
        sample_mod=1,
    )
    checker = DeconChecker.load(str(tmp_path), ["fake"])
    ids = np.asarray([byte + 1 for byte in text.encode()], dtype=np.int32)

    assert meta.sample_mod == 1
    assert checker.names == ["fake"]
    assert checker.check_ids(ids)["fake"] > 0
    assert checker.check_ids(np.asarray([1] * len(ids), dtype=np.int32)) == {"fake": 0}
