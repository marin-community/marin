# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Behavior contracts for the SFT mixing summary computed from retained conversations."""

import pytest
from finestore.sft import OVER_32K_TOKENS, OVER_65K_TOKENS, SftMixingStats
from finestore.sft_mixing import ConversationMeasurement, SftMixingMeasurements, percentile
from pydantic import ValidationError


def measurement(token_length: int, *, supervised: int = 0, turns: int = 1, language: str = "eng"):
    return ConversationMeasurement(
        token_length=token_length, supervised_tokens=supervised, turns=turns, language_id=language
    )


def mixing_stats(rows: int, conversations) -> SftMixingStats:
    """Measure a population the way the registration audit does, one conversation at a time."""
    measurements = SftMixingMeasurements()
    for conversation in conversations:
        measurements.add(conversation)
    return measurements.stats(rows=rows)


def test_percentiles_are_nearest_rank_values_from_the_population():
    counts = {value: 1 for value in range(1, 11)}
    assert percentile(counts, 10, 50) == 5
    assert percentile(counts, 10, 90) == 9
    assert percentile(counts, 10, 99) == 10
    # Repeating a value moves the rank into that value rather than interpolating between values.
    assert percentile({4: 8, 40: 2}, 10, 50) == 4
    assert percentile({4: 8, 40: 2}, 10, 90) == 40


def test_percentile_refuses_a_population_it_does_not_cover():
    with pytest.raises(ValueError, match="Value counts cover 2 of 10"):
        percentile({5: 2}, 10, 90)
    with pytest.raises(ValueError, match="nonempty population"):
        percentile({}, 0, 50)
    with pytest.raises(ValueError, match=r"Percentile must lie in \(0, 100\]"):
        percentile({5: 1}, 1, 0)


def test_token_length_distribution_reports_the_long_context_shares_above_the_thresholds():
    """A conversation counts only when it is strictly longer than the threshold."""
    lengths = [1_000] * 6 + [OVER_32K_TOKENS, OVER_32K_TOKENS + 1, OVER_65K_TOKENS, OVER_65K_TOKENS + 1]
    stats = mixing_stats(10, [measurement(length) for length in lengths])
    assert stats.token_length_distribution.share_over_32k == pytest.approx(0.3)
    assert stats.token_length_distribution.share_over_65k == pytest.approx(0.1)


def test_mixing_summary_measures_the_retained_population():
    conversations = [
        measurement(10, supervised=4, turns=2, language="eng"),
        measurement(20, supervised=5, turns=4, language="eng"),
        measurement(40, supervised=10, turns=1, language="zho"),
        measurement(80, supervised=80, turns=1, language="zho"),
    ]
    stats = mixing_stats(9, conversations)
    assert (stats.rows, stats.conversations) == (9, 4)
    assert stats.turns_per_conversation.mean == pytest.approx(2.0)
    assert (stats.turns_per_conversation.p50, stats.turns_per_conversation.p90) == (1, 4)
    assert (stats.token_length_distribution.p50, stats.token_length_distribution.p90) == (20, 80)
    assert stats.token_length_distribution.p99 == 80
    assert stats.language_id_mix == {"eng": 0.5, "zho": 0.5}
    assert stats.supervised_token_share == pytest.approx(99 / 150)


def test_streamed_measurements_report_the_same_summary_as_the_whole_population():
    conversations = [measurement(10, supervised=1, turns=1), measurement(30, supervised=3, turns=5)]
    streamed = SftMixingMeasurements()
    for conversation in conversations:
        streamed.add(conversation)
    assert streamed.stats(rows=2) == mixing_stats(2, conversations)


def test_a_measurement_must_describe_a_conversation():
    with pytest.raises(ValueError, match="at least one token"):
        measurement(0)
    with pytest.raises(ValueError, match="Supervised tokens must lie within"):
        measurement(4, supervised=5)
    with pytest.raises(ValueError, match="negative turns"):
        measurement(4, turns=-1)
    with pytest.raises(ValueError, match="needs a language label"):
        measurement(4, language=" ")


def test_mixing_summary_refuses_an_empty_or_unmeasured_population():
    with pytest.raises(ValueError, match="at least one retained conversation"):
        mixing_stats(3, [])
    with pytest.raises(ValueError, match="at least one retained conversation"):
        SftMixingMeasurements().stats(rows=0)


def test_mixing_summary_keeps_its_population_and_shares_consistent():
    # A converter may produce several conversations from one source row, so the
    # retained conversation count is not bounded by the payload row count.
    stats = mixing_stats(1, [measurement(4), measurement(4)])
    assert (stats.rows, stats.conversations) == (1, 2)
    stats = mixing_stats(2, [measurement(4), measurement(4)])
    payload = stats.model_dump(mode="json")
    payload["language_id_mix"] = {"eng": 0.5, "zho": 0.25}
    with pytest.raises(ValidationError, match="shares must sum to one"):
        SftMixingStats.model_validate(payload)
    payload["language_id_mix"] = {}
    with pytest.raises(ValidationError, match="at least one language label"):
        SftMixingStats.model_validate(payload)
