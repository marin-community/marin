# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Behavior tests for the widened loop-detector family in ``rolloutengine.repetition``."""

import pytest

from rolloutengine.repetition import (
    find_periodic_run,
    final_trainable_tail,
    has_periodic_cycle,
    near_duplicate_chain,
    ngram_degeneration_ratio,
)


def _repeated(phrase, count):
    return " ".join([phrase] * count)


class TestNearDuplicateChain:
    def test_fires_on_three_similar_retries(self):
        identities = [
            "terminus\x1ecat /app/config.yaml",
            "terminus\x1ecat /app/config.yaml ",
            "terminus\x1ecat  /app/config.yaml",
            "terminus\x1ewrite new plan text",
        ]
        assert near_duplicate_chain(identities, window=8, chain=3, threshold=0.8)

    def test_no_fire_on_two_similar(self):
        identities = [
            "terminus\x1erun tests once with verbose output",
            "terminus\x1erun tests once again differently",
            "terminus\x1edeploy the artifact to production",
        ]
        assert not near_duplicate_chain(identities, window=8, chain=3, threshold=0.8)

    def test_no_fire_on_distinct_actions(self):
        verbs = ["install the package", "restart the daemon", "delete the cache", "fetch the logs", "write the report", "email the team"]
        identities = [f"terminus\x1e{verb}" for verb in verbs]
        assert not near_duplicate_chain(identities, window=8, chain=3, threshold=0.8)

    def test_window_limits_the_scan(self):
        similar = ["cat /app/config.yaml", "cat /app/config.yaml ", "cat  /app/config.yaml"]
        assert near_duplicate_chain(similar + ["install packages", "restart services"], window=8, chain=3, threshold=0.8)
        older = similar + [
            "install packages",
            "restart services",
            "fetch remote logs",
            "write the report",
            "email the team",
            "clean the cache",
            "rotate the keys",
        ]
        assert not near_duplicate_chain(older, window=8, chain=3, threshold=0.8)

    def test_too_few_turns_never_fires(self):
        assert not near_duplicate_chain(["same", "same"], chain=3)


class TestPeriodicCycle:
    def test_fires_on_abab(self):
        a = "read the config file again"
        b = "restart the service now"
        assert has_periodic_cycle([a, b, a, b])

    def test_no_fire_on_straight_repetition(self):
        action = "read the config file again"
        assert not has_periodic_cycle([action, action, action, action])

    def test_no_fire_below_span(self):
        assert not has_periodic_cycle(["a", "b", "a"])


class TestPeriodicRun:
    def test_fires_on_truncated_tail_loop(self):
        # A verbatim loop cut mid-period by a timeout: the end-anchored detector misses it.
        tokens = [7, 8, 9] * 40 + [7, 8]
        assert find_periodic_run(tokens, max_period_tokens=16, minimum_occurrences=4)

    def test_fires_on_exact_period(self):
        tokens = [5, 6] * 12
        assert find_periodic_run(tokens, max_period_tokens=16, minimum_occurrences=4)

    def test_no_fire_on_varied_text(self):
        tokens = list(range(200))
        assert not find_periodic_run(tokens, max_period_tokens=16, minimum_occurrences=4)

    def test_too_short_never_fires(self):
        assert not find_periodic_run([1, 1, 1], max_period_tokens=8, minimum_occurrences=4)

    def test_matches_end_anchored_detector_on_full_periods(self):
        from rolloutengine.repetition import detect_tail_loop

        tokens = [11, 12, 13] * 9
        assert find_periodic_run(tokens, max_period_tokens=64, minimum_occurrences=4)
        assert detect_tail_loop(tokens, [1] * len(tokens), max_period_tokens=64, tail_tokens=256, minimum_occurrences=4)


class TestNgramDegeneration:
    def test_low_ratio_for_repetition(self):
        tokens = ([1, 2, 3, 4, 5, 6, 7, 8] * 20)[:160]
        ratio = ngram_degeneration_ratio(tokens, [1] * len(tokens), n=8, min_tokens=64)
        assert ratio is not None and ratio < 0.2

    def test_high_ratio_for_varied_text(self):
        tokens = list(range(200))
        ratio = ngram_degeneration_ratio(tokens, [1] * len(tokens), n=8, min_tokens=64)
        assert ratio == 1.0

    def test_none_below_min_tokens(self):
        assert ngram_degeneration_ratio([1, 2, 3], [1, 1, 1], n=8, min_tokens=64) is None


class TestFinalTrainableTail:
    def test_returns_last_active_segment(self):
        ids = [1, 2, 3, 4, 5, 6]
        mask = [0, 0, 1, 1, 1, 1]
        assert final_trainable_tail(ids, mask, 3) == [4, 5, 6]

    def test_empty_without_active_tokens(self):
        assert final_trainable_tail([1, 2], [0, 0], 4) == []

    @pytest.mark.parametrize("period", [1, 2, 5])
    def test_periodic_run_agrees_with_tail_loop_end_anchor(self, period):
        """Both detectors see a loop that survives to the end; only the run sees truncated ones."""
        tokens = [4, 5, 6] * 8
        mask = [1] * len(tokens)
        assert find_periodic_run(tokens, max_period_tokens=512, minimum_occurrences=4)
        from rolloutengine.repetition import detect_tail_loop

        assert detect_tail_loop(tokens, mask, max_period_tokens=512, tail_tokens=4096, minimum_occurrences=4)
