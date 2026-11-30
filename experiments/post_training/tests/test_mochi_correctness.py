# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import math

import numpy as np
import pytest

from experiments.post_training.mochi_correctness import (
    ROUTED_EXPERTS_PER_TOKEN,
    ROUTED_LAYERS,
    logprob_noise_bounds,
    score_difference,
)

ROUTES = [list(range(ROUTED_EXPERTS_PER_TOKEN))] * ROUTED_LAYERS
MAX_AND_MEAN = ("max_absolute_logprob_error", "mean_absolute_logprob_error")


def scores(logprobs: dict[str, float]) -> dict[str, dict]:
    return {
        identity: {"logprob": logprob, "top1": 7, "top1_logprob": logprob, "routes": ROUTES}
        for identity, logprob in logprobs.items()
    }


def test_logprob_noise_bounds_take_the_largest_repeat_difference_per_key():
    reference = scores({"a@0": -1.0, "a@1": -2.0, "b@0": -0.5})
    repeats = [
        scores({"a@0": -1.0, "a@1": -2.125, "b@0": -0.5}),  # |delta| 0, 1/8, 0: max 1/8, mean 1/24
        scores({"a@0": -1.5, "a@1": -2.0, "b@0": -0.5}),  # |delta| 1/2, 0, 0: max 1/2, mean 1/6
        scores({"a@0": -1.25, "a@1": -1.75, "b@0": -0.25}),  # |delta| 1/4 each: max 1/4, mean 1/4
    ]
    differences = [score_difference(reference, repeat) for repeat in repeats]

    # Three repeats allow a false-failure rate of 2/(3 + 1) for two bounds.
    bounds = logprob_noise_bounds(differences, MAX_AND_MEAN, 0.5)

    # The max bound comes from the second repeat and the mean bound from the third.
    assert bounds == {"max_absolute_logprob_error": 0.5, "mean_absolute_logprob_error": 0.25}


@pytest.mark.parametrize(
    ("keys", "repeats", "expected"),
    [
        (("max_absolute_logprob_error",), 19, {"max_absolute_logprob_error": 19 / 64}),
        (MAX_AND_MEAN, 39, {"max_absolute_logprob_error": 39 / 64, "mean_absolute_logprob_error": 39 / 256}),
    ],
)
def test_logprob_noise_bounds_split_five_percent_false_failures_across_bounds(keys, repeats, expected):
    differences = [
        {"max_absolute_logprob_error": index / 64, "mean_absolute_logprob_error": index / 256}
        for index in range(1, repeats + 1)
    ]

    # len(keys)/repeats > 0.05 = len(keys)/(repeats + 1).
    with pytest.raises(ValueError):
        logprob_noise_bounds(differences[:-1], keys, 0.05)
    assert logprob_noise_bounds(differences, keys, 0.05) == expected


@pytest.mark.parametrize(("repeats", "false_failure_rate"), [(4, 0.4), (19, 0.1)])
def test_logprob_noise_bounds_fail_a_fresh_exchangeable_repeat_once_in_k_plus_one(repeats, false_failure_rate):
    trials, prefixes = 4000, 32
    rng = np.random.default_rng(12267)
    # An exponential bulk with rare large jumps, as when a near-tied expert route flips.
    errors = rng.exponential(0.015, size=(trials, repeats + 1, prefixes))
    flips = rng.random(errors.shape) < 0.01
    errors[flips] = np.exp(rng.uniform(math.log(0.05), math.log(1.0), size=int(flips.sum())))
    panel_statistics = {
        "max_absolute_logprob_error": errors.max(axis=2),
        "mean_absolute_logprob_error": errors.mean(axis=2),
    }
    exceeded = dict.fromkeys(panel_statistics, 0)
    for trial in range(trials):
        differences = [
            {key: float(values[trial, repeat]) for key, values in panel_statistics.items()} for repeat in range(repeats)
        ]
        bounds = logprob_noise_bounds(differences, MAX_AND_MEAN, false_failure_rate)
        for key, values in panel_statistics.items():
            exceeded[key] += bool(values[trial, repeats] > bounds[key])

    expected = 1 / (repeats + 1)
    # Four binomial standard errors; the second-largest repeat would fail 2/(K + 1) and lie far outside.
    tolerance = 4 * math.sqrt(expected * (1 - expected) / trials)
    for count in exceeded.values():
        assert abs(count / trials - expected) <= tolerance
