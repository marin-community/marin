# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Check that measured preparation cannot feed held or tied outcomes to fitting."""

import numpy as np
import pytest

from experiments.domain_phase_mix.exploratory.two_phase_many import (
    run_parallel_retention_starcoder_smoke_20261028 as smoke,
)


def test_held_and_tied_outcome_poisoning_leaves_training_response_unchanged():
    outcomes = np.array([0.81, 1.2, 0.97, 1.1, 0.78, 0.99])
    train = np.array([4, 0, 2])
    tied = np.array([False, True, False, False, False, True])
    expected = smoke.training_values(outcomes, train, tied)
    poisoned = outcomes.copy()
    poisoned[[1, 3, 5]] = [np.nan, np.inf, -1e10]
    np.testing.assert_array_equal(smoke.training_values(poisoned, train, tied), expected)
    np.testing.assert_array_equal(expected, [0.78, 0.81, 0.97])


def test_tied_row_cannot_be_promoted_to_training_by_changing_the_index_list():
    outcomes = np.array([0.8, 0.7, 0.9])
    with pytest.raises(ValueError, match="Tied outcomes"):
        smoke.training_values(outcomes, np.array([0, 1]), np.array([False, True, False]))
