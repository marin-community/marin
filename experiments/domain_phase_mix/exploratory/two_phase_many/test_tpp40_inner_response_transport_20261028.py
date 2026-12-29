# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
import numpy as np

from experiments.domain_phase_mix.exploratory.two_phase_many import (
    diagnose_tpp40_inner_response_transport_20261028 as subject,
)


def test_training_normalization_transports_to_held_coordinates():
    train = np.array([[-0.2, -0.1, 0.03, 0.02], [-0.4, -0.3, 0.1, 0.3]])
    held = np.array([[-0.8, -0.5, 0.4, 0.7]])
    intercept, floor = 0.7, 0.6
    normalization = np.max(train @ subject.prior.AMPLITUDES)
    scale = np.exp(intercept + normalization)
    expected = floor + np.exp(intercept + held @ subject.prior.AMPLITUDES)
    np.testing.assert_allclose(subject.oracle_prediction(held, floor, scale, normalization), expected, rtol=2e-15)
    incorrect = subject.oracle_prediction(held, floor, scale, np.max(held @ subject.prior.AMPLITUDES))
    assert abs(incorrect[0] - expected[0]) > 0.1


def test_zero_scale_closure_avoids_overflowing_unused_exponential():
    matrix = np.full((2, 4), 1e6)
    with np.errstate(over="raise"):
        np.testing.assert_array_equal(subject.oracle_prediction(matrix, 0.7, 0, 0), [0.7, 0.7])
