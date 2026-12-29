# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
import numpy as np

from experiments.domain_phase_mix.exploratory.two_phase_many import (
    diagnose_starcoder_equilibrated_ordering_20261028 as subject,
)


def test_positive_affine_transform_preserves_logit_and_coefficient_sign():
    matrix = np.array([[-0.3, 5e-8, 2], [-0.5, 1e-8, 2], [-0.1, 8e-8, 2]])
    transformed, details = subject.equilibrate(matrix)
    amplitudes, intercept = np.array([0.7, 3e7, 0.2]), 1.1
    active = details["active_columns"]
    mapped = amplitudes[active] * np.asarray(details["spans"])
    constant = intercept + matrix.min(axis=0) @ amplitudes
    np.testing.assert_allclose(constant + transformed @ mapped, intercept + matrix @ amplitudes, rtol=2e-15)
    assert min(mapped) >= 0 and details["constant_columns"] == [2]


def test_weak_nonconstant_features_are_flagged_and_retained():
    matrix = np.array([[1.0, 0.0], [1.0 + 2e-15, 1.0]])
    transformed, details = subject.equilibrate(matrix)
    assert details["floating_resolution_columns"] == [0]
    assert transformed.shape == (2, 2)
    np.testing.assert_allclose(transformed, [[0, 0], [1, 1]])
