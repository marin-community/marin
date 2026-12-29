# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Check mode-subset contractions and the exact native diagonal mapping."""

import numpy as np

from experiments.domain_phase_mix.exploratory.two_phase_many import diagnose_starcoder_minimal_modes_20261028 as subject


def test_selected_modes_match_zeroing_the_other_full_cone_coefficients():
    matrix = np.arange(60, dtype=float).reshape(5, 12) / 60
    coefficients = np.array([0.1, 0.7, 0.3, 0.2])
    subset = subject.mode_columns(matrix, (1, 4))
    full = np.zeros(12)
    full[[2, 3, 8, 9]] = coefficients
    np.testing.assert_allclose(subset @ coefficients, matrix @ full, atol=1e-15, rtol=0)


def test_diagonal_mode_coefficients_collapse_to_native_bucket_amplitudes():
    native = np.array([[-0.2, -0.9], [-0.8, -0.5]])
    tied_cone = np.tile(native, (1, 6))
    coefficients = np.array([[0.1, 0.7], [0.3, 0.2], [0.6, 0.1]])
    subset = subject.mode_columns(tied_cone, (0, 2, 5))
    np.testing.assert_allclose(subset @ coefficients.ravel(), native @ coefficients.sum(0), atol=1e-15, rtol=0)
