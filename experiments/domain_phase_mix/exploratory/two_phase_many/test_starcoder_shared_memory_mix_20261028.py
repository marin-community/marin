# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Verify the smaller feature families map into the original mode cone."""

import numpy as np

from experiments.domain_phase_mix.exploratory.two_phase_many import diagnose_starcoder_shared_memory_mix_20261028 as mix


def test_shared_and_assigned_readouts_have_the_claimed_original_coefficients():
    raw = np.random.default_rng(93).normal(size=(23, 12))
    amplitude = np.array([0.3, 1.7])
    for share in mix.SHARES:
        coefficients = np.zeros(12)
        coefficients[2:4] = share * amplitude
        coefficients[8:10] = (1 - share) * amplitude
        np.testing.assert_allclose(
            mix.shared_features(raw, 1, 4, share) @ amplitude, raw @ coefficients, rtol=1e-14, atol=1e-14
        )
    coefficients = np.zeros(12)
    coefficients[2], coefficients[9] = amplitude
    np.testing.assert_allclose(mix.assigned_features(raw, 1, 4) @ amplitude, raw @ coefficients, rtol=1e-14, atol=1e-14)
