# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Check aggregate cancellation in the diagnostic, including bundled columns."""

import numpy as np

from experiments.domain_phase_mix.exploratory.two_phase_many import (
    diagnose_starcoder_phase_only_ordering_20261028 as subject,
)


def test_all_native_terms_cancel_within_group_even_when_bundled():
    native = np.array([[0.2, 0.6], [0.3, 0.8], [0.5, 0.1], [0.8, 0.2]])
    departure = np.array([[0.1, -0.2], [0.3, -0.4], [-0.1, 0.0], [0.2, -0.1]])
    groups = np.array([0, 0, 1, 1])
    centered = departure.copy()
    for group in set(groups):
        centered[groups == group] += native[groups == group].mean(0)
    features = subject.phase_features({"state_contrast": departure, "hazard_departure": 0.1 * departure})
    for first, last in ((0, 1), (2, 3)):
        np.testing.assert_allclose(
            features["additive"][last] - features["additive"][first], centered[first] - centered[last], atol=1e-15
        )
    assert not np.allclose((native + departure)[1] - (native + departure)[0], departure[1] - departure[0])


def test_both_signed_departures_are_retained_without_mixing_readouts():
    departure = np.array([[0.1, -0.2], [-0.3, 0.4]])
    attenuation = np.array([[0.1, 0.9], [0.8, 0.2]])
    features = subject.phase_features({"state_contrast": departure, "hazard_departure": attenuation * departure})
    np.testing.assert_array_equal(features["additive"], -departure)
    np.testing.assert_array_equal(features["hazard"], -attenuation * departure)
