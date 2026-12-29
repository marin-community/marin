# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Physical identity and readout-isolation checks on invented policies."""

import numpy as np

from experiments.domain_phase_mix.exploratory.two_phase_many import (
    diagnose_starcoder_additive_readout_20261028 as subject,
)

CONFIG = {"masses": [0.5, 0.5], "relative_tolerance": 1e-11, "max_panels": 512}
SPEC = {"rate": 0.25, "power": 0.7, "mu": 3.0}


def test_tied_and_null_readouts_exactly_recover_native_benefit():
    total = np.array([0.23, 11.3])
    for first, mu in ((0.8 * total, 3.0), (np.array([0.20, 0.17]), 0.0)):
        result = subject.state_readout(first, total - first, 0.8, SPEC | {"mu": mu}, CONFIG)
        native = -np.expm1(-((0.25 * total) ** 0.7))
        np.testing.assert_array_equal(result["additive_benefit"], native)
        np.testing.assert_array_equal(result["hazard_benefit"], native)
        np.testing.assert_array_equal(result["state_contrast"], np.zeros(2))


def test_additive_departure_is_the_same_state_difference_without_attenuation():
    first, last = np.array([0.04, 8.0]), np.array([0.8, 0.05])
    result = subject.state_readout(first, last, 0.8, SPEC, CONFIG)
    direct = result["path_mastery"] - result["tied_mastery"]
    np.testing.assert_allclose(result["additive_departure"], direct, atol=4e-15, rtol=0)
    np.testing.assert_allclose(result["hazard_departure"], result["attenuation"] * direct, atol=4e-15, rtol=0)
    assert np.max(abs(result["additive_departure"] - result["hazard_departure"])) > 1e-3
    assert np.min(result["additive_departure"]) < 0 < np.max(result["additive_departure"])


def test_absent_bucket_and_high_exposure_remain_finite_without_clipping():
    first, last = np.array([0.0, 200.0]), np.array([0.0, 0.5])
    result = subject.state_readout(first, last, 0.8, SPEC, CONFIG)
    assert result["additive_benefit"][0] == result["hazard_benefit"][0] == 0
    assert np.isfinite(result["additive_benefit"]).all()
    assert (result["additive_benefit"] >= 0).all()
    assert (result["additive_benefit"] <= 2 * result["native_benefit"]).all()
