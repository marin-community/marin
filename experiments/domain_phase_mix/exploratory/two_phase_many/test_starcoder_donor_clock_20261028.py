# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Check frozen donor-clock propagation and independent native identities."""

import numpy as np

from experiments.domain_phase_mix.exploratory.two_phase_many import diagnose_starcoder_donor_clock_20261028 as subject

CONFIG = {"masses": [0.5, 0.5], "relative_tolerance": 1e-11, "max_panels": 512}
SPEC = {"rate": 1.0, "power": 0.7, "mu": 3.0}


def test_tied_state_matches_analytic_competitive_solution_and_native_readout():
    total = np.array([0.7, 12.0])
    result = subject.backend.state_readout(0.8 * total, 0.2 * total, 0.8, SPEC, CONFIG)
    hazard = total**0.7
    combined = hazard + 1.5 * hazard[::-1]
    mastery = hazard / combined * -np.expm1(-combined)
    np.testing.assert_allclose(result["tied_mastery"], mastery, atol=2e-11, rtol=0)
    np.testing.assert_array_equal(result["hazard_benefit"], -np.expm1(-hazard))
    np.testing.assert_array_equal(result["additive_benefit"], -np.expm1(-hazard))


def test_familiar_donor_still_interferes_under_cumulative_clock():
    first, last = np.array([1.0, 20.0]), np.array([0.1, 20.0])
    spec = SPEC | {"power": 1.0}
    current = subject.frozen.state_readout(first, last, 0.8, spec, CONFIG)
    donor = subject.backend.state_readout(first, last, 0.8, spec, CONFIG)
    assert donor["path_mastery"][0] < current["path_mastery"][0] / 10
    # Loading the private clock control must leave the frozen novelty evaluator unchanged.
    repeated = subject.frozen.state_readout(first, last, 0.8, spec, CONFIG)
    np.testing.assert_array_equal(current["path_mastery"], repeated["path_mastery"])
