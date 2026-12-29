# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Behavior checks for feasible linear witnesses on invented observations."""

import numpy as np
import pytest

from experiments.domain_phase_mix.exploratory.two_phase_many import (
    diagnose_tpp40_feasible_response_witness_20261028 as witness,
)


def test_feasible_interior_and_boundary_faces() -> None:
    x = np.array([0.25, 0.5, 0.75, 1.0])
    interior = witness.linear_witness(x, 0.6 + 1.2 * x)
    assert interior.floor == pytest.approx(0.6)
    assert interior.scale == pytest.approx(1.2)
    assert interior.mean_squared_bpb < 1e-28
    negative_intercept = -0.3 + 1.4 * x
    boundary = witness.linear_witness(x, negative_intercept)
    assert boundary.floor == 0
    assert boundary.scale == pytest.approx((x @ negative_intercept) / (x @ x))
    assert boundary.mean_squared_bpb < np.mean((1.4 * x - negative_intercept) ** 2)
    decreasing = witness.linear_witness(x, 2 - x)
    assert decreasing.scale == 0
    assert decreasing.floor == pytest.approx(np.mean(2 - x))


def test_constant_feature_is_a_feasible_nonidentified_witness() -> None:
    x, y = np.ones(4), np.array([0.7, 0.9, 0.6, 0.8])
    result = witness.linear_witness(x, y)
    np.testing.assert_allclose(result.floor + result.scale * x, y.mean(), atol=0, rtol=1e-15)
    assert result.mean_squared_bpb == pytest.approx(np.var(y))
