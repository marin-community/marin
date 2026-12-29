# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
import numpy as np
import pytest

from experiments.domain_phase_mix.exploratory.two_phase_many import (
    diagnose_starcoder_feature_ordering_20261028 as subject,
)


def test_positive_cone_margin_has_a_matching_dual_bound():
    differences = np.array([[0.8, -0.2], [-0.2, 0.8]])
    result = subject.margin_certificate(differences)
    assert result["lower_margin"] == pytest.approx(0.3)
    assert result["upper_margin"] == pytest.approx(0.3)
    np.testing.assert_allclose(result["coefficients"], [0.5, 0.5])


def test_conflicting_and_duplicate_order_constraints_cannot_pass():
    conflict = subject.margin_certificate(np.array([[-0.4, -0.2], [0.4, 0.2]]))
    assert conflict["upper_margin"] == pytest.approx(-0.2)
    duplicate = subject.margin_certificate(np.array([[0.0, 0.0], [0.4, 0.2]]))
    assert duplicate["upper_margin"] == pytest.approx(0.0)
    assert duplicate["zero_difference_pairs"] == 1


def test_ordered_pairs_respect_group_and_gap_without_using_row_order():
    groups = np.array(["a", "b", "a", "a"])
    observed = np.array([1.2, 2.4, 1.0, 1.01])
    np.testing.assert_array_equal(subject.ordered_pairs(groups, observed, 0.03), [[2, 0], [3, 0]])
    assert subject.margin_certificate(np.zeros((0, 4)))["status"] == "no_pairs"


def test_signed_polynomial_control_can_reverse_a_coordinate_order():
    result = subject.margin_certificate(np.array([[-0.5, 0.5]]))
    assert result["lower_margin"] == pytest.approx(0.5)
    assert result["coefficients"][1] == pytest.approx(1)
