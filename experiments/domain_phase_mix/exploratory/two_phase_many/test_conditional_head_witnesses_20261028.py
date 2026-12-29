# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy", "scipy", "pytest"]
# ///
"""Analytic and constrained checks for conditional prediction witnesses."""

import numpy as np
from scipy.optimize import minimize

from experiments.domain_phase_mix.exploratory.two_phase_many.conditional_head_witnesses_20261028 import (
    prediction_witnesses,
)


def test_interior_matches_analytic_ellipsoid():
    x = np.asarray([-1.0, 0.0, 1.0])
    design = np.column_stack((np.ones(3), x))
    baseline = np.asarray([1.0, 2.0])
    response = design @ baseline + np.asarray([0.1, -0.2, 0.1])
    query = np.asarray([[1.0, 0.0], [1.0, 2.0]])
    result = prediction_witnesses(design, response, query, baseline, 0.01)
    width = np.sqrt(0.0006 * np.asarray([1 / 3, 1 / 3 + 2]))
    assert np.allclose(result.lower, query @ baseline - width, atol=1e-8, rtol=0)
    assert np.allclose(result.upper, query @ baseline + width, atol=1e-8, rtol=0)


def test_boundary_matches_constrained_reference():
    x = np.asarray([-1.0, 0.0, 1.0])
    design = np.column_stack((np.ones(3), x))
    baseline = np.asarray([1.0, 0.0])
    response = 1 - x
    query = np.asarray([[1.0, 0.0], [1.0, 2.0], [1.0, -2.0]])
    result = prediction_witnesses(design, response, query, baseline, 0.1)
    for index, row in enumerate(query):
        for sign, actual in ((1, result.lower[index]), (-1, result.upper[index])):
            fitted = minimize(
                lambda value, direction: direction @ value,
                baseline,
                args=(sign * row,),
                jac=lambda _, direction: direction,
                method="SLSQP",
                bounds=[(None, None), (0, None)],
                constraints={
                    "type": "ineq",
                    "fun": lambda value: result.budget - np.sum((design @ value - response) ** 2),
                },
                options={"ftol": 1e-12, "maxiter": 500},
            )
            assert fitted.success
            assert abs(row @ fitted.x - actual) < 1e-6


def test_rank_deficiency_is_reported_without_an_upper_bound_claim():
    design = np.column_stack((np.ones(3), np.zeros(3)))
    response = np.asarray([0.0, 1.0, 2.0])
    query = np.asarray([[1.0, 1.0]])
    result = prediction_witnesses(design, response, query, np.asarray([1.0, 0.0]), 0.01)
    assert result.ill_conditioned_faces == 1
    assert abs(result.upper[0] - (1 + np.sqrt(0.02 / 3))) < 1e-8
