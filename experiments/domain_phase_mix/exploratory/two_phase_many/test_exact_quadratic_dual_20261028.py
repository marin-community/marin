# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
# /// script
# requires-python = ">=3.12"
# dependencies = ["pytest"]
# ///
"""Analytic interior and active-constraint dual certificates."""

from fractions import Fraction as F

from experiments.domain_phase_mix.exploratory.two_phase_many.exact_quadratic_dual_20261028 import (
    inverse,
    normal_equations,
    upper_bound,
)


def test_unconstrained_interior_bound_is_exact():
    gram, linear, constant = normal_equations([[F(1), F(-1)], [F(1), F(1)]], [F(-1), F(3)])
    # Center is (1,2), F=2(c-1)^2+2(b-2)^2. Budget2 gives c<=2.
    value = upper_bound(inverse(gram), linear, constant, F(2), [F(1), F(0)], F(1, 4), [F(0), F(0)])
    assert value == 2


def test_nonnegative_constraint_changes_the_dual():
    # F=c^2+(b+1)^2, b>=0, budget2; maximizing c attains(c,b)=(1,0).
    value = upper_bound(
        [[F(1), F(0)], [F(0), F(1)]],
        [F(0), F(-1)],
        F(1),
        F(2),
        [F(1), F(0)],
        F(1, 2),
        [F(0), F(1)],
    )
    assert value == 1


def test_arbitrary_nonnegative_dual_remains_valid_but_looser():
    value = upper_bound(
        [[F(1), F(0)], [F(0), F(1)]],
        [F(0), F(-1)],
        F(1),
        F(2),
        [F(1), F(0)],
        F(1),
        [F(0), F(0)],
    )
    assert value == F(9, 4) and value > 1
