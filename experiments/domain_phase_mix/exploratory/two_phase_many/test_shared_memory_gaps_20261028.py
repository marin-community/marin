# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Behavioral checks for exact witnesses inside unsampled mixture intervals."""

from fractions import Fraction

import numpy as np

from experiments.domain_phase_mix.exploratory.two_phase_many.diagnose_shared_memory_gaps_20261028 import (
    exact_primal_margin,
    uncovered,
)


def test_touching_exclusions_do_not_leave_a_query_gap():
    intervals = [(Fraction(0), Fraction(1, 4)), (Fraction(1, 4), Fraction(2, 3)), (Fraction(3, 4), Fraction(1))]
    assert uncovered(intervals) == [(Fraction(2, 3), Fraction(3, 4))]


def test_exact_primal_can_find_interior_order_when_both_endpoints_fail():
    raw = np.array([[0, 0, 0, 0], [2, 0, -1, 0], [-1, 0, 2, 0]], dtype=float)
    pairs = np.array([[0, 1], [0, 2]])
    amplitudes = (Fraction(1), Fraction(0))
    assert exact_primal_margin(raw, [0, 1], pairs, Fraction(0), amplitudes) < 0
    assert exact_primal_margin(raw, [0, 1], pairs, Fraction(1), amplitudes) < 0
    assert exact_primal_margin(raw, [0, 1], pairs, Fraction(1, 2), amplitudes) == Fraction(1, 2)
