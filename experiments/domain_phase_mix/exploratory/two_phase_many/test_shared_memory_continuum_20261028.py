# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Check that continuum exclusions preserve feasible gaps and exact contact points."""

from fractions import Fraction as F

from experiments.domain_phase_mix.exploratory.two_phase_many import diagnose_shared_memory_continuum_20261028 as proof


def test_infeasible_endpoints_do_not_exclude_a_feasible_interior():
    first = proof.interval_for_nonpositive_columns((F(-1, 4),) * 2, (F(3, 4),) * 2)
    second = proof.interval_for_nonpositive_columns((F(3, 4),) * 2, (F(-1, 4),) * 2)
    assert first is not None and second is not None
    assert proof.merged_intervals([second, first]) == [(F(0), F(1, 4)), (F(3, 4), F(1))]
    # At pi=1/2 both observed-order rows are positive for every normalized coefficient vector.
    assert (1 - F(1, 2)) * F(-1, 4) + F(1, 2) * F(3, 4) > 0
    assert (1 - F(1, 2)) * F(3, 4) + F(1, 2) * F(-1, 4) > 0


def test_closed_certificates_meeting_at_zero_margin_exclude_strict_order():
    first = proof.interval_for_nonpositive_columns((F(-1),) * 2, (F(1),) * 2)
    second = proof.interval_for_nonpositive_columns((F(1),) * 2, (F(-1),) * 2)
    assert first is not None and second is not None
    assert proof.merged_intervals([first, second]) == [(F(0), F(1))]
