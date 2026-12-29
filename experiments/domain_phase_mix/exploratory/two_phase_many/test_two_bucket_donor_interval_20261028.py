# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Check ODE enclosures against independently soluble limiting paths."""

from decimal import Context, Decimal
from fractions import Fraction

from experiments.domain_phase_mix.exploratory.two_phase_many import two_bucket_donor_interval_20261028 as bounds


def test_no_interference_has_zero_temporal_departure():
    result = bounds.temporal_features(
        (bounds.rational(Fraction(2, 7)), bounds.rational(Fraction(3, 5))),
        (bounds.rational(Fraction(4, 9)), bounds.rational(Fraction(1, 11))),
        (bounds.rational(Fraction(1, 3)), bounds.rational(Fraction(2, 3))),
        bounds.rational(Fraction(4)),
        bounds.ZERO,
    )
    for value in result:
        assert value.lower <= 0 <= value.upper
        assert value.upper - value.lower < Decimal("1e-75")


def test_pure_acquisition_then_erasure_contains_independent_closed_form():
    high = Context(prec=180)
    expected = high.multiply(high.subtract(Decimal(1), high.exp(Decimal(-2))), high.exp(Decimal(-9)))
    prefix = bounds.step(bounds.ZERO, bounds.binary(2.0), bounds.ZERO, bounds.binary(3.0))
    final = bounds.step(prefix, bounds.ZERO, bounds.binary(3.0), bounds.binary(3.0))
    assert final.lower <= expected <= final.upper
    assert final.upper - final.lower < Decimal("1e-75")


def test_phase_swap_sign_follows_equilibrium_difference():
    first = bounds.step(bounds.ZERO, bounds.binary(2.0), bounds.binary(1.0), bounds.binary(1.0))
    forward = bounds.step(first, bounds.binary(1.0), bounds.binary(4.0), bounds.binary(1.0))
    second = bounds.step(bounds.ZERO, bounds.binary(1.0), bounds.binary(4.0), bounds.binary(1.0))
    reverse = bounds.step(second, bounds.binary(2.0), bounds.binary(1.0), bounds.binary(1.0))
    high = Context(prec=180)
    equilibrium_difference = high.subtract(high.divide(Decimal(1), Decimal(5)), high.divide(Decimal(2), Decimal(3)))
    expected = high.multiply(
        equilibrium_difference,
        high.multiply(
            high.subtract(Decimal(1), high.exp(Decimal(-3))), high.subtract(Decimal(1), high.exp(Decimal(-5)))
        ),
    )
    difference = forward - reverse
    assert difference.lower <= expected <= difference.upper < 0
    assert difference.upper - difference.lower < Decimal("1e-75")
