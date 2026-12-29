# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
"""Outward decimal bounds for the two-bucket, unit-power donor ODE."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_CEILING, ROUND_FLOOR, ROUND_HALF_EVEN, Context, Decimal
from fractions import Fraction

PRECISION = 80
LOWER = Context(prec=PRECISION, rounding=ROUND_FLOOR)
UPPER = Context(prec=PRECISION, rounding=ROUND_CEILING)
NEAREST = Context(prec=PRECISION, rounding=ROUND_HALF_EVEN)


@dataclass(frozen=True)
class Interval:
    """Finite decimal enclosure with outward-rounded elementary operations."""

    lower: Decimal
    upper: Decimal

    def __post_init__(self) -> None:
        assert self.lower.is_finite() and self.upper.is_finite() and self.lower <= self.upper

    def __add__(self, other: Interval) -> Interval:
        return Interval(LOWER.add(self.lower, other.lower), UPPER.add(self.upper, other.upper))

    def __sub__(self, other: Interval) -> Interval:
        return Interval(LOWER.subtract(self.lower, other.upper), UPPER.subtract(self.upper, other.lower))

    def __mul__(self, other: Interval) -> Interval:
        corners = [(a, b) for a in (self.lower, self.upper) for b in (other.lower, other.upper)]
        return Interval(min(LOWER.multiply(a, b) for a, b in corners), max(UPPER.multiply(a, b) for a, b in corners))

    def __truediv__(self, other: Interval) -> Interval:
        if other.lower <= 0 <= other.upper:
            raise ValueError("Cannot enclose division by an interval containing zero")
        corners = [(a, b) for a in (self.lower, self.upper) for b in (other.lower, other.upper)]
        return Interval(min(LOWER.divide(a, b) for a, b in corners), max(UPPER.divide(a, b) for a, b in corners))

    def exp(self) -> Interval:
        # Decimal.exp is correctly rounded to nearest-even. One adjacent
        # representable value on each side encloses the exact exponential.
        return Interval(NEAREST.next_minus(NEAREST.exp(self.lower)), NEAREST.next_plus(NEAREST.exp(self.upper)))


ZERO = Interval(Decimal(0), Decimal(0))
ONE = Interval(Decimal(1), Decimal(1))


def rational(value: Fraction) -> Interval:
    numerator, denominator = Decimal(value.numerator), Decimal(value.denominator)
    return Interval(LOWER.divide(numerator, denominator), UPPER.divide(numerator, denominator))


def binary(value: float) -> Interval:
    exact = Decimal.from_float(value)
    return Interval(exact, exact)


def step(initial: Interval, acquisition: Interval, donor: Interval, strength: Interval) -> Interval:
    """Solve one constant-rate segment with integrated hazards as inputs."""
    decay = acquisition + strength * donor
    if decay.upper == 0:
        return initial
    assert decay.lower > 0
    equilibrium = acquisition / decay
    survival = (ZERO - decay).exp()
    return initial * survival + equilibrium * (ONE - survival)


def temporal_features(
    first: tuple[Interval, Interval],
    last: tuple[Interval, Interval],
    masses: tuple[Interval, Interval],
    rate: Interval,
    strength: Interval,
) -> tuple[Interval, Interval]:
    """Bound minus path mastery plus tied mastery with no aggregate-feature terms."""
    early = tuple(rate * value for value in first)
    late = tuple(rate * value for value in last)
    total = tuple(a + b for a, b in zip(early, late, strict=True))
    result = []
    for bucket in (0, 1):
        donor = 1 - bucket
        prefix = step(ZERO, early[bucket], masses[donor] * early[donor], strength)
        path = step(prefix, late[bucket], masses[donor] * late[donor], strength)
        tied = step(ZERO, total[bucket], masses[donor] * total[donor], strength)
        result.append(tied - path)
    return result[0], result[1]
