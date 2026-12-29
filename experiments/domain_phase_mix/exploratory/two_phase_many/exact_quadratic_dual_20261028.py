# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
"""Exact rational dual bounds for a quadratic objective with nonnegative slopes."""

from fractions import Fraction


def dot(left: list[Fraction], right: list[Fraction]) -> Fraction:
    return sum((a * b for a, b in zip(left, right, strict=True)), Fraction(0))


def matvec(matrix: list[list[Fraction]], vector: list[Fraction]) -> list[Fraction]:
    return [dot(row, vector) for row in matrix]


def inverse(matrix: list[list[Fraction]]) -> list[list[Fraction]]:
    """Invert a nonsingular rational matrix using exact row operations."""
    n = len(matrix)
    augmented = [list(row) + [Fraction(int(i == j)) for j in range(n)] for i, row in enumerate(matrix)]
    for column in range(n):
        pivot = next((row for row in range(column, n) if augmented[row][column] != 0), None)
        if pivot is None:
            raise ArithmeticError("Exact normal matrix is singular")
        augmented[column], augmented[pivot] = augmented[pivot], augmented[column]
        divisor = augmented[column][column]
        augmented[column] = [value / divisor for value in augmented[column]]
        for row in range(n):
            if row != column:
                multiplier = augmented[row][column]
                augmented[row] = [a - multiplier * b for a, b in zip(augmented[row], augmented[column], strict=True)]
    return [row[n:] for row in augmented]


def normal_equations(
    design: list[list[Fraction]], response: list[Fraction]
) -> tuple[list[list[Fraction]], list[Fraction], Fraction]:
    columns = [list(column) for column in zip(*design, strict=True)]
    gram = [[dot(left, right) for right in columns] for left in columns]
    return gram, [dot(column, response) for column in columns], dot(response, response)


def upper_bound(
    inverse_gram: list[list[Fraction]],
    linear: list[Fraction],
    constant: Fraction,
    budget: Fraction,
    query: list[Fraction],
    multiplier: Fraction,
    nonnegative_dual: list[Fraction],
) -> Fraction:
    """Bound query dot theta for F(theta)<=budget and theta[1:]>=0."""
    assert multiplier > 0 and nonnegative_dual[0] == 0 and min(nonnegative_dual) >= 0
    center = matvec(inverse_gram, linear)
    minimum = constant - dot(linear, center)
    assert minimum >= 0
    direction = [a + b for a, b in zip(query, nonnegative_dual, strict=True)]
    variance = dot(direction, matvec(inverse_gram, direction))
    assert variance >= 0
    return dot(direction, center) + variance / (4 * multiplier) + multiplier * (budget - minimum)
