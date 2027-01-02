# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Compare JSON values with explicit numeric type and token-spelling policies."""

from dataclasses import dataclass, field
from typing import TypeAlias

from verifyit.compat import StrEnum
from verifyit.token_strings import tokens_equal

PATH_DATA_KEY = "d"
"""The SVG path attribute, whose commands may be written together as readily as apart."""

# The verifier package supports Python 3.10, before the type statement was introduced.
JsonValue: TypeAlias = str | int | float | bool | None | list["JsonValue"] | dict[str, "JsonValue"]  # noqa: UP040


class NumericTypePolicy(StrEnum):
    VALUE = "value"
    STRICT = "strict"


@dataclass(frozen=True)
class JsonComparisonPolicy:
    """How two JSON values compare: numeric tolerance and type, and spelling-insensitive members."""

    numeric_tolerance: float | None = None
    numeric_types: NumericTypePolicy = NumericTypePolicy.VALUE
    token_spelling_keys: tuple[str, ...] = field(default=())
    """Members whose strings compare as letter and number runs instead of literally.

    ``d`` is the SVG path attribute, whose commands may abut, so it compares its letters one at a
    time (``zM`` equals ``z M``) while other members keep letter runs (``home`` is not ``h ome``).
    """


def json_values_equal(
    expected: JsonValue,
    actual: JsonValue,
    numeric_tolerance: float | None = None,
    *,
    numeric_types: NumericTypePolicy = NumericTypePolicy.VALUE,
    token_spelling_keys: tuple[str, ...] = (),
) -> bool:
    """Compare ordered JSON values; strict policy also distinguishes integers from floats."""
    return _values_equal(
        expected,
        actual,
        JsonComparisonPolicy(numeric_tolerance, numeric_types, token_spelling_keys),
        key=None,
    )


def _values_equal(
    expected: JsonValue,
    actual: JsonValue,
    policy: JsonComparisonPolicy,
    key: str | None,
) -> bool:
    if isinstance(expected, str) and isinstance(actual, str):
        if key in policy.token_spelling_keys:
            return tokens_equal(expected, actual, single_letters=key == PATH_DATA_KEY)
        return expected == actual
    if type(expected) is not type(actual):
        if policy.numeric_types is NumericTypePolicy.VALUE and type(expected) in (int, float):
            return type(actual) in (int, float) and expected == actual
        return False
    if isinstance(expected, dict) and isinstance(actual, dict):
        return expected.keys() == actual.keys() and all(
            _values_equal(value, actual[member], policy, key=member) for member, value in expected.items()
        )
    if isinstance(expected, list) and isinstance(actual, list):
        return len(expected) == len(actual) and all(
            _values_equal(left, right, policy, key=None) for left, right in zip(expected, actual, strict=True)
        )
    if isinstance(expected, float) and isinstance(actual, float) and policy.numeric_tolerance is not None:
        return abs(expected - actual) <= policy.numeric_tolerance
    return expected == actual
