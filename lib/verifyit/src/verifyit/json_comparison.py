# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Compare JSON values with explicit numeric type and string policies."""

from typing import TypeAlias

from verifyit.compat import StrEnum
from verifyit.svg_path import paths_equal

# The verifier package supports Python 3.10, before the type statement was introduced.
JsonValue: TypeAlias = str | int | float | bool | None | list["JsonValue"] | dict[str, "JsonValue"]  # noqa: UP040


class NumericTypePolicy(StrEnum):
    VALUE = "value"
    STRICT = "strict"


class StringPolicy(StrEnum):
    """How two JSON strings compare, for references whose strings name drawings."""

    EXACT = "exact"
    SVG_PATH = "svg_path"
    """A ``"d"`` value compares as SVG path commands and coordinates, not as its spelling."""


PATH_KEY = "d"


def json_values_equal(
    expected: JsonValue,
    actual: JsonValue,
    numeric_tolerance: float | None = None,
    *,
    numeric_types: NumericTypePolicy = NumericTypePolicy.VALUE,
    string_policy: StringPolicy = StringPolicy.EXACT,
) -> bool:
    """Compare ordered JSON values; strict policy also distinguishes integers from floats."""
    return _values_equal(expected, actual, numeric_tolerance, numeric_types, string_policy, key=None)


def _values_equal(
    expected: JsonValue,
    actual: JsonValue,
    numeric_tolerance: float | None,
    numeric_types: NumericTypePolicy,
    string_policy: StringPolicy,
    key: str | None,
) -> bool:
    if isinstance(expected, str) and isinstance(actual, str):
        if string_policy is StringPolicy.SVG_PATH and key == PATH_KEY:
            return paths_equal(expected, actual)
        return expected == actual
    if type(expected) is not type(actual):
        if numeric_types is NumericTypePolicy.VALUE and type(expected) in (int, float) and type(actual) in (int, float):
            return expected == actual
        return False
    if isinstance(expected, dict) and isinstance(actual, dict):
        return expected.keys() == actual.keys() and all(
            _values_equal(value, actual[member], numeric_tolerance, numeric_types, string_policy, key=member)
            for member, value in expected.items()
        )
    if isinstance(expected, list) and isinstance(actual, list):
        return len(expected) == len(actual) and all(
            _values_equal(left, right, numeric_tolerance, numeric_types, string_policy, key=None)
            for left, right in zip(expected, actual, strict=True)
        )
    if isinstance(expected, float) and isinstance(actual, float) and numeric_tolerance is not None:
        return abs(expected - actual) <= numeric_tolerance
    return expected == actual
