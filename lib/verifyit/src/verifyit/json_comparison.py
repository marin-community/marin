# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Compare JSON values with explicit numeric type and string policies."""

from typing import TypeAlias

from verifyit.compat import StrEnum
from verifyit.token_strings import tokens_equal

# The verifier package supports Python 3.10, before the type statement was introduced.
JsonValue: TypeAlias = str | int | float | bool | None | list["JsonValue"] | dict[str, "JsonValue"]  # noqa: UP040


class NumericTypePolicy(StrEnum):
    VALUE = "value"
    STRICT = "strict"


class StringPolicy(StrEnum):
    """How two JSON strings compare."""

    EXACT = "exact"
    TOKEN_SPELLING = "token_spelling"


def json_values_equal(
    expected: JsonValue,
    actual: JsonValue,
    numeric_tolerance: float | None = None,
    *,
    numeric_types: NumericTypePolicy = NumericTypePolicy.VALUE,
    string_policy: StringPolicy = StringPolicy.EXACT,
    string_policy_keys: tuple[str, ...] = (),
) -> bool:
    """Compare ordered JSON values; strict policy also distinguishes integers from floats.

    ``string_policy`` applies to the string values of the members named by ``string_policy_keys``.
    """
    return _values_equal(expected, actual, numeric_tolerance, numeric_types, string_policy, string_policy_keys, key=None)


def _values_equal(
    expected: JsonValue,
    actual: JsonValue,
    numeric_tolerance: float | None,
    numeric_types: NumericTypePolicy,
    string_policy: StringPolicy,
    string_policy_keys: tuple[str, ...],
    key: str | None,
) -> bool:
    if isinstance(expected, str) and isinstance(actual, str):
        if string_policy is StringPolicy.TOKEN_SPELLING and key in string_policy_keys:
            return tokens_equal(expected, actual)
        return expected == actual
    if type(expected) is not type(actual):
        if numeric_types is NumericTypePolicy.VALUE and type(expected) in (int, float) and type(actual) in (int, float):
            return expected == actual
        return False
    if isinstance(expected, dict) and isinstance(actual, dict):
        return expected.keys() == actual.keys() and all(
            _values_equal(
                value,
                actual[member],
                numeric_tolerance,
                numeric_types,
                string_policy,
                string_policy_keys,
                key=member,
            )
            for member, value in expected.items()
        )
    if isinstance(expected, list) and isinstance(actual, list):
        return len(expected) == len(actual) and all(
            _values_equal(left, right, numeric_tolerance, numeric_types, string_policy, string_policy_keys, key=None)
            for left, right in zip(expected, actual, strict=True)
        )
    if isinstance(expected, float) and isinstance(actual, float) and numeric_tolerance is not None:
        return abs(expected - actual) <= numeric_tolerance
    return expected == actual
