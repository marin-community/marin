# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Tokenize a string into single letters and numbers so two spellings that differ only in separators match."""

import math
import re

# One letter per token: a path may write its commands together (``zM``) or apart (``z M``), and both
# spellings carry the same command sequence.
TOKEN = re.compile(r"[A-Za-z]|[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")
SEPARATOR = re.compile(r"\s*,?\s*")


def string_tokens(value: str) -> tuple[str | float, ...] | None:
    """The single letters and numbers of a string, or ``None`` when it carries anything else.

    A caller that declares spelling-insensitive strings accepts one token sequence written with or
    without separators: ``M33,59`` and ``M 33 59`` both read as ``M``, ``33``, ``59``, and ``zM``
    reads as ``z``, ``M`` exactly as ``z M`` does. Separators that carry meaning still distinguish
    values, because merging tokens changes the sequence (``M 33 59`` is not ``M3359``), a comma is
    only a separator between two numbers, and letters keep their case.
    """
    tokens: list[str | float] = []
    position = 0
    matches = list(TOKEN.finditer(value))
    for match in matches:
        separator = value[position : match.start()]
        if SEPARATOR.fullmatch(separator) is None:
            return None
        token = match.group()
        if "," in separator:
            # SVG writes a comma only between two coordinates, never beside a command letter, so a
            # comma run or a comma after a command is not a spelling of the same value.
            if not tokens or not isinstance(tokens[-1], float) or token[0].isalpha():
                return None
        if token[0].isalpha():
            tokens.append(token)
        else:
            number = float(token)
            if not math.isfinite(number):
                return None
            tokens.append(number)
        position = match.end()
    if SEPARATOR.fullmatch(value, position, len(value)) is None or not tokens:
        return None
    if "," in value[position:]:
        return None
    return tuple(tokens)


def tokens_equal(expected: str, actual: str) -> bool:
    """Whether two strings carry the same token sequence, or are literally equal when unreadable."""
    tokens = string_tokens(expected)
    if tokens is None:
        return expected == actual
    return tokens == string_tokens(actual)
