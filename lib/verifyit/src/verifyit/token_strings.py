# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Tokenize a string as letter and number runs so two spellings that differ only in separators match."""

import math
import re

TOKEN = re.compile(r"[A-Za-z]+|[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")
SEPARATOR = re.compile(r"[\s,]*")


def string_tokens(value: str) -> tuple[str | float, ...] | None:
    """The letter runs and numbers of a string, or ``None`` when it carries anything else.

    A caller that declares spelling-insensitive strings accepts one token sequence written with or
    without separators: ``M33,59`` and ``M 33 59`` both read as ``M``, ``33``, ``59``. Separators
    that carry meaning still distinguish values, because merging tokens changes the sequence
    (``M 33 59`` is not ``M3359``). Numbers compare by value; letter runs keep their case.
    """
    tokens: list[str | float] = []
    position = 0
    for match in TOKEN.finditer(value):
        if SEPARATOR.fullmatch(value, position, match.start()) is None:
            return None
        token = match.group()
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
    return tuple(tokens)


def tokens_equal(expected: str, actual: str) -> bool:
    """Whether two strings carry the same token sequence, or are literally equal when unreadable."""
    tokens = string_tokens(expected)
    if tokens is None:
        return expected == actual
    return tokens == string_tokens(actual)
