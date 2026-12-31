# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Tokenize SVG path data so two spellings of the same drawing compare equal."""

import math
import re

PATH_TOKEN = re.compile(r"[A-Za-z]|[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")
SEPARATOR = re.compile(r"[\s,]*")
COMMANDS = frozenset("MmLlHhVvCcSsQqTtAaZz")


def path_tokens(value: str) -> tuple[str | float, ...] | None:
    """The command letters and coordinates of SVG path data, or ``None`` for other text.

    Commands keep their case, and every coordinate compares by numeric value, so ``M33,59`` and
    ``M 33 59`` produce the same tokens. Text the tokenizer cannot read as one path sequence is
    not a path, and the caller compares it literally instead.
    """
    tokens: list[str | float] = []
    position = 0
    for match in PATH_TOKEN.finditer(value):
        if SEPARATOR.fullmatch(value, position, match.start()) is None:
            return None
        token = match.group()
        if len(token) == 1 and token.isalpha():
            if token not in COMMANDS:
                return None
            tokens.append(token)
        else:
            coordinate = float(token)
            if not math.isfinite(coordinate):
                return None
            tokens.append(coordinate)
        position = match.end()
    if SEPARATOR.fullmatch(value, position, len(value)) is None or not tokens:
        return None
    return tuple(tokens)


def paths_equal(expected: str, actual: str) -> bool:
    """Whether two path data strings draw the same commands with the same coordinates."""
    left = path_tokens(expected)
    if left is None:
        return expected == actual
    return left == path_tokens(actual)
