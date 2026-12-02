# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Rewrite the Python dict reprs the source embeds in its instructions as JSON.

The nemotron-gym structured-outputs generator serialized each task's JSON Schema
into its prompt with ``repr``: single quotes, ``True``/``False``/``None``, tuples.
The instruction asks for a machine-readable document in that schema, so a repr
the model must mentally transpile before following is a defect in the public
contract, not just cosmetics. ``repr_schemas`` rewrites those literals to the
JSON they denote, leaving every other byte of the instruction untouched.
"""

import ast
import json
import re

REPR_SCHEMA_START = re.compile(r""": (\{'[\w$]+':)""")
"""A ``: `` before a single-quoted literal: the source's ``schema: {...}`` rendering."""
SCHEMA_KEYS = frozenset({"type", "properties", "required", "title", "items", "$schema", "$id"})


def _literal_end(text: str) -> int | None:
    """The index just past the dict literal starting at ``text[0] == "{"``, or ``None``."""
    depth = 0
    quote: str | None = None
    escaped = False
    for index, char in enumerate(text):
        if quote is not None:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == quote:
                quote = None
        elif char in "'\"":
            quote = char
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return index + 1
    return None


def _looks_like_schema(literal: dict) -> bool:
    return bool(SCHEMA_KEYS & literal.keys())


def repr_schemas(instruction: str) -> str:
    """Rewrite every Python dict repr of a JSON Schema in ``instruction`` as JSON.

    Only literals that parse as a dict carrying a schema keyword are rewritten, so prose
    quoting a brace never changes. Valid JSON the source already embedded is left alone,
    which keeps the rewrite idempotent.
    """
    parts: list[str] = []
    copied = 0
    for match in REPR_SCHEMA_START.finditer(instruction):
        start = match.start(1)
        if start < copied:
            continue
        end = _literal_end(instruction[start:])
        if end is None:
            continue
        literal = instruction[start : start + end]
        try:
            value = ast.literal_eval(literal)
        except (ValueError, SyntaxError):
            continue
        if not isinstance(value, dict) or not _looks_like_schema(value):
            continue
        parts.append(instruction[copied:start])
        parts.append(json.dumps(value))
        copied = start + end
    parts.append(instruction[copied:])
    return "".join(parts)
