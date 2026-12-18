# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Rewrite the Python dict reprs the source embeds in its instructions as JSON.

The nemotron-gym structured-outputs generator serialized each task's JSON Schema
into its prompt with ``repr``: single quotes, ``True``/``False``/``None``, tuples.
``repr_schemas`` converts those literals to JSON and preserves the surrounding
instruction.
"""

import ast
import json
import re

REPR_SCHEMA_START = re.compile(r"""(?::[ \t]*|\n)(\{'[\w$]+':)""")
"""A ``: `` before a single-quoted literal: the source's ``schema: {...}`` rendering."""
SCHEMA_KEYS = frozenset({"type", "properties", "required", "title", "items", "$schema", "$id"})
FIELD_SCHEMA_KEYS = SCHEMA_KEYS | {
    "enum",
    "const",
    "format",
    "pattern",
    "minimum",
    "maximum",
    "minLength",
    "maxLength",
    "additionalProperties",
    "allOf",
    "anyOf",
    "oneOf",
    "$ref",
}
"""Keywords that mark a subschema in the source's bare top-level field maps."""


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
    """A schema wrapper (``type``/``properties``/...) or a bare top-level field map.

    The source sometimes serializes the schema without its object wrapper: the top level
    maps field names to their subschemas. Every dict value carrying a schema keyword
    marks that shape; a dict whose dict values carry none is prose data. Scalar values
    are allowed beside the subschemas — the source's field maps are not uniformly typed.
    """
    if SCHEMA_KEYS & literal.keys():
        return True
    dict_values = [value for value in literal.values() if isinstance(value, dict)]
    if dict_values:
        return all(FIELD_SCHEMA_KEYS & value.keys() for value in dict_values)
    # The source's grouped-required fragment: field names under a group name.
    list_values = [value for value in literal.values() if isinstance(value, list)]
    return (
        bool(list_values)
        and len(list_values) == len(literal)
        and all(isinstance(item, str) for value in list_values for item in value)
    )


def _normalize_bare_json_tokens(literal: str) -> str:
    """Rewrite JSON's lowercase ``true``/``false``/``null`` to Python literals, outside strings.

    Some source literals mix the dict repr with JSON fragments, so ``literal_eval`` meets a
    bare ``false`` it cannot parse. The rewrite touches only bare tokens; text inside any
    quoted string is left alone.
    """
    tokens = {"true": "True", "false": "False", "null": "None"}
    parts: list[str] = []
    quote: str | None = None
    escaped = False
    token_start: int | None = None
    for index, char in enumerate(literal):
        if quote is not None:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == quote:
                quote = None
            parts.append(char)
            continue
        if char in "'\"":
            if token_start is not None:
                _flush_token(parts, literal, token_start, index, tokens)
                token_start = None
            quote = char
            parts.append(char)
            continue
        if char.isalpha() or char == "_":
            if token_start is None:
                token_start = index
            continue
        if token_start is not None:
            _flush_token(parts, literal, token_start, index, tokens)
            token_start = None
        parts.append(char)
    if token_start is not None:
        _flush_token(parts, literal, token_start, len(literal), tokens)
    return "".join(parts)


def _flush_token(parts: list[str], literal: str, start: int, stop: int, tokens: dict[str, str]) -> None:
    word = literal[start:stop]
    parts.append(tokens.get(word, word))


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
            try:
                value = ast.literal_eval(_normalize_bare_json_tokens(literal))
            except (ValueError, SyntaxError):
                continue
        if not isinstance(value, dict) or not _looks_like_schema(value):
            continue
        parts.append(instruction[copied:start])
        parts.append(json.dumps(value))
        copied = start + end
    parts.append(instruction[copied:])
    return "".join(parts)
