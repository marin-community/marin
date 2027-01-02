# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Fail-closed admission checks for conversational tool schemas."""

from collections.abc import Iterator, Mapping
from enum import StrEnum
from typing import Any
from urllib.parse import unquote

_SCHEMA_MAPS = ("$defs", "definitions", "dependentSchemas", "dependencies", "patternProperties", "properties")
_SCHEMA_ARRAYS = ("allOf", "anyOf", "prefixItems")
_SCHEMA_VALUES = (
    "additionalItems",
    "additionalProperties",
    "contains",
    "contentSchema",
    "else",
    "if",
    "items",
    "not",
    "propertyNames",
    "then",
    "unevaluatedItems",
    "unevaluatedProperties",
)


class SchemaIssue(StrEnum):
    """Unsupported schema forms that must stay out of conversational rollout claims."""

    ONE_OF = "oneof"
    UNRESOLVED_REFERENCE = "schema"


def _subschemas(schema: Mapping[str, Any]) -> Iterator[Mapping[str, Any]]:
    for key in _SCHEMA_MAPS:
        values = schema.get(key)
        if isinstance(values, dict):
            yield from (value for value in values.values() if isinstance(value, dict))
    for key in (*_SCHEMA_VALUES, *_SCHEMA_ARRAYS):
        value = schema.get(key)
        if isinstance(value, dict):
            yield value
        elif isinstance(value, list):
            yield from (item for item in value if isinstance(item, dict))


def _has_local_target(root: Mapping[str, Any], reference: object) -> bool:
    if reference == "#":
        return True
    if not isinstance(reference, str) or not reference.startswith("#/"):
        return False
    target: Any = root
    for part in unquote(reference[2:]).split("/"):
        key = part.replace("~1", "/").replace("~0", "~")
        if isinstance(target, dict) and key in target:
            target = target[key]
        elif isinstance(target, list) and key.isascii() and key.isdecimal() and int(key) < len(target):
            target = target[int(key)]
        else:
            return False
    return isinstance(target, (dict, bool))


def schema_issue(schema: Mapping[str, Any]) -> SchemaIssue | None:
    """Identify an unsupported union or a reference without a local target."""
    pending = [schema]
    unresolved = False
    while pending:
        node = pending.pop()
        if "oneOf" in node:
            return SchemaIssue.ONE_OF
        if ("$ref" in node and not _has_local_target(schema, node["$ref"])) or "$dynamicRef" in node:
            unresolved = True
        pending.extend(_subschemas(node))
    return SchemaIssue.UNRESOLVED_REFERENCE if unresolved else None
