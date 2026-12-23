# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""JSON Schema traversal and static consistency checks."""

import re
from collections.abc import Callable
from typing import Any

_SCHEMA_MAPS = frozenset({"$defs", "definitions", "dependentSchemas", "patternProperties", "properties", "dependencies"})
_SCHEMA_LISTS = frozenset({"allOf", "anyOf", "oneOf", "prefixItems"})
_SCHEMA_VALUES = frozenset(
    {
        "additionalItems",
        "additionalProperties",
        "contains",
        "else",
        "if",
        "items",
        "not",
        "propertyNames",
        "then",
        "unevaluatedItems",
        "unevaluatedProperties",
    }
)


def rewrite_schema(schema: Any, rewrite: Callable[[dict], None]) -> Any:
    """Apply a keyword edit to a copy of each schema object, leaving literal data untouched.

    The callback replaces or deletes keys on the supplied shallow copy. Property names
    and values in examples, defaults, enum and const are data, even when named like keywords.
    """
    if not isinstance(schema, dict):
        return schema
    node = schema.copy()
    for key, value in schema.items():
        if key in _SCHEMA_MAPS and isinstance(value, dict):
            node[key] = {name: rewrite_schema(child, rewrite) for name, child in value.items()}
        elif (key in _SCHEMA_LISTS or key == "items") and isinstance(value, list):
            node[key] = [rewrite_schema(child, rewrite) for child in value]
        elif key in _SCHEMA_VALUES and isinstance(value, dict):
            node[key] = rewrite_schema(value, rewrite)
    rewrite(node)
    return node


def required_object_conflicts(schema: dict[str, Any], path: str = "$") -> list[str]:
    """Mandatory object properties that their own schema forbids, which no instance can satisfy.

    A property is forbidden when the object sets ``additionalProperties: false`` and neither
    ``properties`` nor a ``patternProperties`` pattern admits it. Required child objects are
    checked recursively; optional children are not, because an instance can omit them.
    """
    if schema.get("type") != "object":
        return []
    properties = schema.get("properties", {})
    patterns = schema.get("patternProperties", {})
    conflicts = []
    for name in schema.get("required", []):
        if (
            schema.get("additionalProperties") is False
            and name not in properties
            and not any(re.search(pattern, name) for pattern in patterns)
        ):
            conflicts.append(f"{path}.{name}: required but forbidden by additionalProperties=false")
        child = properties.get(name)
        if isinstance(child, dict):
            conflicts.extend(required_object_conflicts(child, f"{path}.{name}"))
    return conflicts
