# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""JSON Schema traversal and static consistency checks."""

import re
from collections.abc import Callable
from copy import copy
from typing import Any

from jsonschema import Draft201909Validator, Draft202012Validator
from jsonschema.protocols import Validator

_SCHEMA_MAPS = frozenset({"$defs", "definitions", "dependentSchemas", "patternProperties", "properties", "dependencies"})
_SCHEMA_LISTS = frozenset({"allOf", "anyOf", "oneOf", "prefixItems", "items"})
_SCHEMA_VALUES = frozenset(
    {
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
    }
)


def rewrite_schema[
    Schema: (dict[str, Any], bool)
](
    schema: Schema,
    rewrite: Callable[[dict], None],
    *,
    validator: type[Validator],
    exclude: frozenset[str] = frozenset(),
) -> Schema:
    """Apply a keyword edit to a copy of each schema object, leaving literal data untouched.

    The callback replaces or deletes keys on the supplied shallow copy. Property names
    and values in examples, defaults, enum and const are data, even when named like keywords.
    """
    # Older drafts list the keywords in the root metaschema. Newer drafts split them
    # across vocabularies. jsonschema handles then and else in the validator for if.
    keywords = frozenset(validator.META_SCHEMA["properties"])
    if validator in (Draft201909Validator, Draft202012Validator):
        keywords |= frozenset(validator.VALIDATORS) | {"$defs", "contentSchema", "then", "else"}
    keywords -= exclude

    def visit[Value](value: Value) -> Value:
        if not isinstance(value, dict):
            return value
        node = copy(value)
        for key, child in value.items():
            if key not in keywords:
                continue
            if key in _SCHEMA_MAPS and isinstance(child, dict):
                node[key] = {name: visit(subschema) for name, subschema in child.items()}
            elif key in _SCHEMA_LISTS and isinstance(child, list):
                node[key] = [visit(item) for item in child]
            elif key in _SCHEMA_VALUES and isinstance(child, dict):
                node[key] = visit(child)
        rewrite(node)
        return node

    return visit(schema)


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
