# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Repairs and checks for the LLM-generated JSON Schemas the Nemotron structured-output templates ship.

``required`` shows up as ``{"group": [...]}`` or a bare ``true``, ``additionalProperties`` as the
string ``"false"`` or a stray list, and numeric keywords as ``null``. ``repair_keywords`` repairs
common errors. ``schema_rejection`` rejects schemas that still fail validation.
"""


from jsonschema.exceptions import SchemaError
from jsonschema.protocols import Validator

from experiments.post_training.task_curation.datasets.tasktrove.conversion.result import ConvertStatus, Rejected

# Numeric/length keywords the dataset sometimes sets to JSON null instead of omitting; Draft
# 2020-12 requires a number here, so null always fails the metaschema check.
_NULLABLE_NUMERIC_KEYWORDS = frozenset(
    {
        "minLength",
        "maxLength",
        "minItems",
        "maxItems",
        "minProperties",
        "maxProperties",
        "minimum",
        "maximum",
        "multipleOf",
    }
)


def _flatten_required(value: object) -> list[str] | None:
    """``required`` as a proper string list, or ``None`` when the shape can't be trusted.

    Handles the dataset's non-standard ``{"group": ["a", "b"]}`` form (flattened to ``["a",
    "b"]``) alongside the standard list. Any other shape (seen in practice: a bare ``true``) is
    dropped rather than guessed at.
    """
    if isinstance(value, list):
        return [item for item in value if isinstance(item, str)]
    if isinstance(value, dict):
        flat: list[str] = []
        for group in value.values():
            if isinstance(group, list):
                flat.extend(item for item in group if isinstance(item, str))
            elif isinstance(group, str):
                flat.append(group)
        return flat
    return None


def _normalize_additional_properties(value: object) -> object | None:
    """``additionalProperties`` as a bool or nested schema, or ``None`` to drop it.

    ``"false"``/``"true"`` strings are the dataset's most common miswrite and are coerced; a list
    or free-text description (also seen) can't be turned into a schema or boolean without
    guessing, so the keyword is dropped and additional properties are simply left unrestricted.
    """
    if isinstance(value, bool | dict):
        return value
    if value == "true":
        return True
    if value == "false":
        return False
    return None


def repair_keywords(node: dict) -> None:
    """Repair malformed TaskTrove keywords on one schema object."""
    if "required" in node:
        required = _flatten_required(node["required"])
        if required is None:
            del node["required"]
        else:
            node["required"] = required
    if "additionalProperties" in node:
        additional = _normalize_additional_properties(node["additionalProperties"])
        if additional is None:
            del node["additionalProperties"]
        else:
            node["additionalProperties"] = additional
    for key in _NULLABLE_NUMERIC_KEYWORDS.intersection(node):
        if node[key] is None:
            del node[key]


def is_trivial(schema: dict) -> bool:
    """True when the schema imposes no content constraint a candidate could fail meaningfully.

    Covers the object schemas the dataset ships with empty ``properties`` and ``required`` (the
    only passing document is the fixed ``{}``, regardless of the source text) and the equivalent
    empty-``items`` array shape.
    """
    schema_type = schema.get("type")
    if schema_type in (None, "object"):
        return not schema.get("properties") and not schema.get("required")
    if schema_type == "array":
        items = schema.get("items")
        return not items
    return False


def schema_rejection(schema: dict, validator: type[Validator]) -> Rejected | None:
    """Reject empty constraints and schemas that fail their metaschema."""
    if is_trivial(schema):
        return Rejected(ConvertStatus.NULL_GRADER, "schema has no properties or required fields to check")
    try:
        validator.check_schema(schema)
    except SchemaError as error:
        return Rejected(ConvertStatus.UNSUPPORTED_VARIANT, f"schema fails metaschema check: {error.message}")
    return None
