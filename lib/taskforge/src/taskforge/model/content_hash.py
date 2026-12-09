# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Canonical tagged content hashes and ordinary JSON for human-readable files."""

import base64
import hashlib
import json
from collections.abc import Mapping
from dataclasses import fields, is_dataclass
from enum import Enum
from pathlib import PurePath

from pydantic import BaseModel
from pydantic_core import to_jsonable_python

BYTES_TAG = "__forge_bytes__"
MAPPING_TAG = "__forge_mapping__"


def json_value(value: object) -> object:
    """JSON boundary representation; binary payloads use a reversible tagged value."""
    if isinstance(value, PurePath):
        return str(value)
    if isinstance(value, bytes):
        return {BYTES_TAG: base64.b64encode(value).decode("ascii")}
    if isinstance(value, Enum):
        return json_value(value.value)
    if is_dataclass(value) and not isinstance(value, type):
        return {
            field.name: json_value(getattr(value, field.name))
            for field in fields(value)
            if field.metadata.get("serialize", True)
        }
    if isinstance(value, BaseModel):
        return json_value(value.model_dump(mode="python"))
    if isinstance(value, Mapping):
        return {MAPPING_TAG: {key: json_value(item) for key, item in value.items()}}
    if isinstance(value, (set, frozenset)):
        return sorted((json_value(item) for item in value), key=lambda item: json.dumps(item, sort_keys=True))
    if isinstance(value, (tuple, list)):
        return [json_value(item) for item in value]
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(f"Unsupported JSON value: {type(value).__qualname__}")


def digest(value: object) -> str:
    """TaskCompendium's ``canonical_sha256`` encoding of ``{"value": json_value(value)}``, also accepting NaN.

    Event values may carry NaN; for NaN-free values the hash equals ``canonical_sha256``'s.
    """
    return json_digest(json_value(value))


def json_digest(encoded: object) -> str:
    """``digest`` of a value whose ``json_value`` is ``encoded``."""
    document = json.dumps({"value": encoded}, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=True)
    return hashlib.sha256(document.encode()).hexdigest()


def pretty_json(value: object) -> str:
    return json.dumps(
        to_jsonable_python(value, bytes_mode="base64"), sort_keys=True, ensure_ascii=False, indent=2, allow_nan=True
    )
