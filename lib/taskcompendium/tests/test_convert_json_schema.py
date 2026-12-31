# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from copy import deepcopy

import pytest
from jsonschema import Draft202012Validator

from taskcompendium.convert.json_schema import required_object_conflicts, rewrite_schema

CLOSED = {"type": "object", "additionalProperties": False, "properties": {"name": {"type": "string"}}}


@pytest.mark.parametrize(
    "schema,conflicts",
    [
        ({**CLOSED, "required": ["name"]}, []),
        ({**CLOSED, "required": ["name", "id"]}, ["$.id: required but forbidden by additionalProperties=false"]),
        ({**CLOSED, "required": ["id"], "patternProperties": {"^i": {"type": "string"}}}, []),
        ({"type": "object", "required": ["id"]}, []),
        (
            {"type": "object", "properties": {"owner": {**CLOSED, "required": ["email"]}}, "required": ["owner"]},
            ["$.owner.email: required but forbidden by additionalProperties=false"],
        ),
        # An optional child can be omitted, so its own conflicts do not make the schema unsatisfiable.
        ({"type": "object", "properties": {"owner": {**CLOSED, "required": ["email"]}}}, []),
    ],
)
def test_required_object_conflicts_finds_mandatory_properties_the_schema_forbids(schema, conflicts):
    assert required_object_conflicts(schema) == conflicts


def test_rewrite_schema_visits_subschemas_without_editing_property_names_or_literals():
    literal = {"required": ["x", "x"]}
    schema = {
        "properties": {"required": {"const": literal}, "examples": {"default": literal}},
        "examples": [literal],
        "allOf": [{"items": {"$defs": {"nested": {"required": ["x", "x"]}}}}],
    }
    original = deepcopy(schema)

    def unique_names(node: dict) -> None:
        if "required" in node:
            node["required"] = list(dict.fromkeys(node["required"]))

    result = rewrite_schema(schema, unique_names, validator=Draft202012Validator)
    assert result["properties"] == original["properties"]
    assert result["examples"] == original["examples"]
    assert result["allOf"][0]["items"]["$defs"]["nested"]["required"] == ["x"]
    assert schema == original
