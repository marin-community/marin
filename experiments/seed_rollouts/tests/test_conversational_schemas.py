# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from experiments.seed_rollouts.autobalance.conversational_schemas import SchemaIssue, schema_issue


def test_nested_missing_tool_reference_stays_held():
    schema = {"type": "object", "properties": {"sample": {"$ref": "#/definitions/Missing"}}}

    assert schema_issue(schema) == SchemaIssue.UNRESOLVED_REFERENCE
    assert schema_issue({**schema, "definitions": {"Missing": {"type": "string"}}}) is None


def test_schema_references_preserve_pointer_escapes_and_property_names():
    schema = {
        "$defs": {"a/b": {"type": "string"}},
        "properties": {"oneOf": {"$ref": "#/$defs/a~1b"}, "$ref": {"type": "integer"}},
    }

    assert schema_issue(schema) is None
    assert schema_issue({"properties": {"field": {"oneOf": [{"type": "string"}, {"type": "integer"}]}}}) == (
        SchemaIssue.ONE_OF
    )


def test_external_schema_does_not_require_network_resolution():
    assert schema_issue({"$ref": "https://example.org/schema.json"}) == SchemaIssue.UNRESOLVED_REFERENCE
