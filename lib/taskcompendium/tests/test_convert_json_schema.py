# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import pytest
from verifyit.spec import JsonSchemaSpec, SchemaResponse

from taskcompendium.convert.json_schema import required_object_conflicts
from taskcompendium.models import verifyit_conversation_file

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


def test_a_spec_that_reads_the_conversation_declares_the_staged_file():
    document = JsonSchemaSpec()
    assert verifyit_conversation_file(document) is None
    tool_call = JsonSchemaSpec(response=SchemaResponse.TOOL_CALL, conversation="conversation.json")
    assert verifyit_conversation_file(tool_call) == "conversation.json"
