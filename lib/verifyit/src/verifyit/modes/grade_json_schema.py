# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Mode json-schema: an answer document, or one typed tool call's payload, must validate.

``format`` says how the candidate document is read: JSON, YAML, TOML, XML or CSV. XML and CSV are
text-only formats, so their leaf values are coerced to the schema's declared scalar types before
validation. ``response=tool_call`` grades the payload of exactly one call in the task's staged
conversation instead of reading the answer file.

The schema is task data, so a missing file or one the metaschema rejects raises ``InvalidTask``.
Everything the candidate controls -- a document that does not parse, a call that is missing or
ambiguous, a constraint it violates -- scores 0.0 with the reason in the detail.
"""

import csv
import datetime
import io
import json
import math
from pathlib import Path, PurePosixPath
from typing import Any

import xmltodict
import yaml
from jsonschema.exceptions import SchemaError
from jsonschema.validators import validator_for

from verifyit.compat import tomllib
from verifyit.file_ops.read import read_text
from verifyit.grade import InvalidTask, Reward, empty_output_policy, read_output, scored
from verifyit.modes.extract import unwrap_fence
from verifyit.spec import JsonSchemaSpec, SchemaFormat, SchemaResponse

TOOL_ARGUMENTS_PARSE_ERROR = "tool_arguments_parse_error"
"""The reply's tool-call arguments are not a JSON object."""


def stringify_dates(node: Any) -> Any:
    """YAML and TOML parse dates and times into objects; a schema saying ``type: string`` expects text."""
    if isinstance(node, dict):
        return {key: stringify_dates(value) for key, value in node.items()}
    if isinstance(node, list):
        return [stringify_dates(value) for value in node]
    if isinstance(node, datetime.date | datetime.time):
        return node.isoformat()
    return node


def has_nonfinite_number(node: Any) -> bool:
    """JSON numbers must be finite, including inside nested candidate values."""
    if isinstance(node, float):
        return not math.isfinite(node)
    if isinstance(node, dict):
        return any(has_nonfinite_number(value) for value in node.values())
    if isinstance(node, list):
        return any(has_nonfinite_number(value) for value in node)
    return False


BOOLEAN_TRUE = frozenset({"true", "1"})
BOOLEAN_FALSE = frozenset({"false", "0"})


def coerce_scalar(value: Any, target_type: str | list[str]) -> Any:
    """Coerce one text leaf to the declared scalar type, keeping a value it cannot convert.

    A union type with ``null`` maps an empty value to ``None``; a union otherwise takes the first
    member that converts, and any other value stays as text so validation reports it.
    """
    if isinstance(target_type, list):
        if (value is None or value == "") and "null" in target_type:

            return None
        for member in target_type:
            if member == "null":
                continue
            converted = coerce_scalar(value, member)
            if not isinstance(converted, str) or member == "string":
                return converted
        return value
    if value is None:
        return "" if target_type == "string" else value
    if not isinstance(value, str):
        return value
    if target_type == "integer":
        try:
            return int(value)
        except ValueError:
            return value
    if target_type == "number":
        try:
            return float(value)
        except ValueError:
            return value
    if target_type == "boolean" and value.lower() in BOOLEAN_TRUE | BOOLEAN_FALSE:
        return value.lower() in BOOLEAN_TRUE
    return value


def coerce_xml(node: Any, schema: dict) -> Any:
    """Coerce xmltodict's string leaves to the schema's declared types.

    xmltodict parses every leaf as text and wraps mixed content in ``#text`` members. A value that
    cannot be converted stays as written, so validation reports it instead of the coercion.
    """
    if not isinstance(schema, dict) or "type" not in schema:
        return node
    schema_type = schema["type"]
    if schema_type == "object" and isinstance(node, dict):
        properties = schema.get("properties", {})
        return {key: coerce_xml(value, properties[key]) if key in properties else value for key, value in node.items()}
    if schema_type == "array":
        items = schema.get("items")
        if isinstance(node, dict) and len(node) == 1 and not _property_of(items, next(iter(node))):
            # A single repeated element's children are the item's own properties, not a wrapper.
            node = next(iter(node.values()))
        if not isinstance(node, list):
            node = [] if node is None else [node]
        return [coerce_xml(item, items if isinstance(items, dict) else {}) for item in node]
    if isinstance(node, dict) and set(node) == {"#text"}:
        node = node["#text"]
    return coerce_scalar(node, schema_type)


def coerce_csv(rows: list[dict[str, str]], schema: dict) -> list[dict[str, Any]]:
    """Coerce CSV cells to the column types the row schema declares.

    A boolean subschema or a non-object row schema declares no column type, so its cells stay text.
    """
    item_schema = schema.get("items", schema)
    properties = item_schema.get("properties", {}) if isinstance(item_schema, dict) else {}
    if not isinstance(properties, dict):
        properties = {}
    return [{key: coerce_scalar(value, _column_type(properties.get(key))) for key, value in row.items()} for row in rows]


def _column_type(subschema: Any) -> Any:
    """The declared type of one column, or ``string`` when the subschema declares none."""
    return subschema.get("type", "string") if isinstance(subschema, dict) else "string"


def _property_of(subschema: Any, key: str) -> bool:
    """Whether ``key`` is a declared property of the object subschema."""
    if not isinstance(subschema, dict):
        return False
    properties = subschema.get("properties")
    return isinstance(properties, dict) and key in properties


def load_schema(path: Path) -> dict:
    """The JSON Schema at ``path``. Raises ``InvalidTask`` when it is absent or not a schema."""
    if not path.is_file():
        raise InvalidTask(f"schema file not found: {path}")
    return parse_schema(read_text(path), str(path))


def parse_schema(text: str, name: str) -> dict:
    """The JSON Schema in ``text``, read from the file ``name``. Raises ``InvalidTask`` for a non-schema."""
    try:
        schema = json.loads(text)
    except (ValueError, RecursionError) as error:
        raise InvalidTask(f"schema file {name} is not JSON: {error}") from error
    if not isinstance(schema, dict):
        raise InvalidTask(f"schema file {name} must hold a JSON object")
    try:
        if has_nonfinite_number(schema):
            raise InvalidTask(f"schema file {name} contains a nonfinite number")
        validator_for(schema).check_schema(schema)
    except RecursionError as error:
        raise InvalidTask(f"schema file {name} exceeds nesting limit") from error
    except SchemaError as error:
        raise InvalidTask(f"schema file {name} is not a valid JSON Schema: {error.message}") from error
    return schema


def parse_candidate(text: str, candidate_format: SchemaFormat) -> Any:
    """The candidate document. Raises when it does not parse."""
    if candidate_format is SchemaFormat.JSON:
        return json.loads(text)
    if candidate_format is SchemaFormat.TOML:
        return stringify_dates(tomllib.loads(text))
    if candidate_format is SchemaFormat.XML:
        return xmltodict.parse(text)
    if candidate_format is SchemaFormat.CSV:
        rows = list(csv.DictReader(io.StringIO(text)))
        if not rows:
            raise ValueError("CSV has no data rows")
        if any(None in row or None in row.values() for row in rows):
            raise ValueError("CSV row does not match the header")
        return rows
    document = yaml.safe_load(text)
    if document is None:
        raise ValueError("YAML document is empty")
    return stringify_dates(document)


def grade_json_schema_candidate(schema: dict, instance: Any) -> Reward:
    """Validate an already decoded candidate against a JSON Schema."""
    try:
        if has_nonfinite_number(schema):
            raise InvalidTask("schema contains a nonfinite number")
        validator_class = validator_for(schema)
        validator_class.check_schema(schema)
    except RecursionError as error:
        raise InvalidTask("schema exceeds nesting limit") from error
    except SchemaError as error:
        raise InvalidTask(f"invalid JSON Schema: {error.message}") from error
    try:
        if has_nonfinite_number(instance):
            return scored(0.0, reason="nonfinite_number")
        # pyrefly: ignore[bad-instantiation, missing-argument]  # validator_for returns a concrete validator.
        validator = validator_class(schema)
        errors = sorted(validator.iter_errors(instance), key=lambda error: [str(part) for part in error.path])
    except RecursionError:
        return scored(0.0, reason="candidate_nesting_limit")
    if not errors:
        return scored(1.0, reason="valid")
    first = errors[0]
    return scored(
        0.0,
        reason="schema_violation",
        errors=len(errors),
        path="/".join(str(part) for part in first.path),
        error=first.message,
    )


def grade_json_document(schema: dict, candidate_format: SchemaFormat, text: str) -> Reward:
    """Parse a document and return the full schema verdict with diagnostics."""
    try:
        instance = parse_candidate(unwrap_fence(text), candidate_format)
    except (ValueError, yaml.YAMLError, RecursionError, xmltodict.expat.ExpatError, csv.Error) as error:
        return scored(0.0, reason="parse_error", error=str(error))
    if candidate_format is SchemaFormat.XML:
        instance = coerce_xml(instance, schema)
    elif candidate_format is SchemaFormat.CSV:
        instance = coerce_csv(instance, schema)
    return grade_json_schema_candidate(schema, instance)


def _load_conversation(spec: JsonSchemaSpec, tests_dir: Path) -> list[Any]:
    path = tests_dir / spec.conversation
    if not path.is_file():
        raise InvalidTask(f"conversation not found: {path}")
    try:
        conversation = json.loads(read_text(path))
    except ValueError as error:
        raise InvalidTask(f"conversation is not JSON: {error}") from error
    if not isinstance(conversation, list) or not conversation:
        raise InvalidTask("conversation must be a nonempty list of messages")
    return conversation


def _tool_payload(spec: JsonSchemaSpec, conversation: list[Any]) -> tuple[Any, str | None]:
    """The payload of the reply's single tool call, or a scored-zero reason."""
    message = conversation[-1]
    if not isinstance(message, dict) or message.get("role") != "assistant":
        return None, "conversation_does_not_end_with_reply"
    calls = message.get("tool_calls") or []
    if not calls:
        return None, "missing_tool_call"
    if len(calls) > 1:
        return None, "multiple_tool_calls"
    call = calls[0] if isinstance(calls[0], dict) else {}
    function = call.get("function") or {}
    if spec.tool and function.get("name") != spec.tool:
        return None, "wrong_tool_name"
    arguments = function.get("arguments")
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except (ValueError, RecursionError):
            return None, TOOL_ARGUMENTS_PARSE_ERROR
    if not isinstance(arguments, dict):
        return None, TOOL_ARGUMENTS_PARSE_ERROR
    if spec.payload_key:
        if spec.payload_key not in arguments:
            return None, "missing_tool_payload_key"
        arguments = arguments[spec.payload_key]
    return arguments, None


def validate_json_schema(spec: JsonSchemaSpec) -> None:
    """Validate an in-process contract whose schema is a tests-directory resource."""
    empty_output_policy(spec)
    schema = PurePosixPath(spec.schema)
    if not isinstance(spec.format, SchemaFormat):
        raise InvalidTask("json-schema format must be json, yaml, toml, xml or csv")
    if not isinstance(spec.response, SchemaResponse):
        raise InvalidTask("json-schema response must be document or tool_call")
    if not spec.schema or schema.is_absolute() or ".." in schema.parts:
        raise InvalidTask("json-schema schema must be a path under the tests directory")
    if not isinstance(spec.tool, str) or not isinstance(spec.payload_key, str) or not isinstance(spec.conversation, str):
        raise InvalidTask("json-schema tool fields must be strings")
    if spec.response is SchemaResponse.TOOL_CALL:
        conversation = PurePosixPath(spec.conversation)
        if not spec.conversation or conversation.is_absolute() or ".." in conversation.parts:
            raise InvalidTask("tool-call grading requires a conversation path under the tests directory")
    elif spec.tool or spec.payload_key or spec.conversation:
        raise InvalidTask("tool and conversation fields require response = 'tool_call'")


def validate_json_schema_in_process(spec: JsonSchemaSpec) -> None:
    """Validate the contract of an in-process grader, which cannot read a staged conversation."""
    validate_json_schema(spec)
    if spec.response is SchemaResponse.TOOL_CALL:
        raise InvalidTask("tool-call grading reads the staged conversation and needs a grader placement")


def grade_json_resource_candidate(spec: JsonSchemaSpec, text: str, schema_data: bytes) -> Reward:
    """Grade document text against a schema supplied as UTF-8 resource bytes."""
    if spec.response is SchemaResponse.TOOL_CALL:
        raise InvalidTask("tool-call grading reads the conversation, not a document resource")
    try:
        schema_text = schema_data.decode()
    except UnicodeDecodeError as error:
        raise InvalidTask(f"schema file {spec.schema} is not UTF-8") from error
    return grade_json_document(parse_schema(schema_text, spec.schema), spec.format, text)


def grade(spec: JsonSchemaSpec, tests_dir: Path, workspace: Path) -> Reward:
    validate_json_schema(spec)
    schema = load_schema(tests_dir / spec.schema)
    if spec.response is SchemaResponse.TOOL_CALL:
        payload, reason = _tool_payload(spec, _load_conversation(spec, tests_dir))
        if reason is not None:
            return scored(0.0, reason=reason)
        return grade_json_schema_candidate(schema, payload)
    text = read_output(spec, workspace)
    if text is None:
        return scored(0.0, reason="no_output")
    return grade_json_document(schema, spec.format, text)
