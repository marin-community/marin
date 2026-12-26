# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Source-data repairs applied to a Nemotron Ultra blend row before it is converted.

These change what the row says, not how a reply is graded, so they belong with the data rather than
with a grader. Each repair is named for the defect it removes, records the change it made, and is
applied by :func:`repair_blend_row` in a fixed order. A published repaired release will apply the
same function once; until then the component converter applies it per row.
"""

import copy
import json
from collections.abc import Mapping
from typing import Any

from taskcompendium.convert.nemotron_ultra import PLACEHOLDER_FIELD
from taskcompendium.pipeline.models import NormalizationChange

MCQA_AGENTS = frozenset({"mcqa_simple_agent"})
STRUCTURED_OUTPUT_AGENTS = frozenset({"structured_outputs_simple_agent", "structured_outputs_v3_simple_agent"})
GENRM_AGENTS = frozenset({"genrm_simple_agent", "genrm_simple_agent_reasoning_off"})
MCQA_REASONING_ANNOTATION = "\n\n{reasoning effort: efficient}"
ANSWER_SLOT_NAME = "{answer_letter}"
SCHEMA_MAPPING_KEYWORDS = ("$defs", "definitions", "dependentSchemas", "patternProperties", "properties")
SCHEMA_SEQUENCE_KEYWORDS = ("allOf", "anyOf", "oneOf", "prefixItems")
SCHEMA_VALUE_KEYWORDS = (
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
)


def _agent_name(data: Mapping[str, Any]) -> str | None:
    ref = data.get("agent_ref")
    return ref.get("name") if isinstance(ref, Mapping) else None


def _messages(data: dict[str, Any]) -> list[dict[str, Any]]:
    request = data.get("responses_create_params")
    if not isinstance(request, dict):
        return []
    return [item for item in request.get("input", []) if isinstance(item, dict)]


def repair_mcqa_reasoning_annotation(data: dict[str, Any]) -> tuple[dict[str, Any], tuple[NormalizationChange, ...]]:
    """Strip the upstream reasoning-effort annotation the source appends after a question."""
    if _agent_name(data) not in MCQA_AGENTS:
        return data, ()
    changes = []
    messages = _messages(data)
    for index, message in enumerate(messages):
        content = message.get("content")
        if not isinstance(content, str):
            continue
        stripped = content.removesuffix(MCQA_REASONING_ANNOTATION)
        if stripped == content:
            continue
        message["content"] = stripped
        changes.append(
            NormalizationChange(
                field=f"input[{index}].content",
                reason="Remove the trailing reasoning-effort annotation from the question",
                original=content,
                replacement=stripped,
            )
        )
    return data, tuple(changes)


def repair_mcqa_answer_slot(data: dict[str, Any]) -> tuple[dict[str, Any], tuple[NormalizationChange, ...]]:
    """Show the answer slot as ``{X}`` where a template leaves its name ``{answer_letter}``."""
    if _agent_name(data) not in MCQA_AGENTS:
        return data, ()
    changes = []
    messages = _messages(data)
    for index, message in enumerate(messages):
        content = message.get("content")
        if not isinstance(content, str) or ANSWER_SLOT_NAME not in content:
            continue
        replaced = content.replace(ANSWER_SLOT_NAME, "{X}")
        message["content"] = replaced
        changes.append(
            NormalizationChange(
                field=f"input[{index}].content",
                reason="Show the answer slot as {X}, as the same template does in stem_mcqa, instead of its name",
                original=content,
                replacement=replaced,
            )
        )
    return data, tuple(changes)


def _deduplicate_required_fields(value: Any) -> bool:
    """Remove repeated JSON Schema ``required`` names and report whether any list changed."""
    changed = False
    if isinstance(value, dict):
        required = value.get("required")
        if isinstance(required, list) and all(isinstance(field, str) for field in required):
            unique = list(dict.fromkeys(required))
            if unique != required:
                value["required"] = unique
                changed = True
        for keyword in SCHEMA_MAPPING_KEYWORDS:
            child = value.get(keyword)
            if isinstance(child, dict):
                for schema in child.values():
                    changed = _deduplicate_required_fields(schema) or changed
        for keyword in SCHEMA_SEQUENCE_KEYWORDS:
            child = value.get(keyword)
            if isinstance(child, list):
                for schema in child:
                    changed = _deduplicate_required_fields(schema) or changed
        for keyword in SCHEMA_VALUE_KEYWORDS:
            child = value.get(keyword)
            if isinstance(child, dict):
                changed = _deduplicate_required_fields(child) or changed
    return changed


def repair_structured_schema_required(
    data: dict[str, Any],
) -> tuple[dict[str, Any], tuple[NormalizationChange, ...]]:
    """Remove repeated names from a structured-output schema's ``required`` lists."""
    if _agent_name(data) not in STRUCTURED_OUTPUT_AGENTS:
        return data, ()
    schema_str = data.get("schema_str")
    if not isinstance(schema_str, str):
        return data, ()
    try:
        schema = json.loads(schema_str)
    except json.JSONDecodeError:
        return data, ()
    if not _deduplicate_required_fields(schema):
        return data, ()
    repaired = json.dumps(schema, ensure_ascii=False, sort_keys=True)
    data["schema_str"] = repaired
    return data, (
        NormalizationChange(
            field="schema_str",
            reason="Remove repeated names from JSON Schema required lists",
            original=schema_str,
            replacement=repaired,
        ),
    )


def repair_genrm_empty_user_turns(data: dict[str, Any]) -> tuple[dict[str, Any], tuple[NormalizationChange, ...]]:
    """Remove an empty interior user turn that carries no evaluation context."""
    if _agent_name(data) not in GENRM_AGENTS:
        return data, ()
    changes = []
    messages = _messages(data)
    retained = []
    for index, message in enumerate(messages):
        is_empty_interior_user = (
            index < len(messages) - 1
            and message.get("role") == "user"
            and isinstance(message.get("content"), str)
            and not message["content"].strip()
        )
        if is_empty_interior_user:
            changes.append(
                NormalizationChange(
                    field=f"input[{index}]",
                    reason="Remove an empty interior user turn that carries no evaluation context",
                    original=json.dumps(message, ensure_ascii=False),
                    replacement="Removed",
                )
            )
            continue
        retained.append(message)
    if changes:
        data["responses_create_params"]["input"] = retained
    return data, tuple(changes)


REPAIRS = (
    repair_mcqa_reasoning_annotation,
    repair_mcqa_answer_slot,
    repair_structured_schema_required,
    repair_genrm_empty_user_turns,
)


def repair_blend_row(data: dict[str, Any]) -> tuple[dict[str, Any], tuple[NormalizationChange, ...]]:
    """Apply every repair, in order, to a copy of the row."""
    repaired = copy.deepcopy(data)
    changes: list[NormalizationChange] = []
    for repair in REPAIRS:
        repaired, applied = repair(repaired)
        changes.extend(applied)
    assert not repaired.get(PLACEHOLDER_FIELD) or isinstance(repaired[PLACEHOLDER_FIELD], dict)
    return repaired, tuple(changes)
