# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Compare a submitted JSON value with a private reference and its numeric type policy."""

import json
from pathlib import Path

from verifyit.grade import InvalidTask, Reward, empty_output_policy, read_output, scored
from verifyit.json_comparison import JsonValue, json_values_equal
from verifyit.json_objects import unique_object
from verifyit.spec import StructuredExactSpec


def validate_structured_exact(spec: StructuredExactSpec) -> None:
    empty_output_policy(spec)
    try:
        json.dumps(spec.expected, allow_nan=False)
    except (ValueError, TypeError) as error:
        raise InvalidTask("Structured reference must contain finite JSON values") from error


def grade_structured_exact_candidate(spec: StructuredExactSpec, candidate: JsonValue) -> Reward:
    validate_structured_exact(spec)
    return scored(
        float(
            json_values_equal(
                spec.expected,
                candidate,
                numeric_types=spec.numeric_types,
                string_policy=spec.string_policy,
                string_policy_keys=spec.string_policy_keys,
            )
        )
    )


def grade(spec: StructuredExactSpec, _tests_dir: Path, workspace: Path) -> Reward:
    validate_structured_exact(spec)
    text = read_output(spec, workspace)
    if text is None:
        return scored(0.0, reason="no_output")
    try:
        candidate = json.loads(text, object_pairs_hook=unique_object)
    except (ValueError, RecursionError):
        # The decoder raises RecursionError for nesting deeper than the interpreter's limit.
        return scored(0.0, reason="invalid_json")
    return grade_structured_exact_candidate(spec, candidate)
