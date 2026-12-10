# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Mode arc_grid: ARC-AGI-2 grid extraction and strict integer-cell exact match.

Extraction follows ``parse_and_validate_json`` in ARC Prize's ``utils/parsing.py``
(arcprize/arc-agi-benchmarking, MIT, at 78f2d3eacb86587d1438ab14f08fb56811eb1f1c): the first
``\\boxed{...}`` holding a JSON list of lists, else the last bracketed JSON value in the response if
it is a non-empty list of lists.
"""

import json
import re
from pathlib import Path

from verifyit.grade import (
    InvalidTask,
    Reward,
    empty_output_policy,
    read_output,
    scored,
    validate_positive_weight,
)
from verifyit.spec import ArcGridSpec

BOXED = re.compile(r"\\boxed\{(.*?)\}", re.DOTALL)
CLOSING_TO_OPENING = {"]": "[", "}": "{"}
MAX_GRID_SIDE = 30
INVALID_ARC_GRID_MESSAGE = f"ARC-AGI-2 expected grid must be rectangular, 1-{MAX_GRID_SIDE} cells per side, integers 0-9"


def is_arc_grid(value: object, *, sequence_types: type | tuple[type, ...] = list) -> bool:
    """ARC cells are JSON integers 0-9; Python bool and integral floats are not cells."""
    return (
        isinstance(value, sequence_types)
        and 1 <= len(value) <= MAX_GRID_SIDE
        and isinstance(value[0], sequence_types)
        and 1 <= len(value[0]) <= MAX_GRID_SIDE
        and all(
            isinstance(row, sequence_types)
            and len(row) == len(value[0])
            and all(type(cell) is int and 0 <= cell <= 9 for cell in row)
            for row in value
        )
    )


def _list_of_lists(value: object) -> bool:
    return isinstance(value, list) and all(isinstance(row, list) for row in value)


def _boxed_grid(response: str) -> list | None:
    match = BOXED.search(response)
    if match is None:
        return None
    try:
        value = json.loads(match.group(1).strip())
    except json.JSONDecodeError:
        return None
    return value if _list_of_lists(value) else None


def _backscan_grid(response: str) -> list | None:
    end = max(response.rfind("]"), response.rfind("}"))
    if end == -1:
        return None
    closing = response[end]
    opening = CLOSING_TO_OPENING[closing]
    depth = 1
    for start in range(end - 1, -1, -1):
        if response[start] == closing:
            depth += 1
        elif response[start] == opening:
            depth -= 1
            if depth == 0:
                break
    else:
        return None
    try:
        value = json.loads(response[start : end + 1])
    except json.JSONDecodeError:
        return None
    return value if value and _list_of_lists(value) else None


def extract_grid(response: str) -> list | None:
    """The reference harness's grid for ``response``, or None when neither parser finds one."""
    boxed = _boxed_grid(response)
    return boxed if boxed is not None else _backscan_grid(response)


def validate_arc_grid(spec: ArcGridSpec) -> None:
    empty_output_policy(spec)
    if not is_arc_grid(spec.expected, sequence_types=(list, tuple)):
        raise InvalidTask(INVALID_ARC_GRID_MESSAGE)
    validate_positive_weight(spec.weight, "arc_grid weight")


def grade_arc_grid_candidate(spec: ArcGridSpec, candidate: str) -> Reward:
    """Extract the candidate grid like ARC Prize's reference harness and require exact equality."""
    validate_arc_grid(spec)
    weights = {"accuracy": spec.weight}
    extracted = extract_grid(candidate)
    if extracted is None:
        return scored(0.0, reason="no_grid", metric_weights=weights)
    if not is_arc_grid(extracted):
        return scored(0.0, reason="invalid_candidate_grid", metric_weights=weights)
    expected = [list(row) for row in spec.expected]
    if extracted == expected:
        return scored(1.0, extracted=extracted, metric_weights=weights)
    return scored(0.0, reason="grid_mismatch", extracted=extracted, metric_weights=weights)


def grade(spec: ArcGridSpec, tests_dir: Path, workspace: Path) -> Reward:
    validate_arc_grid(spec)
    text = read_output(spec, workspace)
    if text is None:
        return scored(0.0, reason="no_output", metric_weights={"accuracy": spec.weight})
    return grade_arc_grid_candidate(spec, text)
