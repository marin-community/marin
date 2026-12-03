# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""ARC-AGI grid and transform verifiers ported from NVIDIA NeMo Gym."""

from __future__ import annotations

import json
import re
from typing import Any

from local_sandbox import ExecutionResult, LocalSandbox
from skyrl_gym.envs.nemotron_ultra.answer_extraction import final_answer_text, last_boxed_answer
from verifyit.modes.extract import unwrap_fence

EXECUTION_MARKER = "arc-transform-started\n"
RESULT_PREFIX = "arc-transform-result: "

TRANSFORM_WRAPPER = """\
import contextlib as _arc_contextlib
import json
import sys as _arc_sys

import numpy as _arc_numpy

def _arc_numpy_to_json(value):
    if isinstance(value, (_arc_numpy.ndarray, _arc_numpy.generic)) and value.dtype.kind in "biufO":
        return value.tolist()
    raise TypeError(f"Unsupported transform output type: {{type(value).__name__}}")

_arc_stdout = _arc_sys.stdout
with _arc_contextlib.redirect_stdout(_arc_sys.stderr):
    exec({code!r})
    _arc_transform = transform
    _arc_stdout.write({execution_marker!r})
    _arc_stdout.flush()
    _arc_result = _arc_transform({input_grid!r})
    _arc_json = json.dumps(_arc_result, default=_arc_numpy_to_json, allow_nan=False)
_arc_stdout.write({result_prefix!r} + _arc_json)
"""


def _valid_grid(value: Any) -> bool:
    return (
        isinstance(value, list)
        and bool(value)
        and isinstance(value[0], list)
        and bool(value[0])
        and all(isinstance(row, list) and len(row) == len(value[0]) for row in value)
        and all(type(cell) is int and 0 <= cell <= 9 for row in value for cell in row)
    )


def parse_grid(text: str) -> list[list[int]] | None:
    """Match NVIDIA Board.from_text with the integer color palette."""
    text = unwrap_fence(final_answer_text(text)).strip()
    boxed = last_boxed_answer(text)
    if boxed is not None:
        text = boxed
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        pass
    else:
        if _valid_grid(value):
            return value
    rows = []
    for line in text.strip().splitlines():
        line = line.strip()
        if not re.fullmatch(r"[0-9\s]+", line):
            return None
        cells = line.split() if " " in line or "\t" in line else list(line)
        rows.append([int(cell) for cell in cells])
    return rows if _valid_grid(rows) else None


def _extract_python(text: str) -> str | None:
    text = final_answer_text(text)
    blocks = re.findall(r"```python\s*\n(.*?)```", text, re.DOTALL)
    if blocks:
        return blocks[-1].strip()
    blocks = re.findall(r"```\s*\n(.*?)```", text, re.DOTALL)
    if blocks:
        return blocks[-1].strip()
    return text.strip() if "def transform" in text else None


def _execute_python(
    code: str, input_grid: list[list[int]], timeout_seconds: int, sandbox: LocalSandbox
) -> ExecutionResult:
    return sandbox.execute(
        TRANSFORM_WRAPPER.format(
            code=code, input_grid=input_grid, execution_marker=EXECUTION_MARKER, result_prefix=RESULT_PREFIX
        ),
        timeout_seconds=timeout_seconds,
    )


def _returned_grid(execution: ExecutionResult) -> list[list[int]] | None:
    if execution.exit_code != 0 or execution.stdout_truncated:
        return None
    payload = execution.stdout.removeprefix(EXECUTION_MARKER)
    if not payload.startswith(RESULT_PREFIX):
        return None
    try:
        value = json.loads(payload.removeprefix(RESULT_PREFIX))
    except (ValueError, RecursionError):
        return None
    return value if _valid_grid(value) else None


def grade_transductive_arc(text: str, record: dict[str, Any]) -> tuple[float, dict[str, Any]]:
    predicted = parse_grid(text)
    correct = predicted is not None and predicted == record["expected_output"]
    return float(correct), {
        "agent_mode": "transductive",
        "extraction_successful": predicted is not None,
        "exact_match": correct,
        "predicted_output": predicted,
    }


def grade_inductive_arc(
    text: str,
    record: dict[str, Any],
    *,
    sandbox: LocalSandbox,
    python_timeout_seconds: int = 30,
) -> tuple[float, dict[str, Any]]:
    code = _extract_python(text)
    diagnostics: dict[str, Any] = {
        "agent_mode": "inductive",
        "extracted": bool(code),
        "executed": False,
        "stderr_tail": "",
    }
    predicted = None
    if code:
        execution = _execute_python(code, record["test_input"], python_timeout_seconds, sandbox)
        executed = execution.stdout.startswith(EXECUTION_MARKER)
        if executed:
            predicted = _returned_grid(execution)
        diagnostics.update(
            executed=executed,
            process_status="timeout" if execution.exit_code is None else "completed",
            exit_code=execution.exit_code,
            stderr_tail=execution.stderr_tail,
        )
    correct = predicted is not None and predicted == record["expected_output"]
    return float(correct), {
        **diagnostics,
        "valid_grid": predicted is not None,
        "exact_match": correct,
    }
