# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The repaired contracts accept independent implementations and reject the shipped oracles."""

import json
import sys
from dataclasses import replace
from pathlib import Path

import pytest
from taskcompendium.models import VerifyitGrader, verifyit_spec
from taskcompendium.pipeline.models import ImportRejection
from taskcompendium.runtime.resources import resource_bytes
from verifyit.modes.grade_pytest import grade
from verifyit.spec import PytestSpec

from experiments.post_training.task_curation.datasets.tasktrove import pymethods_large_repair as repair
from experiments.post_training.task_curation.tests.conversion import convert_row, converted_task, tasktrove_row

PROMPTS = json.loads((Path(__file__).with_name("fixtures") / "pymethods_large_repair.json").read_text())
RECIPE = repair.repaired_source().config
assert RECIPE is not None

PATTERN_SOLUTION = """\
def generate_pattern(n):
    return "\\n".join(
        "".join(str(value) for value in range(n, end - 1, -1))
        for end in range(n + 1)
    ) if n > 0 else ""
"""
OLD_PATTERN = """\
def generate_pattern(n):
    return "\\n".join("".join(str(i) for i in range(n, j, -1)) for j in range(n - 1, -1, -1))
"""
ZONE_SOLUTION = """\
def can_build_recreational_zone(arr, n):
    def has_two_lower(values):
        smallest = [float("inf"), float("inf")]
        for value in values:
            yield value > smallest[1]
            smallest = sorted([*smallest, value])[:2]

    from_right = list(has_two_lower(reversed(arr)))
    return any(left and right for left, right in zip(has_two_lower(arr), reversed(from_right)))
"""
OLD_ZONE = """\
def can_build_recreational_zone(arr, n):
    middle = -10**9
    stack = []
    for height in reversed(arr):
        if height < middle:
            return True
        while stack and height > stack[-1]:
            middle = stack.pop()
        stack.append(height)
    return False
"""


def archived_task(task_id: str, *, instruction_suffix: bytes = b"") -> dict:
    return tasktrove_row(
        {
            "instruction.md": PROMPTS[task_id].encode() + instruction_suffix,
            "environment/Dockerfile": b"FROM python:3.10-slim\nWORKDIR /app\n",
        },
        path=task_id,
    )


@pytest.mark.parametrize(
    ("task_id", "correct", "old_oracle"),
    [
        ("pymethods2test-0724", ZONE_SOLUTION, OLD_ZONE),
        ("pymethods2test-1573", PATTERN_SOLUTION, OLD_PATTERN),
    ],
)
def test_repaired_contract_grades_the_documented_behavior(tmp_path, monkeypatch, task_id, correct, old_oracle):
    task = converted_task(RECIPE, archived_task(task_id))
    assert isinstance(task.grader, VerifyitGrader)
    spec = verifyit_spec(task.grader)
    assert isinstance(spec, PytestSpec)

    workspace, tests = tmp_path / "app", tmp_path / "tests"
    workspace.mkdir()
    tests.mkdir()
    for resource in task.resources.verifier:
        (tests / resource.path).write_bytes(resource_bytes(resource))
    spec = replace(
        spec,
        paths=tuple(str(tests / Path(path).name) for path in spec.paths),
        python=sys.executable,
        workspace=str(workspace),
    )
    monkeypatch.setenv("PYTEST_DISABLE_PLUGIN_AUTOLOAD", "1")

    reference = repair.reference_submission(task)
    submission = workspace / "solution.py"
    for candidate, expected in (
        (correct.encode(), 1.0),
        (reference.files[repair.SUBMISSION_PATH], 1.0),
        (old_oracle.encode(), 0.0),
        (b"", 0.0),
    ):
        submission.write_bytes(candidate)
        result = grade(spec, tests, workspace)
        assert result.reward == expected, result


def test_repaired_contract_refuses_a_changed_prompt():
    updated = archived_task("pymethods2test-1573", instruction_suffix=b"\nNew contract.")
    result = convert_row(RECIPE, updated)
    assert isinstance(result, ImportRejection)
    assert result.reason == "unreviewed_contract"
