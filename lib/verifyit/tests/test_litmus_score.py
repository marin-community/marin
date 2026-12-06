# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The registered litmus mode grades with the vendored source scorer at the staged tests boundary.

A grader machine stages the family's scorer below ``tests/scorers`` and the row's extraction and
reward fields as ``contract.json``. These tests stage exactly the bytes a converter ships and grade
through the registered mode, preserving the source extraction and reward rules.
"""

import json
import shutil
from pathlib import Path

from verifyit.grade import Status, grade
from verifyit.spec import LitmusSpec


def staged_answer(workspace: Path, text: str) -> None:
    (workspace / "answer.txt").write_text(text)


def staged_contract(tests: Path, value: dict) -> None:
    (tests / "contract.json").write_text(json.dumps(value))


def test_litmus_scores_the_last_formatted_answer(litmus_staged):
    tests, workspace = litmus_staged
    staged_contract(
        tests,
        {
            "answer_type": "float",
            "expected_answer": 5.0,
            "output_regex": r"\[\[([-\d.]+)\]\]",
            "match": {"rule": "abs_window", "abs_tol": 0.2},
        },
    )
    staged_answer(workspace, "[[0]] corrected to [[5.1]]")
    assert grade(LitmusSpec(), tests, workspace).reward == 1.0
    staged_answer(workspace, "[[5.1]] corrected to [[0]]")
    assert grade(LitmusSpec(), tests, workspace).reward == 0.0
    staged_answer(workspace, "5.0")
    assert grade(LitmusSpec(), tests, workspace).reward == 0.0


def test_litmus_uses_the_rows_declared_wrapper(litmus_staged):
    tests, workspace = litmus_staged
    staged_contract(tests, {"answer_type": "string", "expected_answer": "halibut", "answer_format": "fmt_04"})
    staged_answer(workspace, "[Answer: halibut]")
    assert grade(LitmusSpec(), tests, workspace).reward == 1.0
    staged_answer(workspace, "[Answer: cod]")
    assert grade(LitmusSpec(), tests, workspace).reward == 0.0


def test_litmus_applies_the_rows_tolerance(litmus_staged):
    tests, workspace = litmus_staged
    staged_contract(
        tests, {"answer_type": "float", "expected_answer": 5.0, "match": {"rule": "abs_window", "abs_tol": 0.2}}
    )
    staged_answer(workspace, "((5.15))")
    assert grade(LitmusSpec(), tests, workspace).reward == 1.0
    staged_answer(workspace, "((5.3))")
    assert grade(LitmusSpec(), tests, workspace).reward == 0.0


def test_litmus_reports_a_missing_answer_type_as_an_invalid_task(litmus_staged):
    tests, workspace = litmus_staged
    staged_contract(tests, {"expected_answer": 5.0})
    staged_answer(workspace, "((5.0))")
    verdict = grade(LitmusSpec(), tests, workspace)
    assert verdict.status == Status.INVALID_TASK
    assert "answer_type" in verdict.detail["error"]


def test_litmus_reports_a_malformed_contract_as_an_invalid_task(litmus_staged):
    tests, workspace = litmus_staged
    (tests / "contract.json").write_text("{not json")
    staged_answer(workspace, "((5.0))")
    verdict = grade(LitmusSpec(), tests, workspace)
    assert verdict.status == Status.INVALID_TASK


def test_litmus_reports_a_missing_scorer_as_an_invalid_task(litmus_staged):
    tests, workspace = litmus_staged
    staged_contract(tests, {"answer_type": "float", "expected_answer": 5.0})
    staged_answer(workspace, "((5.0))")
    shutil.rmtree(tests / "scorers")
    verdict = grade(LitmusSpec(), tests, workspace)
    assert verdict.status == Status.INVALID_TASK
    assert "scorer" in verdict.detail["error"]
