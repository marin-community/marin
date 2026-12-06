# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Mode cascade grades a NeMo Cascade-2 terminal answer with its source scorer.

The task stages the row's grading fields as ``contract.json`` below ``tests/``; the spec names
that file. These tests grade through the registered mode, preserving each agent's original
parsing and reward. Scorer modules the local environment does not carry skip the same way the
grader-image-only modules in task_curation's scorer tests do.
"""

import importlib.util
import json
from pathlib import Path

import pytest
from verifyit.grade import Status, grade
from verifyit.spec import CascadeSpec

pytest.importorskip("pydantic", reason="the cascade mode's MCQA record needs pydantic")
for _module in ("math_verify", "xmltodict", "openapi_schema_validator"):
    if importlib.util.find_spec(_module) is None:
        pytest.skip(f"Cascade scorer module absent locally: {_module}", allow_module_level=True)


@pytest.fixture
def staged(tmp_path: Path):
    """A staged tests directory and the agent's workspace."""
    tests = tmp_path / "tests"
    tests.mkdir()
    workspace = tmp_path / "app"
    workspace.mkdir()
    return tests, workspace


def staged_answer(workspace: Path, text: str) -> None:
    (workspace / "answer.txt").write_text(text)


def staged_contract(tests: Path, value: dict) -> None:
    (tests / "contract.json").write_text(json.dumps(value))


def test_cascade_grades_a_boxed_mcqa_choice(staged):
    tests, workspace = staged
    staged_contract(
        tests,
        {
            "agent_ref": {"name": "mcqa_simple_agent"},
            "options": [{"A": "Ash"}, {"B": "Birch"}],
            "expected_answer": "B",
        },
    )
    staged_answer(workspace, "The answer is \\boxed{B}.")
    assert grade(CascadeSpec(), tests, workspace).reward == 1.0
    staged_answer(workspace, "The answer is \\boxed{A}.")
    assert grade(CascadeSpec(), tests, workspace).reward == 0.0


def test_cascade_checks_a_json_schema_reply(staged):
    tests, workspace = staged
    staged_contract(
        tests,
        {
            "agent_ref": {"name": "structured_outputs_simple_agent"},
            "schema_type": "json",
            "schema_str": json.dumps(
                {"type": "object", "properties": {"count": {"type": "integer"}}, "required": ["count"]}
            ),
        },
    )
    staged_answer(workspace, '{"count": 2}')
    assert grade(CascadeSpec(), tests, workspace).reward == 1.0
    staged_answer(workspace, '{"count": "two"}')
    assert grade(CascadeSpec(), tests, workspace).reward == 0.0


def test_cascade_scores_a_boxed_math_reply(staged):
    tests, workspace = staged
    staged_contract(tests, {"agent_ref": {"name": "math_with_judge_simple_agent"}, "expected_answer": "\\frac{1}{2}"})
    staged_answer(workspace, "Therefore \\boxed{0.5}.")
    assert grade(CascadeSpec(), tests, workspace).reward == 1.0
    staged_answer(workspace, "Therefore \\boxed{0.25}.")
    assert grade(CascadeSpec(), tests, workspace).reward == 0.0


def test_cascade_reports_an_unsupported_agent_as_an_invalid_task(staged):
    tests, workspace = staged
    staged_contract(tests, {"agent_ref": {"name": "workplace_assistant_simple_agent"}})
    staged_answer(workspace, "anything")
    verdict = grade(CascadeSpec(), tests, workspace)
    assert verdict.reward == 0.0
    assert verdict.status == Status.INVALID_TASK
    assert "unsupported Cascade terminal grader" in verdict.detail["error"]


def test_cascade_reports_a_missing_contract_field_as_an_invalid_task(staged):
    tests, workspace = staged
    staged_contract(tests, {"agent_ref": {"name": "math_with_judge_simple_agent"}})
    staged_answer(workspace, "\\boxed{0.5}")
    verdict = grade(CascadeSpec(), tests, workspace)
    assert verdict.status == Status.INVALID_TASK
    assert "expected_answer" in verdict.detail["error"]


def test_cascade_reports_a_malformed_contract_as_an_invalid_task(staged):
    tests, workspace = staged
    (tests / "contract.json").write_text("{not json")
    staged_answer(workspace, "\\boxed{A}")
    verdict = grade(CascadeSpec(), tests, workspace)
    assert verdict.status == Status.INVALID_TASK
