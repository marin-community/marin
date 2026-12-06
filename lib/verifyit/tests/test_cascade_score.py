# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The registered cascade mode grades with the vendored source scorers at the staged tests boundary.

A grader machine stages the family's scorers below ``tests/scorers`` and the row's grading fields as
``contract.json``. These tests stage exactly the bytes a converter ships and grade through the
registered mode, preserving each agent's original parsing and reward. Scorer modules the test
environment does not carry skip the same way the grader-image-only modules in task_curation's scorer
tests do.
"""

import importlib.util
import json
import shutil
from hashlib import sha256
from pathlib import Path

import pytest
from verifyit.grade import Status, grade
from verifyit.spec import CascadeSpec
from verifyit.vendored import vendored_path

pytest.importorskip("pydantic", reason="the cascade mode's MCQA record needs pydantic")
for _module in ("math_verify", "xmltodict", "openapi_schema_validator"):
    if importlib.util.find_spec(_module) is None:
        pytest.skip(f"Cascade scorer module absent locally: {_module}", allow_module_level=True)

FAMILY = vendored_path("cascade")


def staged_answer(workspace: Path, text: str) -> None:
    (workspace / "answer.txt").write_text(text)


def staged_contract(tests: Path, value: dict) -> None:
    (tests / "contract.json").write_text(json.dumps(value))


def test_cascade_grades_a_boxed_mcqa_choice(cascade_staged):
    tests, workspace = cascade_staged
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


def test_cascade_checks_a_json_schema_reply(cascade_staged):
    tests, workspace = cascade_staged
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


def test_cascade_scores_a_boxed_math_reply(cascade_staged):
    tests, workspace = cascade_staged
    staged_contract(tests, {"agent_ref": {"name": "math_with_judge_simple_agent"}, "expected_answer": "\\frac{1}{2}"})
    staged_answer(workspace, "Therefore \\boxed{0.5}.")
    assert grade(CascadeSpec(), tests, workspace).reward == 1.0
    staged_answer(workspace, "Therefore \\boxed{0.25}.")
    assert grade(CascadeSpec(), tests, workspace).reward == 0.0


def test_cascade_reports_an_unsupported_agent_as_an_invalid_task(cascade_staged):
    tests, workspace = cascade_staged
    staged_contract(tests, {"agent_ref": {"name": "workplace_assistant_simple_agent"}})
    staged_answer(workspace, "anything")
    verdict = grade(CascadeSpec(), tests, workspace)
    assert verdict.reward == 0.0
    assert verdict.status == Status.INVALID_TASK
    assert "unsupported Cascade terminal grader" in verdict.detail["error"]


def test_cascade_reports_a_missing_contract_field_as_an_invalid_task(cascade_staged):
    tests, workspace = cascade_staged
    staged_contract(tests, {"agent_ref": {"name": "math_with_judge_simple_agent"}})
    staged_answer(workspace, "\\boxed{0.5}")
    verdict = grade(CascadeSpec(), tests, workspace)
    assert verdict.status == Status.INVALID_TASK
    assert "expected_answer" in verdict.detail["error"]


def test_cascade_reports_a_missing_scorer_as_an_invalid_task(cascade_staged):
    tests, workspace = cascade_staged
    staged_contract(
        tests,
        {
            "agent_ref": {"name": "mcqa_simple_agent"},
            "options": [{"A": "Ash"}],
            "expected_answer": "A",
        },
    )
    staged_answer(workspace, "\\boxed{A}")
    shutil.rmtree(tests / "scorers")
    verdict = grade(CascadeSpec(), tests, workspace)
    assert verdict.status == Status.INVALID_TASK
    assert "scorer" in verdict.detail["error"]


def test_extraction_digests_match_the_vendored_scorers():
    manifest = json.loads((FAMILY / "extraction.json").read_text())
    recorded = {Path(entry["upstream_path"]).parent.name: entry["extraction_sha256"] for entry in manifest["files"]}
    assert set(recorded) == {"mcqa", "structured_outputs", "math_with_judge"}
    for name, digest in recorded.items():
        assert sha256((FAMILY / "scorers" / f"{name}.py").read_bytes()).hexdigest() == digest
