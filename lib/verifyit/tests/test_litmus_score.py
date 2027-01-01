# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Mode litmus grades a Nemotron litmus-bench answer with its source scorer.

The task stages the row's extraction and reward fields as ``contract.json`` below ``tests/``;
the spec names that file. These tests grade through the registered mode, preserving the source
extraction and reward rules.
"""


from verifyit.grade import Status, grade
from verifyit.spec import LitmusSpec
from verifyit.test_support import staged_answer, staged_contract


def test_litmus_scores_the_last_formatted_answer(staged):
    tests, workspace = staged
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


def test_litmus_uses_the_rows_declared_wrapper(staged):
    tests, workspace = staged
    staged_contract(tests, {"answer_type": "string", "expected_answer": "halibut", "answer_format": "fmt_04"})
    staged_answer(workspace, "[Answer: halibut]")
    assert grade(LitmusSpec(), tests, workspace).reward == 1.0
    staged_answer(workspace, "[Answer: cod]")
    assert grade(LitmusSpec(), tests, workspace).reward == 0.0


def test_litmus_applies_the_rows_tolerance(staged):
    tests, workspace = staged
    staged_contract(
        tests, {"answer_type": "float", "expected_answer": 5.0, "match": {"rule": "abs_window", "abs_tol": 0.2}}
    )
    staged_answer(workspace, "((5.15))")
    assert grade(LitmusSpec(), tests, workspace).reward == 1.0
    staged_answer(workspace, "((5.3))")
    assert grade(LitmusSpec(), tests, workspace).reward == 0.0


def test_litmus_wrong_answer_records_extracted_and_expected_values(staged):
    tests, workspace = staged
    staged_contract(
        tests, {"answer_type": "float", "expected_answer": 5.0, "match": {"rule": "abs_window", "abs_tol": 0.2}}
    )
    staged_answer(workspace, "((5.3))")
    verdict = grade(LitmusSpec(), tests, workspace)
    assert verdict.reward == 0.0
    assert verdict.detail == {"extracted": 5.3, "expected": 5.0, "rule": {"rule": "abs_window", "abs_tol": 0.2}}


def test_litmus_reports_a_missing_answer_type_as_an_invalid_task(staged):
    tests, workspace = staged
    staged_contract(tests, {"expected_answer": 5.0})
    staged_answer(workspace, "((5.0))")
    verdict = grade(LitmusSpec(), tests, workspace)
    assert verdict.status == Status.INVALID_TASK
    assert "answer_type" in verdict.detail["error"]


def test_litmus_reports_a_malformed_contract_as_an_invalid_task(staged):
    tests, workspace = staged
    (tests / "contract.json").write_text("{not json")
    staged_answer(workspace, "((5.0))")
    verdict = grade(LitmusSpec(), tests, workspace)
    assert verdict.status == Status.INVALID_TASK
