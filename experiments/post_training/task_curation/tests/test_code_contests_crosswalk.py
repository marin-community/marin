# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from experiments.post_training.task_curation.code_contests_crosswalk import (
    ProblemRecord,
    crosswalk,
    first_heading,
    normalize,
    statement_body,
    statement_prefix,
)


def _problem(problem_id: str, source: str, statement: str, cases: int) -> ProblemRecord:
    return ProblemRecord(problem_id, source, statement_prefix(statement), cases)


def test_a_codechef_problem_code_is_an_exact_identity():
    ccp = [_problem("xorsub", "CodeChef", "XOR subtraction problem.", 11)]
    trove = [_problem("xorsub", "TaskTrove", "A different statement body.", 5)]

    report = crosswalk(ccp, trove)

    assert len(report.matches) == 1
    assert report.matches[0].basis == "codechef_id"
    assert report.matches[0].trove_task_ids == ("xorsub",)


def test_a_shared_statement_prefix_matches_a_non_codechef_problem():
    statement = "Vipul maintains the bracket ratio of all the strings in the world. " + "detail " * 300
    ccp = [_problem("1059_D", "Codeforces", statement, 12)]
    trove = [_problem("0", "TaskTrove", statement, 5)]

    report = crosswalk(ccp, trove)

    assert report.matches[0].basis == "statement_prefix"
    assert report.matches[0].trove_task_ids == ("0",)


def test_a_shared_generic_title_without_a_shared_statement_does_not_match():
    ccp = [_problem("1423_F", "Codeforces", "Count the coins in this array.", 18)]
    trove = [_problem("Tree", "TaskTrove", "Build a tree and answer queries.", 5)]

    report = crosswalk(ccp, trove)

    assert report.matches == ()


def test_a_larger_code_contests_case_set_is_an_upgrade_candidate():
    ccp = [_problem("fest", "CodeChef", "Solve the festival puzzle.", 20)]
    trove = [_problem("fest", "TaskTrove", "unrelated", 5)]

    report = crosswalk(ccp, trove)

    assert [match.problem_id for match in report.upgrades] == ["fest"]


def test_the_normalized_statement_tolerates_formatting_drift():
    assert normalize("Nature   Reserve!") == normalize("nature reserve")
    assert statement_prefix("A  statement", "with\ndetail") == statement_prefix("a statement with detail")


def test_the_leading_heading_is_the_task_title():
    instruction = "\n# brcktsrm\n\n## Problem Description\nCheck the bracket ratio."

    assert first_heading(instruction) == "brcktsrm"


def test_the_tasktrove_body_drops_the_release_scaffolding():
    instruction = (
        "\n# gcd2\n\n## Problem Description\nProblem description.\nCompute the GCD.\n\n"
        "## Contest Information\n- **Contest ID**: 0\n"
    )

    assert statement_body(instruction).strip() == "Compute the GCD."


def test_a_statement_match_survives_release_scaffolding():
    statement = "Compute the GCD of two integers exactly. " + "detail " * 200
    ccp = [_problem("1059_D", "Codeforces", statement, 12)]
    trove = [
        ProblemRecord("0", "TaskTrove", statement_prefix(statement_body("\n## Problem Description\n" + statement)), 5)
    ]

    report = crosswalk(ccp, trove)

    assert report.matches[0].basis == "statement_prefix"
