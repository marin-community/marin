# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Conversion and golden-control behavior for the Code-Contests-Plus source."""

import pytest
from shellbox.machine import CommandSemantics
from taskcompendium.grader import grader_config
from taskcompendium.models import EnvironmentRequirements, Source, TaskSpec, VerifyitGrader
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import ImportRejection, RawRow

from experiments.post_training.task_curation.datasets import code_contests_plus
from experiments.post_training.task_curation.datasets.code_contests_plus import (
    convert_problem,
    python_reference,
)

EXACT_CHECKER = "int main(int argc, char* argv[]) { return wcmp(argc, argv); }"
FLOAT_CHECKER = "/* |ans - out| / max(1, |ans|) <= 1e-6 */ static const double EPS = 1e-6;"
ANY_ANSWER_CHECKER = "if (ouf.readString() == ans.readString() || any valid order) quitf(_ok, ...);"


def _row(data: dict) -> RawRow:
    return RawRow("row-1", Source(dataset="fixture", revision="pin", row="0", importer_revision="1"), data)


def _problem(**overrides) -> dict:
    data = {
        "id": "1_A",
        "source": "Codeforces",
        "title": "Sum",
        "description": "Print the sum of two integers.",
        "checker": EXACT_CHECKER,
        "test_cases": [
            {"input": "1 2\n", "output": "3\n"},
            {"input": "5 7\n", "output": "12\n"},
        ],
        "correct_submissions": [
            {"code": "int main(){}", "language": "C++"},
            {"code": "a, b = map(int, input().split())\nprint(a + b)", "language": "py3"},
        ],
    }
    data.update(overrides)
    return data


def _environment() -> EnvironmentRequirements:
    return EnvironmentRequirements(command_semantics=CommandSemantics.LINUX_PROCESS, packages_lock="/fixture/lock")


def _context() -> ConversionContext:
    return ConversionContext({}, _environment())


def test_code_contests_plus_cases_become_an_evaluator_contract():
    task = convert_problem(_row(_problem()), _context())

    assert isinstance(task, TaskSpec)
    config = grader_config(task)
    assert config["test_cases"] == [
        {"input": "1 2\n", "output": "3\n", "testtype": "stdin"},
        {"input": "5 7\n", "output": "12\n", "testtype": "stdin"},
    ]
    assert config["reference_reply"] == "```python\na, b = map(int, input().split())\nprint(a + b)\n```"
    assert isinstance(task.grader, VerifyitGrader) and task.grader.mode == "stdio"
    assert task.answer_type.value == "text"
    assert "Sum" in task.context.events[0].content
    assert "Print the sum of two integers." in task.context.events[0].content


def test_code_contests_plus_samples_the_release_cases_evenly():
    cases = [{"input": f"{index}\n", "output": f"{index}\n"} for index in range(24)]

    converted = convert_problem(_row(_problem(test_cases=cases)), _context())

    kept = grader_config(converted)["test_cases"]
    assert len(kept) == code_contests_plus.MAX_CASES
    assert [case["input"] for case in kept] == ["0\n", "4\n", "8\n", "12\n", "16\n", "20\n"]


@pytest.mark.parametrize("checker", [FLOAT_CHECKER, ANY_ANSWER_CHECKER])
def test_code_contests_plus_rejects_a_problem_its_own_checker_judges_loosely(checker):
    converted = convert_problem(_row(_problem(checker=checker)), _context())

    assert isinstance(converted, ImportRejection)
    assert converted.reason == "needs_checker"


@pytest.mark.parametrize(
    "overrides, reason",
    [
        ({"test_cases": []}, "missing_test_cases"),
        ({"test_cases": [{"input": "1\n", "output": "  \n"}]}, "empty_expected_output"),
        ({"correct_submissions": [{"code": "print(1)", "language": "py2"}]}, "no_python_reference"),
        ({"id": "", "description": ""}, "missing_problem"),
    ],
)
def test_code_contests_plus_rejects_a_problem_without_a_gradeable_contract(overrides, reason):
    converted = convert_problem(_row(_problem(**overrides)), _context())

    assert isinstance(converted, ImportRejection)
    assert converted.reason == reason


def test_code_contests_plus_answers_are_replayed_from_a_verified_python_submission():
    submissions = [
        {"code": "print(1)", "language": "java"},
        {"code": "print(2)", "language": "py2"},
        {"code": "print(3)", "language": "py3"},
    ]

    assert python_reference(submissions) == "print(3)"
    assert python_reference([{"code": "print(1)", "language": "cpp"}]) is None


def test_code_contests_plus_golden_control_replays_the_release_submission():
    source = code_contests_plus.sources()[0]
    source.require_license()
    task = convert_problem(_row(_problem()), _context())

    golden = source.config.controls.golden(task)

    assert golden is not None
    assert golden.event.content == "```python\na, b = map(int, input().split())\nprint(a + b)\n```"
    # A problem the release verifies no Python 3 submission for is rejected rather than grading
    # without a control.
    unverified = convert_problem(_row(_problem(correct_submissions=[])), _context())
    assert isinstance(unverified, ImportRejection)
