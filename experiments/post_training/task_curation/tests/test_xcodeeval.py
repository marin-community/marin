# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Conversion and grading behavior for the xCodeEval C sources."""

import json
import shutil
from pathlib import Path

import pytest
from rigging.filesystem.storage_path import StoragePath
from shellbox.machine import CommandSemantics
from taskcompendium.grader import grader_config
from taskcompendium.models import EnvironmentRequirements, Source, TaskSpec
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import ImportRejection, RawRow

from experiments.post_training.task_curation.datasets import xcodeeval
from experiments.post_training.task_curation.datasets.xcodeeval import (
    convert_repair,
    convert_synthesis,
)
from experiments.post_training.task_curation.datasets.xcodeeval_grade import hidden_cases, score, submission

DESCRIPTION = {
    "description": "Print the sum of two integers.",
    "input_spec": "Two integers a and b.",
    "output_spec": "Their sum.",
    "sample_inputs": ["1 2"],
    "sample_outputs": ["3"],
    "src_uid": "caseuid",
}


def _row(data: dict) -> RawRow:
    return RawRow("row-1", Source(dataset="fixture", revision="pin", row="0", importer_revision="1"), data)


def _environment() -> EnvironmentRequirements:
    return EnvironmentRequirements(command_semantics=CommandSemantics.LINUX_PROCESS, packages_lock="/fixture/lock")


def _shared_inputs(tmp_path: Path) -> tuple[Path, Path]:
    descriptions = tmp_path / "descriptions"
    tests = tmp_path / "tests"
    descriptions.mkdir(exist_ok=True)
    tests.mkdir(exist_ok=True)
    (descriptions / xcodeeval.DESCRIPTIONS).write_text(json.dumps(DESCRIPTION) + "\n")
    (tests / xcodeeval.UNITTESTS).write_text(
        json.dumps({"caseuid": [{"input": "1 2\n", "output": ["3"]}, {"input": "5 7\n", "output": ["12", "12\n"]}]})
    )
    return descriptions, tests


def _xcode_context(tmp_path: Path, *, descriptions: bool = True) -> ConversionContext:
    descriptions_path, tests_path = _shared_inputs(tmp_path)
    staged = {xcodeeval.UNITTESTS_INPUT: StoragePath(str(tests_path))}
    if descriptions:
        staged[xcodeeval.DESCRIPTIONS_INPUT] = StoragePath(str(descriptions_path))
    return ConversionContext(staged, _environment())


def test_xcodeeval_repair_ships_the_buggy_program_and_every_accepted_output(tmp_path):
    row = _row(
        {
            "bug_source_code": "#include <stdio.h>\nint main(void){return 0;}",
            "src_uid": "caseuid",
            "apr_id": "apr-1",
            "difficulty": 800,
        }
    )

    task = convert_repair(row, _xcode_context(tmp_path))

    assert isinstance(task, TaskSpec)
    config = grader_config(task)
    assert config["test_cases"][1] == {"input": "5 7\n", "output": ["12", "12\n"]}
    assert config["reference_reply"] is None
    assert task.grader.argv == ("python3", "/tests/grade.py")
    event = task.context.events[0].content
    assert "int main(void){return 0;}" in event
    assert "Two integers a and b." in event


def test_xcodeeval_synthesis_asks_for_one_complete_program(tmp_path):
    # The synthesis source declares only the unittest database, so its conversion must not read
    # the shared descriptions the repair source joins.
    task = convert_synthesis(_row({**DESCRIPTION, "difficulty": 1200}), _xcode_context(tmp_path, descriptions=False))

    assert isinstance(task, TaskSpec)
    event = task.context.events[0].content
    assert "Print the sum of two integers." in event
    assert "```c code block" in event
    assert grader_config(task)["reference_reply"] is None


@pytest.mark.parametrize(
    "data, reason",
    [
        ({"bug_source_code": "", "src_uid": "caseuid"}, "missing_buggy_program"),
        ({"bug_source_code": "int main(){}", "src_uid": "absent"}, "missing_problem_statement"),
    ],
)
def test_xcodeeval_rejects_rows_it_cannot_grade(tmp_path, data, reason):
    converted = convert_repair(_row(data), _xcode_context(tmp_path))

    assert isinstance(converted, ImportRejection)
    assert converted.reason == reason


def test_xcodeeval_golden_control_exists_only_where_a_repaired_program_does(tmp_path):
    source = xcodeeval.sources()[0]
    source.require_license()
    row = {"bug_source_code": "int main(void){return 0;}", "src_uid": "caseuid"}
    without_fix = source.config.controls.golden(convert_repair(_row(row), _xcode_context(tmp_path)))
    with_fix = source.config.controls.golden(
        convert_repair(_row({**row, "fixed_source_code": "int main(void){return 0;}"}), _xcode_context(tmp_path))
    )

    assert without_fix is None
    assert with_fix is not None
    assert with_fix.event.content == "```c\nint main(void){return 0;}\n```"
    synthesis_control = xcodeeval.sources()[1].config.controls.golden(
        convert_synthesis(_row({**DESCRIPTION, "difficulty": 1200}), _xcode_context(tmp_path))
    )
    assert synthesis_control is None


def test_xcodeeval_grader_scores_a_passing_program_and_rejects_a_wrong_one(tmp_path):
    if shutil.which("gcc") is None:
        pytest.skip("the grader compiles C with gcc")
    cases = [{"input": "1 2\n", "output": ["3"]}, {"input": "5 7\n", "output": ["12"]}]

    passing = (
        "```c\n#include <stdio.h>\n"
        'int main(void){int a,b;if(scanf("%d %d",&a,&b)!=2)return 1;printf("%d\\n",a+b);return 0;}\n```'
    )
    wrong = '```c\n#include <stdio.h>\nint main(void){printf("0\\n");return 0;}\n```'
    broken = "```c\nint main(void){ return }\n```"

    assert score(passing, cases, 5.0) == 1.0
    assert score(wrong, cases, 5.0) == 0.0
    assert score(broken, cases, 5.0) == 0.0
    assert score("no code here", cases, 5.0) == 0.0


def test_xcodeeval_grader_accepts_any_output_the_problem_allows():
    cases = [{"input": "\n", "output": ["2", "two"]}]

    assert score('```c\n#include <stdio.h>\nint main(void){printf("two\\n");}\n```', cases, 5.0) == 1.0
    assert score('```c\n#include <stdio.h>\nint main(void){printf("2   \\n\\n");}\n```', cases, 5.0) == 1.0


def test_xcodeeval_grader_hides_the_cases_before_running_a_submission(tmp_path):
    cases_path = tmp_path / "config.json"
    cases_path.write_text(json.dumps({"test_cases": [{"input": "1 2\n", "output": ["3"]}], "per_case_timeout": 5}))

    config = hidden_cases(cases_path)

    assert config["test_cases"] == [{"input": "1 2\n", "output": ["3"]}]
    assert not cases_path.exists()


def test_submission_takes_the_last_fenced_block():
    assert submission("first\n```c\none\n```\nthen\n```c\ntwo\n```") == "two"
    assert submission("plain text") == "plain text"
    assert submission("   \n") is None
