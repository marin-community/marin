# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The Nemotron-Gym freeform cohort converts to verifyit format_regex with repaired prompt formats."""

import json

import pytest
from taskcompendium.convert.answers import ImportRejection
from taskcompendium.models import EnvironmentRequirements, StatedFormat, TextMessage, VerifyitGrader, verifyit_spec
from taskcompendium.pipeline.models import ImportFailureKind, NormalizedTask
from verifyit.candidate import grade_candidate
from verifyit.spec import FormatRegexSpec

from experiments.post_training.task_curation.datasets.tasktrove import instruction_following
from experiments.post_training.task_curation.tests.conversion import convert_row, converted_task, tasktrove_row

RECIPES = {source.name: source.config for source in instruction_following.sources()}
FREEFORM = RECIPES["tasktrove-freeform"]
WRAPPER = (
    "You are running in a shell-based sandbox. Read the instruction below and write your final, complete "
    "answer text to the file `/app/answer.txt`. The verifier reads ONLY `/app/answer.txt`.\n\n---\n\n"
)
BODY = (
    "Question: What agencies or organizations are mentioned in the article?\n\n"
    "Formatting instructions: Please present the answer as a markdown table, using a header row "
    "followed by a separator line of three hyphens for each column (e.g., `---|---|---`). Use the pipe "
    "character (`|`) to separate columns and place no spaces before or after the pipes.\n\n"
    "Use the following document to answer:\n\nWallace Leo Jenkins\n# Wallace Leo Jenkins"
)


def freeform_row(patterns: list[str], min_matches: int = 2, body: str = BODY) -> dict:
    return tasktrove_row(
        {
            "instruction.md": (WRAPPER + body).encode(),
            "tests/test.sh": b"#!/bin/bash\npython3 /tests/verifier.py\n",
            "tests/verifier.py": b'print("Regex-count verifier")\n',
            "tests/verifier_data.json": (
                json.dumps({"verify_regex": patterns, "verify_min_matches": min_matches}).encode()
            ),
        }
    )


def task_for(patterns: list[str], min_matches: int = 2, body: str = BODY):
    return converted_task(FREEFORM, freeform_row(patterns, min_matches, body))


def score(patterns: list[str], answer: str, min_matches: int = 2) -> float:
    task = task_for(patterns, min_matches)
    return grade_candidate(verifyit_spec(task.grader), answer, {}).reward


def test_a_freeform_row_converts_to_the_verifyit_format_regex_mode():
    task = task_for([r"^- .+"], min_matches=3)

    assert isinstance(task.grader, VerifyitGrader)
    assert task.grader.placement is None
    assert task.grader.mode == "format_regex"
    assert task.environment_requirements == EnvironmentRequirements()
    assert isinstance(task.answer_format, StatedFormat)
    spec = verifyit_spec(task.grader)
    assert isinstance(spec, FormatRegexSpec)
    assert spec.min_matches == 1
    assert grade_candidate(spec, "\u2011 item", {}).reward == 1.0


def test_the_converted_task_keeps_the_question_and_drops_the_answer_file_wrapper():
    result = convert_row(FREEFORM, freeform_row([r"^- .+"]))
    assert isinstance(result, NormalizedTask)
    events = result.task.context.events
    assert len(events) == 1
    assert isinstance(events[0], TextMessage)
    assert events[0].content == BODY
    assert "/app/answer.txt" not in events[0].content
    assert result.changes[0].original.startswith(WRAPPER)


def test_the_converted_task_carries_no_shipped_grader_script():
    task = task_for([r"^- .+"])
    assert [resource.path for resource in task.resources.verifier] == []


def test_a_prompt_compliant_table_without_outer_pipes_passes():
    task = task_for([r"^\|.+\|", r"\|[-:]+\|"], min_matches=3)
    answer = "Agency|Role\n---|---\nFBI|Law enforcement\nSLED|Investigations"
    assert grade_candidate(verifyit_spec(task.grader), answer, {}).reward == 1.0


def test_a_single_formatted_line_passes_when_the_source_hid_a_higher_threshold():
    assert score([r"^.{2,30}:\s+.+"], "MERGED MUNICIPALITIES:", min_matches=3) == 0.0
    assert score([r"^.{2,30}:\s+.+"], "MERGED MUNICIPALITIES: Somewhere", min_matches=3) == 1.0
    assert score([r'^".+":\s*".+"'], '"Artists": "1. Dr. Dre; 2. Snoop Dogg"', min_matches=3) == 1.0


@pytest.mark.parametrize(
    "patterns, answer, min_matches",
    [
        ([r"^---\s*$"], "———", 2),
        ([r"^---\s*$"], "—", 2),
        ([r"^---\s*$"], "---", 2),
        ([r"^-{3,}\s*$"], "———", 2),
        ([r"^-{3,}\s*$"], "-----------", 2),
        ([r"^## .{3,40}$"], "## A heading whose title is much longer than forty characters", 2),
        ([r"^.{2,30}:\s+.+"], "A key whose name is longer than thirty characters: its value", 2),
        ([r"^→ .+"], "[State] → Texas", 3),
        ([r"^→ .+"], "→ Texas", 3),
        ([r"^\(\d+\) .+"], "Dates: (1) 1990, (2) 2000", 3),
        ([r"^\d+\) .+"], "1). [Club] Alpha", 3),
        ([r"^- .+"], "- item", 3),
        ([r"^- .+"], "\u2011 item", 3),
        ([r"^- \*\*.+\*\*", r"^- .+"], "- **Name**: Alice", 3),
    ],
)
def test_repaired_patterns_accept_format_variants(patterns, answer, min_matches):
    assert score(patterns, answer, min_matches) == 1.0


def test_a_noncompliant_answer_scores_zero():
    patterns = [r"^\|.+\|", r"\|[-:]+\|"]
    assert score(patterns, "The article names the FBI and SLED.", min_matches=3) == 0.0


@pytest.mark.parametrize("answer", ("", "   \n\t"))
def test_an_empty_answer_scores_zero(answer):
    assert score([r"^\|.+\|"], answer, min_matches=3) == 0.0


@pytest.mark.parametrize(
    "data",
    [
        {},
        {"verify_regex": [], "verify_min_matches": 2},
        {"verify_regex": "^- .+", "verify_min_matches": 2},
        {"verify_regex": [4], "verify_min_matches": 2},
        {"verify_regex": ["("], "verify_min_matches": 2},
        {"verify_regex": ["^- .+"], "verify_min_matches": 0},
        {"verify_regex": ["^- .+"], "verify_min_matches": True},
    ],
)
def test_malformed_verifier_data_is_a_source_defect(data):
    result = convert_row(
        FREEFORM,
        tasktrove_row(
            {
                "instruction.md": (WRAPPER + BODY).encode(),
                "tests/verifier_data.json": json.dumps(data).encode(),
            }
        ),
    )
    assert isinstance(result, ImportRejection)
    assert (result.kind, result.reason) == (ImportFailureKind.SOURCE_DEFECT, "invalid_verifier_data")
