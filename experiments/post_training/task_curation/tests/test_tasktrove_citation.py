# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The Nemotron-Gym citation source converts to a verifyit citation task with no shipped grader script."""

import json

import pytest
from taskcompendium.convert.answers import ImportRejection
from taskcompendium.models import EnvironmentRequirements, TextMessage, VerifyitGrader, verifyit_spec
from taskcompendium.pipeline.models import ImportFailureKind, NormalizedTask
from verifyit.candidate import grade_candidate
from verifyit.spec import CitationSpec

from experiments.post_training.task_curation.datasets.tasktrove import instruction_following
from experiments.post_training.task_curation.tests.conversion import convert_row, converted_task, tasktrove_row

RECIPES = {source.name: source.config for source in instruction_following.sources()}
CITATION = RECIPES["tasktrove-citation"]
WRAPPER = (
    "You are running in a shell-based sandbox. Read the instruction below, which asks you to answer a "
    "question while citing source parts using inline citation markers (e.g. `[ref:2]`). Write your final, "
    "complete answer text to the file `/app/answer.txt`.\n\nVerify the file exists before finishing.\n\n---\n\n"
)
BODY = (
    "Read the following document parts and answer the question. Cite every source part using [ref:N].\n\n"
    "[Part 1]:\nOne.\n\n[Part 2]:\nTwo.\n\n[Part 3]:\nThree.\n\n[Part 4]:\nFour.\n\n"
    "Question: Which part names the second thing?"
)
MENTIONED_PARTS = (
    "Read the following document parts and answer the question. Cite every source part using [ref:N]; a reply "
    "quoting [Part 9] verbatim still needs the marker.\n\n"
    "[Part 1]:\nOne.\n\n[Part 2]:\nTwo.\n\n[Part 3]:\nThree.\n\n"
    "Question: Which part names the second thing, and does [Part 6] change that?"
)
"""A three-part document whose instructions and question mention higher part numbers it never supplies."""


def citation_row(needles=("[ref:2]",), mode="all_of", case_sensitive=True, body=BODY, path="fixture-task") -> dict:
    return tasktrove_row(
        {
            "instruction.md": (WRAPPER + body).encode(),
            "tests/test.sh": b"#!/bin/bash\npython3 /tests/verifier.py\n",
            "tests/verifier.py": b'print("mode=all_of")\n',
            "tests/verifier_data.json": (
                json.dumps({"mode": mode, "needles": list(needles), "case_sensitive": case_sensitive}).encode()
            ),
        },
        path=path,
    )


def parts_body(count: int, instruction: str = "Cite a source part after each sentence.") -> str:
    parts = "\n\n".join(f"[Part {number}]:\nText {number}." for number in range(1, count + 1))
    return (
        f"Read the following document parts and answer the question. {instruction}\n\n"
        f"{parts}\n\nQuestion: What does the document say?"
    )


SEVEN_PARTS = parts_body(7)
SIX_PARTS = parts_body(6)


def test_a_citation_row_converts_to_the_verifyit_citation_mode():
    task = converted_task(CITATION, citation_row(needles=("[ref:2]", "(Part 4)")))

    assert isinstance(task.grader, VerifyitGrader)
    assert task.grader.placement is None
    assert verifyit_spec(task.grader) == CitationSpec(("[ref:2]", "(Part 4)"), part_count=4)
    assert task.environment_requirements == EnvironmentRequirements()
    assert task.grader.mode == "citation"
    assert (task.grader.parameters["needles"], task.grader.parameters["part_count"]) == (["[ref:2]", "(Part 4)"], 4)


def test_the_converted_task_keeps_the_question_and_drops_the_answer_file_wrapper():
    result = convert_row(CITATION, citation_row())
    assert isinstance(result, NormalizedTask)
    events = result.task.context.events
    assert len(events) == 1
    assert isinstance(events[0], TextMessage)
    assert events[0].content.startswith(BODY)
    assert "/app/answer.txt" not in events[0].content
    assert result.changes[0].original.startswith(WRAPPER)


def test_the_prompt_discloses_every_required_marker_and_limits_citations_to_listed_parts():
    needles = ("[web:1]", "[web:2]", "[web:3]", "[web:4]")
    task = converted_task(CITATION, citation_row(needles=needles, body=parts_body(4)))
    prompt = task.context.events[0].content
    disclosure = prompt.split("Required citations:", 1)[1]
    for needle in needles:
        assert needle in disclosure
    assert "Cite only document parts listed above" in disclosure


@pytest.mark.parametrize(
    "path, body, needles, expected",
    [
        (
            "nemotron-rl-instruction-following-citation-formatting-v1-fe2eda26eb14.tar.gz",
            SEVEN_PARTS,
            ("[web:2]", "[web:30]"),
            CitationSpec(("[web:1]", "[web:4]"), part_count=7),
        ),
        (
            "nemotron-rl-instruction-following-citation-formatting-v1-29c266d0e062.tar.gz",
            SIX_PARTS,
            ("[web:4]", "[web:5]", "[web:6]", "[web:11]"),
            CitationSpec(("[web:1]", "[web:4]", "[web:5]", "[web:6]"), part_count=6),
        ),
    ],
    ids=("quiz_item_numbers", "repeated_digit"),
)
def test_reviewed_malformed_needles_repair_to_offered_parts(path, body, needles, expected):
    task = converted_task(CITATION, citation_row(needles=needles, body=body, path=path))
    assert verifyit_spec(task.grader) == expected
    disclosure = task.context.events[0].content.split("Required citations:", 1)[1]
    for needle in expected.needles:
        assert needle in disclosure
    for needle in set(needles) - set(expected.needles):
        assert needle not in disclosure


def test_the_converted_task_carries_no_shipped_grader_script():
    task = converted_task(CITATION, citation_row())
    assert [resource.path for resource in task.resources.verifier] == []


def test_a_prompt_without_part_headings_leaves_the_part_count_open():
    task = converted_task(CITATION, citation_row(body="Answer the question and cite the sources."))
    assert verifyit_spec(task.grader) == CitationSpec(("[ref:2]",), part_count=None)


def test_a_part_named_only_in_the_instructions_does_not_raise_the_part_count():
    task = converted_task(CITATION, citation_row(body=MENTIONED_PARTS))
    assert verifyit_spec(task.grader) == CitationSpec(("[ref:2]",), part_count=3)


def test_a_citation_to_a_part_the_prompt_only_mentions_is_an_invented_part():
    task = converted_task(CITATION, citation_row(body=MENTIONED_PARTS))
    result = grade_candidate(verifyit_spec(task.grader), "The second part names it [ref:2], and [ref:6] agrees.", {})
    assert (result.reward, result.detail["reason"]) == (0.0, "invented_part")


@pytest.mark.parametrize("needles", ("[ref 2]", "see the section above"))
def test_a_needle_outside_the_accepted_markers_is_a_source_defect(needles):
    result = convert_row(CITATION, citation_row(needles=(needles,)))
    assert isinstance(result, ImportRejection)
    assert (result.kind, result.reason) == (ImportFailureKind.SOURCE_DEFECT, "invalid_verifier_data")


def test_a_needle_past_the_last_part_is_a_source_defect():
    result = convert_row(CITATION, citation_row(needles=("[ref:9]",)))
    assert isinstance(result, ImportRejection)
    assert result.reason == "invalid_verifier_data"
    assert "needle_part_unavailable" in result.detail


def test_a_needle_list_that_is_not_strings_is_a_source_defect():
    result = convert_row(CITATION, citation_row(needles=("[ref:2]", 4)))
    assert isinstance(result, ImportRejection)
    assert result.reason == "invalid_verifier_data"


@pytest.mark.parametrize("change", ({"mode": "any_of"}, {"case_sensitive": False}, {"mode": "none_of"}), ids=str)
def test_a_verifier_this_mode_does_not_express_is_unsupported(change):
    result = convert_row(CITATION, citation_row(**change))
    assert isinstance(result, ImportRejection)
    assert (result.kind, result.reason) == (ImportFailureKind.UNSUPPORTED, "unsupported_verifier")


def test_a_row_without_verifier_data_is_a_source_defect():
    result = convert_row(CITATION, tasktrove_row({"instruction.md": (WRAPPER + BODY).encode()}))
    assert isinstance(result, ImportRejection)
    assert result.reason == "missing_input"
