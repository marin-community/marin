# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Focused tests for the exact-duplicate task identity against the grouping key."""

import base64
from collections.abc import Callable

import pytest
from shellbox.image import InlineFile, TaskResource
from shellbox.machine import CommandSemantics

from taskcompendium.models import (
    AgentMachine,
    AnswerType,
    ConversationInput,
    EnvironmentRequirements,
    GraderMachine,
    PlainText,
    ResourceGroups,
    ScriptGrader,
    Source,
    TextMessage,
    VerifyitGrader,
)
from taskcompendium.models import TaskSpec as TaskSpecModel
from taskcompendium.pipeline.fingerprints import deduplication_key, exact_task_digest, normalized_prompt_text

PROMPT = "Which molecule is {{MOLECULE}}?"
BASE_PROMPT = "Which acid is strongest?"
IMAGE = "example.invalid/agent@sha256:" + "a" * 64
GRADER_IMAGE = "example.invalid/grader@sha256:" + "b" * 64


def _source(row: str) -> Source:
    return Source(dataset="fixture", revision="r1", row=row, importer_revision="v1")


def _machine(image: str) -> EnvironmentRequirements:
    return EnvironmentRequirements(docker_image=image, command_semantics=CommandSemantics.LINUX_PROCESS)


def _spec(
    *,
    task_id: str = "task-0",
    row: str = "0",
    prompt: str = PROMPT,
    argv: tuple[str, ...] = ("grade",),
    resources: ResourceGroups | None = None,
    grader_image: str | None = None,
) -> TaskSpecModel:
    """A script-graded task whose prompt, grader arguments, files, and machines are explicit."""
    placement = AgentMachine() if grader_image is None else GraderMachine(environment=_machine(grader_image))
    return TaskSpecModel(
        id=task_id,
        source=_source(row),
        context=ConversationInput(events=(TextMessage(role="user", content=prompt),)),
        environment_requirements=_machine(IMAGE),
        answer_type=AnswerType.TEXT,
        answer_format=PlainText(),
        grader=ScriptGrader(argv=argv, placement=placement, answer_path=None),
        resources=resources or ResourceGroups(),
    )


def _file(text: str) -> TaskResource:
    return TaskResource(path="input.txt", source=InlineFile(content_base64=base64.b64encode(text.encode()).decode()))


def test_the_same_task_imported_at_two_rows_has_one_identity() -> None:
    assert exact_task_digest(_spec(task_id="a", row="0")) == exact_task_digest(_spec(task_id="b", row="999"))


def test_prompt_formatting_variants_share_one_identity() -> None:
    assert normalized_prompt_text("  Which\n molecule  is X? ") == normalized_prompt_text("which molecule is x?")
    assert exact_task_digest(_spec(prompt="Which molecule is X?")) == exact_task_digest(
        _spec(prompt="  which   molecule is x? ")
    )


@pytest.mark.parametrize(
    "other",
    [
        pytest.param(
            lambda: _spec(task_id="b", prompt=BASE_PROMPT, argv=("grade", "--expect", "23")), id="grader-arguments"
        ),
        pytest.param(lambda: _spec(task_id="b", prompt=BASE_PROMPT, grader_image=GRADER_IMAGE), id="grader-machine"),
        pytest.param(
            lambda: _spec(task_id="b", prompt=BASE_PROMPT, resources=ResourceGroups(worker=(_file("23"),))),
            id="task-files",
        ),
        pytest.param(lambda: _spec(task_id="b", prompt="Which base is strongest?"), id="prompt"),
    ],
)
def test_a_template_prompt_with_a_distinct_task_field_keeps_two_identities(other: Callable[[], TaskSpecModel]) -> None:
    """One prompt with different graders, files, or prompts is several tasks, not a repeat."""
    first = _spec(task_id="a", prompt=BASE_PROMPT)

    assert exact_task_digest(first) != exact_task_digest(other())


def test_provenance_labels_do_not_defeat_the_exact_identity() -> None:
    """Importers stamp per-row pool keys into labels; the task itself is unchanged."""
    first = _spec(task_id="a", row="0").model_copy(update={"labels": {"pool_task_id": "src:0"}})
    second = _spec(task_id="b", row="1").model_copy(update={"labels": {"pool_task_id": "src:1"}})

    assert first.labels != second.labels
    assert exact_task_digest(first) == exact_task_digest(second)


def test_the_grouping_key_merges_identical_prompts_whose_answer_keys_differ() -> None:
    """The grouping key is not a task identity, so an answer-key change must still differ exactly."""
    expected_17 = _expected("17")
    expected_23 = _expected("23")

    assert deduplication_key(expected_17) == deduplication_key(expected_23)
    assert exact_task_digest(expected_17) != exact_task_digest(expected_23)


def _expected(answer: str) -> TaskSpecModel:
    return TaskSpecModel(
        id="exact-0",
        source=_source("0"),
        context=ConversationInput(events=(TextMessage(role="user", content="What is 2 + 2?"),)),
        environment_requirements=EnvironmentRequirements(),
        answer_type=AnswerType.TEXT,
        answer_format=PlainText(),
        grader=VerifyitGrader(mode="exact", parameters={"expected": [answer]}),
    )
