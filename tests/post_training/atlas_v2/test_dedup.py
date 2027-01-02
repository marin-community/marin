# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Focused tests for Stage 4 dedup identity: exact duplicates collapse, template prompts do not."""

from collections.abc import Callable

import pytest
from shellbox.machine import CommandSemantics
from taskcompendium.models import (
    AgentMachine,
    AnswerType,
    ConversationInput,
    EnvironmentRequirements,
    PlainText,
    ScriptGrader,
    Source,
    TextMessage,
)
from taskcompendium.models import TaskSpec as TaskCompendiumSpec

from experiments.post_training.atlas_v2.models import TASKCOMPENDIUM_SPEC_KEY, GraderType, TaskSpec
from experiments.post_training.atlas_v2.stages.dedup import (
    DEDUP_BASIS_ATLAS_ROW,
    DEDUP_BASIS_EMBEDDED_SPEC,
    dedup_fingerprint_and_tag,
    dedup_output_ref,
)

PROMPT = "Complete the sequence: {{SEQUENCE}}"
BASE_PROMPT = "Which acid is strongest?"
IMAGE = "example.invalid/grader@sha256:" + "b" * 64


def _spec(
    task_id: str,
    *,
    prompt: str = PROMPT,
    argv: tuple[str, ...] = ("grade",),
    answer: str | None = None,
    environment_image: str = IMAGE,
) -> TaskCompendiumSpec:
    """A script-graded task whose prompt, grader arguments, and grader files are explicit."""
    return TaskCompendiumSpec(
        id=task_id,
        source=Source(dataset="fixture", revision="r1", row=task_id, importer_revision="v1"),
        context=ConversationInput(events=(TextMessage(role="user", content=prompt),)),
        environment_requirements=EnvironmentRequirements(
            docker_image=environment_image, command_semantics=CommandSemantics.LINUX_PROCESS
        ),
        answer_type=AnswerType.TEXT,
        answer_format=PlainText(),
        grader=ScriptGrader(argv=argv, placement=AgentMachine(), answer_path=answer),
    )


def _task(spec: TaskCompendiumSpec, *, task_id: str | None = None, prompt: str = PROMPT) -> TaskSpec:
    return TaskSpec(
        task_id=task_id or spec.id,
        prompt=prompt,
        grader_type=GraderType.UNIT_TEST,
        grader_config={TASKCOMPENDIUM_SPEC_KEY: spec.model_dump(mode="json")},
    )


def test_identical_full_task_spec_with_distinct_task_ids_collapses() -> None:
    tasks = [_task(_spec(f"row-{index}")) for index in range(3)]

    out = dedup_fingerprint_and_tag(tasks)

    assert [task.task_id for task in out.unique_tasks] == ["row-0"]
    assert out.duplicate_count == 2
    assert out.duplicate_groups == 1
    assert out.identity_basis_counts == {DEDUP_BASIS_EMBEDDED_SPEC: 3}
    assert [fingerprint.task_id for fingerprint in out.fingerprints] == ["row-0"]


@pytest.mark.parametrize(
    "other",
    [
        pytest.param(lambda: _task(_spec("row-1", prompt=BASE_PROMPT, argv=("grade", "--expect", "23"))), id="grader"),
        pytest.param(
            lambda: _task(_spec("row-1", prompt=BASE_PROMPT, environment_image="example.invalid/b@sha256:" + "c" * 64)),
            id="grader-machine",
        ),
        pytest.param(
            lambda: _task(_spec("row-1", prompt="Which base is strongest?"), prompt="Which base is strongest?"),
            id="prompt",
        ),
    ],
)
def test_a_template_prompt_with_a_distinct_task_field_keeps_both_tasks(other: Callable[[], TaskSpec]) -> None:
    """One shared template prompt is not a duplicate when the grader, machine, or prompt differ."""
    first = _task(_spec("row-0", prompt=BASE_PROMPT))

    out = dedup_fingerprint_and_tag([first, other()])

    assert len(out.unique_tasks) == 2
    assert out.duplicate_count == 0
    assert out.duplicate_groups == 0


def test_prompt_formatting_variants_of_the_same_task_collapse() -> None:
    tasks = [
        _task(_spec("row-0", prompt="Solve   the  task."), prompt="Solve   the  task."),
        _task(_spec("row-1", prompt="solve the task. "), prompt="solve the task. "),
    ]

    out = dedup_fingerprint_and_tag(tasks)

    assert len(out.unique_tasks) == 1
    assert out.duplicate_count == 1


def test_rows_without_an_embedded_spec_dedup_on_the_whole_row() -> None:
    def row(task_id: str, *, prompt: str, answer: str, dockerfile: str | None = None) -> TaskSpec:
        return TaskSpec(
            task_id=task_id,
            prompt=prompt,
            grader_type=GraderType.RULE_BASED,
            grader_config={"answer": answer},
            dockerfile=dockerfile,
        )

    out = dedup_fingerprint_and_tag(
        [
            row("t1", prompt="What is 2 + 2?", answer="4"),
            row("t2", prompt="what is  2 + 2? ", answer="4"),
            row("t3", prompt="What is 2 + 2?", answer="5"),
            row("t4", prompt="What is 2 + 2?", answer="4", dockerfile="FROM example.invalid/a\n"),
        ]
    )

    assert sorted(task.task_id for task in out.unique_tasks) == ["t1", "t3", "t4"]
    assert out.duplicate_count == 1
    assert out.duplicate_groups == 1
    assert out.identity_basis_counts == {DEDUP_BASIS_ATLAS_ROW: 4}


def test_dedup_receipt_records_the_exact_duplicate_counts() -> None:
    tasks = [_task(_spec(f"row-{index}")) for index in range(4)]

    ref = dedup_output_ref(
        dedup_fingerprint_and_tag(tasks),
        source_id=None,
        tasks_uri="s3://fixture/tasks.parquet",
        tasks_sha256="a" * 64,
        fp_uri="s3://fixture/fingerprints.parquet",
        fp_sha256="b" * 64,
        input_tasks=len(tasks),
    )

    assert ref["input_tasks"] == 4
    assert ref["unique_tasks"] == 1
    assert ref["exact_duplicate_tasks"] == 3
    assert ref["within_source_duplicates"] == 3
    assert ref["exact_duplicate_groups"] == 1
    assert ref["dedup_identity"] == "full_task_spec"
    assert ref["dedup_identity_basis_counts"] == {DEDUP_BASIS_EMBEDDED_SPEC: 4}
