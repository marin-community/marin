# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The frozen seed-zero sample panel: population identity, draw, freeze and readers."""


import pytest
from rigging.filesystem.storage_path import StoragePath

from taskcompendium.models import (
    AnswerType,
    ConversationInput,
    EnvironmentRequirements,
    InlineFile,
    NoGrader,
    PlainText,
    ResourceGroups,
    Source,
    TaskResource,
    TaskSpec,
    TextMessage,
)
from taskcompendium.pipeline.sample_panel import (
    SAMPLE_SEED,
    SAMPLE_SIZE,
    SampleInventory,
    draw_panel,
    freeze_panel,
    panel_digest,
    population_documents,
    population_identity,
)


def _task(index: int, *, oracle: bool = False) -> TaskSpec:
    oracle_resource = (
        TaskResource(path="solution/answer.txt", source=InlineFile(content_base64="c29sdXRpb24=")) if oracle else None
    )
    return TaskSpec(
        id=f"source-row-{index:04d}",
        context=ConversationInput(events=(TextMessage(role="user", content=f"Question {index}: 2+{index}?"),)),
        environment_requirements=EnvironmentRequirements(),
        answer_type=AnswerType.TEXT,
        answer_format=PlainText(),
        grader=NoGrader(reason="fixture"),
        source=Source(dataset="fixture-source", revision="v1", row=str(index), importer_revision="1"),
        resources=ResourceGroups(
            oracle=(oracle_resource,) if oracle_resource is not None else (),
        ),
    )


def _view_rows(tasks) -> list[dict]:
    return [{"task_id": task.id, "task_json": task.model_dump_json(), "normalization_kind": None} for task in tasks]


def _freeze(inventory_kwargs=None, *, retained=None, rows=None, output=None, tmp_path=None):
    population = population_identity(_view_rows(rows or [_task(index) for index in range(retained or 3)]))
    drawn = draw_panel(
        (
            (row["task_id"], row["task_json"])
            for row in _view_rows(rows or [_task(index) for index in range(retained or 3)])
        ),
        retained_tasks=population.retained_tasks,
    )
    return freeze_panel(
        drawn,
        output=StoragePath(str(output or tmp_path / "run")),
        source_id="Fixtures:demo",
        dataset_id="open-athena/demo",
        dataset_revision="0" * 40,
        converter_version="v1",
        input_artifact=str((output or tmp_path / "run") / "input"),
        population=population,
    )


def test_population_identity_names_the_converted_population():
    tasks = [_task(index, oracle=index % 2 == 0) for index in range(5)]
    first = population_identity(_view_rows(tasks))
    second = population_identity(_view_rows(list(reversed(tasks))))
    assert (first.retained_tasks, first.oracle_tasks) == (5, 3)
    assert first.task_specs_sha256 == second.task_specs_sha256


def test_population_identity_collapses_duplicate_tasks_and_skips_rejections():
    rows = _view_rows([_task(0), _task(1)])
    rows.append(dict(rows[0]))
    rows.append({"task_id": "rejected-row", "task_json": None, "normalization_kind": "invalid_reference"})
    identity = population_identity(rows)
    assert identity.retained_tasks == 2
    assert identity.oracle_tasks == 0
    assert identity.task_specs_sha256 == population_identity(_view_rows([_task(0), _task(1)])).task_specs_sha256


def test_draw_panel_is_the_seeded_design():
    tasks = [_task(index) for index in range(SAMPLE_SIZE + 7)]
    rows = _view_rows(tasks)
    first = draw_panel(((row["task_id"], row["task_json"]) for row in rows), retained_tasks=len(tasks))
    second = draw_panel(((row["task_id"], row["task_json"]) for row in list(reversed(rows))), retained_tasks=len(tasks))
    assert [row["task_id"] for row in first] == [row["task_id"] for row in second]
    assert len(first) == SAMPLE_SIZE
    assert len({row["task_id"] for row in first}) == SAMPLE_SIZE
    small = draw_panel(((row["task_id"], row["task_json"]) for row in _view_rows(tasks[:3])), retained_tasks=3)
    assert [row["task_id"] for row in small] == [task.id for task in sorted(tasks[:3], key=lambda task: task.id)]


def test_freeze_writes_the_panel_and_its_inventory(tmp_path):
    inventory = _freeze(tmp_path=tmp_path)
    panel_file = StoragePath(inventory.panel_path)
    assert panel_file.exists()
    evidence = SampleInventory.model_validate_json(StoragePath(inventory.evidence_url).read_text())
    assert evidence == inventory
    assert evidence.qc_panel().source_id == "Fixtures:demo"
    assert evidence.sample_seed == SAMPLE_SEED
    assert evidence.sample_size == min(SAMPLE_SIZE, evidence.retained_tasks)
    assert evidence.execution_qualification == "not_assessed"
    assert evidence.task_specs_sha256 != ""
    documents = list(population_documents(inventory.panel_path))
    assert [document["id"] for document, _ in documents] == sorted(
        row["task_id"] for row in _view_rows([_task(index) for index in range(3)])
    )
    assert all(runtime == {} for _, runtime in documents)


def test_freeze_requires_the_standard_design_size(tmp_path):
    tasks = [_task(index) for index in range(4)]
    population = population_identity(_view_rows(tasks))
    with pytest.raises(ValueError, match="not the standard design"):
        freeze_panel(
            [{"task_id": task.id, "task_json": task.model_dump_json()} for task in tasks[:2]],
            output=StoragePath(str(tmp_path / "run")),
            source_id="Fixtures:demo",
            dataset_id="open-athena/demo",
            dataset_revision="0" * 40,
            converter_version="v1",
            input_artifact=str(tmp_path / "run" / "input"),
            population=population,
        )


def test_freeze_is_deterministic_across_draw_order(tmp_path):
    first = _freeze(tmp_path=tmp_path / "first")
    second = _freeze(tmp_path=tmp_path / "second")
    assert first.panel_sha256 == second.panel_sha256
    assert first.task_specs_sha256 == second.task_specs_sha256
    assert panel_digest(first.panel_path) == panel_digest(second.panel_path)


def test_population_documents_reads_the_frozen_rows_back(tmp_path):
    tasks = [_task(index) for index in range(2)]
    inventory = _freeze(rows=tasks, tmp_path=tmp_path)
    documents = list(population_documents(inventory.panel_path))
    assert [document["id"] for document, _ in documents] == [task.id for task in sorted(tasks, key=lambda task: task.id)]
