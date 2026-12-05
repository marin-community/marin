# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The code-contests repair re-measures the retained release's canonical rows."""

import hashlib
import json

import pyarrow.parquet as pq
import pytest
from huggingface_hub import hf_hub_download
from pydantic import ValidationError
from taskcompendium.models import ScriptGrader, TaskSpec
from taskcompendium.pipeline.models import ImportRejection, RawRow, Source

from experiments.post_training.task_curation.datasets.tasktrove import code
from experiments.post_training.task_curation.datasets.tasktrove.code_contests_repair import (
    INGEST_CONVERTER,
    convert,
)
from experiments.post_training.task_curation.ingest_stages.converter_binding import load_converter
from experiments.post_training.task_curation.tests.conversion import fixture_context

RELEASE_REPO = (
    "open-athena/task-trove-dcagent-code-contests-nobl-19de283b-retained-e4711cd382f7dfa44970effd9131431e0d7428bd"
)
RELEASE_REVISION = "2aa1688201ab017b394267bcdf6648d6c25f45d8"


def parent_context():
    """The context the source pipeline supplies, from the maintained fixture builder."""
    recipe = next(
        source.config for source in code.sources() if source.info.id == "TaskTrove:DCAgent__code-contests-noblock"
    )
    return fixture_context(recipe)


def release_row(record: dict) -> RawRow:
    return RawRow(
        record["path"],
        Source(dataset=RELEASE_REPO, revision=RELEASE_REVISION, row=record["path"], importer_revision="repair"),
        record,
    )


def published_case_count(record: dict) -> int:
    document = json.loads(record["task_spec"])
    return sum(1 for item in document["resources"]["verifier"] if "cases/input_" in str(item.get("path", "")))


@pytest.fixture(scope="module")
def first_row():
    path = hf_hub_download(
        repo_id=RELEASE_REPO,
        repo_type="dataset",
        filename="tasks.parquet",
        revision=RELEASE_REVISION,
    )
    return release_row(pq.read_table(path).slice(0, 1).to_pylist()[0])


def test_binding_declares_the_campaign_controls():
    assert (
        load_converter("experiments.post_training.task_curation.datasets.tasktrove.code_contests_repair").convert
        is INGEST_CONVERTER.convert
    )


@pytest.mark.data_integration
def test_convert_verifies_the_hash_and_keeps_the_pinned_grader(first_row):
    result = convert(first_row, parent_context())
    assert not isinstance(result, ImportRejection)
    task = result.task
    assert task.id == first_row.id and task.source == first_row.source
    assert isinstance(task.grader, ScriptGrader)
    published = json.loads(first_row.data["task_spec"])["grader"]["environment"]["docker_image"]
    assert task.grader.environment.docker_image == published
    assert task.grader.environment.packages_lock is None
    # The re-measure premise at this pin: the published case set survives the repair.
    published_count = published_case_count(first_row.data)
    assert published_count >= 5
    verifier_paths = [resource.path for resource in task.resources.verifier]
    assert sum(1 for path in verifier_paths if "cases/input_" in path) == published_count
    assert {change.field for change in result.changes} == {"source"}


@pytest.mark.data_integration
def test_oracleless_population_runs_the_no_oracle_control(first_row):
    result = convert(first_row, parent_context())
    assert not isinstance(result, ImportRejection)
    oracle_paths = {resource.path for resource in result.task.resources.oracle}
    assert "solution/solve.sh" not in oracle_paths
    assert INGEST_CONVERTER.controls.golden(result.task) is None


def test_convert_rejects_a_row_that_differs_from_its_recorded_hash():
    row = RawRow(
        "broken",
        Source(dataset=RELEASE_REPO, revision=RELEASE_REVISION, row="broken", importer_revision="repair"),
        {
            "path": "broken",
            "task_spec": json.dumps({"id": "tampered"}),
            "task_sha256": "0" * 64,
        },
    )
    with pytest.raises(ValueError, match="differs from its recorded content hash"):
        convert(row, parent_context())


@pytest.mark.data_integration
def test_parse_refuses_a_grader_environment_with_a_rebuild_surface(first_row):
    # The TaskSpec model itself refuses image + lock combinations before the repair runs.
    task = convert(first_row, parent_context()).task
    locked_environment = task.grader.environment.model_copy(
        update={"packages_lock": "s3://fixture/images/requirements.lock"}
    )
    locked = task.model_copy(update={"grader": task.grader.model_copy(update={"environment": locked_environment})})
    with pytest.raises(ValidationError):
        TaskSpec.model_validate_json(locked.model_dump_json())


@pytest.mark.data_integration
def test_convert_rejects_a_grader_environment_without_a_pinned_image(first_row):
    # A lock-only grader environment parses; the repair refuses any surface that is
    # not the release's own digest-pinned image.
    task = convert(first_row, parent_context()).task
    locked_environment = task.grader.environment.model_copy(
        update={"docker_image": None, "packages_lock": "s3://fixture/images/requirements.lock"}
    )
    locked = task.model_copy(update={"grader": task.grader.model_copy(update={"environment": locked_environment})})
    serialized = locked.model_dump_json()
    row = RawRow(
        "locked",
        locked.source,
        {
            "path": "locked",
            "task_spec": serialized,
            "task_sha256": hashlib.sha256(serialized.encode()).hexdigest(),
        },
    )
    with pytest.raises(ValueError, match="digest-pinned image"):
        convert(row, parent_context())
