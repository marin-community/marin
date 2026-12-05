# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The code-contests built-image repair republishes the envelopes' reward payload."""

import pyarrow.parquet as pq
import pytest
from huggingface_hub import hf_hub_download
from taskcompendium.models import ScriptGrader
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import ImportRejection, RawRow, Source

from experiments.post_training.task_curation.datasets.tasktrove.code_contests_built_image_repair import (
    INGEST_CONVERTER,
    convert,
)
from experiments.post_training.task_curation.ingest_stages.converter_binding import load_converter

RELEASE_REPO = "open-athena/tasktrove-code-contests-taskcompendium-20261112"
RELEASE_REVISION = "5b43c6f4c2322a5808e4dbdfaf4f0052037d3607"


def parent_context():
    """The context the identity-style repair runs under: no grader environment is built."""
    return ConversionContext({}, None)


def envelope_row(record: dict) -> RawRow:
    return RawRow(
        record["path"],
        Source(dataset=RELEASE_REPO, revision=RELEASE_REVISION, row=record["path"], importer_revision="repair"),
        record,
    )


@pytest.fixture(scope="module")
def first_row():
    path = hf_hub_download(
        repo_id=RELEASE_REPO,
        repo_type="dataset",
        filename="tasks.parquet",
        revision=RELEASE_REVISION,
    )
    return envelope_row(pq.read_table(path).slice(0, 1).to_pylist()[0])


def test_binding_declares_the_campaign_controls():
    assert (
        load_converter(
            "experiments.post_training.task_curation.datasets.tasktrove.code_contests_built_image_repair"
        ).convert
        is INGEST_CONVERTER.convert
    )


@pytest.mark.data_integration
def test_convert_rebinds_the_v4_reward_payload_and_keeps_the_built_image(first_row):
    result = convert(first_row, parent_context())
    assert not isinstance(result, ImportRejection)
    task = result.task
    assert task.id == first_row.id and task.source == first_row.source
    assert isinstance(task.grader, ScriptGrader)
    # The grader environment is the digest-pinned ghcr image the release built —
    # the same image the converter-v4 release serves — kept byte-for-byte.
    environment = task.grader.environment
    assert environment.docker_image is not None and environment.docker_image.startswith("ghcr.io/")
    # The reward payload reads the structured verdict now.
    assert len(task.grader.reward.files) == 1
    verdict = task.grader.reward.files[0]
    assert verdict.path == "/logs/verifier/verdict.json" and verdict.format == "verdict_json"
    assert verdict.key == "reward"
    fields = {change.field for change in result.changes}
    assert "grader.reward" in fields and fields <= {"id", "source", "grader.reward"}
    reward_change = next(change for change in result.changes if change.field == "grader.reward")
    assert "/logs/verifier/reward.txt" in reward_change.original
    assert "/logs/verifier/verdict.json" in reward_change.replacement
    # Every other task contract stays byte-identical.
    assert task.resources == result.task.resources
    assert task.context == result.task.context


@pytest.mark.data_integration
def test_oracleless_population_runs_the_no_oracle_control(first_row):
    result = convert(first_row, parent_context())
    assert not isinstance(result, ImportRejection)
    oracle_paths = {resource.path for resource in result.task.resources.oracle}
    assert "solution/solve.sh" not in oracle_paths
    assert INGEST_CONVERTER.controls.golden(result.task) is None


def test_convert_rejects_a_non_script_grader():
    row = RawRow(
        "broken",
        Source(dataset=RELEASE_REPO, revision=RELEASE_REVISION, row="broken", importer_revision="repair"),
        {"path": "broken", "lowered_task_spec": "not-a-json-envelope"},
    )
    with pytest.raises(ValueError, match="no parsable TaskSpec"):
        convert(row, parent_context())
