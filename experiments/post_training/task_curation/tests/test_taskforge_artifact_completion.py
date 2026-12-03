# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
import runpy
from pathlib import Path
from xml.sax.saxutils import escape

import pytest
from taskcompendium.models import Source, TaskSpec
from taskcompendium.pipeline.conversion import convert_row
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import NormalizedTask, RawRow
from taskcompendium.runtime.resources import resource_bytes

from experiments.post_training.task_curation.datasets.taskforge_artifact_completion import REPO, REVISION, sources

FIXTURE = Path(__file__).with_name("fixtures") / "taskforge-artifact-completion.json"
ROWS = json.loads(FIXTURE.read_text())


def convert_published_row(data, split):
    source = next(source for source in sources() if source.info.subset == split)
    row = RawRow(
        f"atlas-{data['task_id']}",
        Source(dataset=REPO, revision=REVISION, row=data["task_id"], importer_revision=source.version),
        data,
    )
    converted = convert_row(row, source.config.convert, ConversionContext({}, None))
    assert isinstance(converted, NormalizedTask)
    return converted.task


@pytest.mark.parametrize("data", ROWS, ids=lambda row: row["task_id"])
def test_conversion_preserves_public_task_and_private_grader(data):
    task = convert_published_row(data, data["split"])
    published = TaskSpec.model_validate_json(data["task_json"])
    assert task.model_dump(exclude={"id", "source", "resources"}) == published.model_dump(
        exclude={"id", "source", "resources"}
    )
    assert task.id == f"atlas-{published.id}"
    assert task.resources.worker == published.resources.worker
    assert task.resources.all == published.resources.all
    assert task.resources.verifier == published.resources.verifier
    case = json.loads(data["case_json"])
    assert resource_bytes(task.resources.oracle[0]).decode() == case["solution"]
    assert {resource.path for resource in task.resources.worker}.isdisjoint(
        resource.path for resource in (*task.resources.verifier, *task.resources.oracle)
    )
    assert task.source.dataset == REPO and task.source.revision == REVISION


@pytest.mark.parametrize("data", [row for row in ROWS if row["split"] != "train"], ids=lambda row: row["task_id"])
def test_training_conversion_refuses_heldout_rows(data):
    with pytest.raises(ValueError, match="another split"):
        convert_published_row(data, "train")


def test_converted_grader_requires_correct_artifact_at_required_path(tmp_path):
    data = ROWS[0]
    task = convert_published_row(data, "calibration")
    resources = {resource.path: resource_bytes(resource) for resource in task.resources.verifier}
    grader_path = tmp_path / "grade.py"
    grader_path.write_bytes(resources["grade.py"])
    grade_path = runpy.run_path(str(grader_path))["grade_path"]
    config = json.loads(resources["config.json"])
    output = tmp_path / config["answer_path"].lstrip("/")
    output.parent.mkdir(parents=True)
    correct = f"<answer>{escape(json.loads(data['case_json'])['answer'])}</answer>"

    assert grade_path(output, "xml", config["expected"])["reward"] == 0
    (output.parent / "wrong-answer.xml").write_text(correct)
    assert grade_path(output, "xml", config["expected"])["reward"] == 0
    output.write_text(correct)
    assert grade_path(output, "xml", config["expected"])["reward"] == 1
    output.write_text("<answer>wrong</answer>")
    assert grade_path(output, "xml", config["expected"])["reward"] == 0
