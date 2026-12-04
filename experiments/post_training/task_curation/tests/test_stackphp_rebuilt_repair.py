# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The stackphp rebuilt-image repair converter reproduces the republished release rows."""

import json
from pathlib import Path
from types import SimpleNamespace

import pyarrow.parquet as pq
import pytest
from huggingface_hub import hf_hub_download
from taskcompendium.models import Source

from experiments.post_training.task_curation.datasets.harbor_cohort.stackphp_rebuilt_repair import (
    REBUILT_IMAGE,
    convert,
)

DECLARED_REPO = (
    "open-athena/task-trove-laion-exp-rpt-stack-php-la-f36f9e0b-retained-3a3c2f6f1f8fa816567f2aca465e1de82b48d271"
)
DECLARED_REVISION = "bd558ebd2a1a1c754c093f8a48cb7ca91625c9fd"
REPUBLISHED_REVISION = "a521622ebe9ad02678577be37e78406b82dd7558"


class FakeRow:
    """The staged-row shape the converter consumes: id, source locator, parquet columns."""

    def __init__(self, record: dict):
        self.id = record["id"]
        self.source = Source(
            dataset=DECLARED_REPO,
            revision=DECLARED_REVISION,
            row=f"tasks.parquet:{record['path']}",
            importer_revision="test",
        )
        self.data = record


def _rows(repo: str, revision: str) -> list[dict]:
    path = Path(hf_hub_download(repo, "tasks.parquet", repo_type="dataset", revision=revision))
    return pq.read_table(path).to_pylist()


@pytest.fixture(scope="module")
def populations() -> dict[str, dict[str, dict]]:
    """The declared and republished rows keyed by the declared release's row id."""
    declared = {record["id"]: record for record in _rows(DECLARED_REPO, DECLARED_REVISION)}
    republished = {record["id"]: record for record in _rows(DECLARED_REPO, REPUBLISHED_REVISION)}
    assert len(declared) == len(republished) == 462
    return {"declared": declared, "republished": republished}


@pytest.mark.data_integration
def test_conversion_reproduces_the_republished_rows(populations) -> None:
    """The converter's rows equal the republished rows outside the retargeted identity fields."""
    for row_id in sorted(populations["declared"])[:8]:
        normalized = convert(FakeRow(populations["declared"][row_id]), None)
        produced = json.loads(normalized.task.model_dump_json())
        expected = json.loads(populations["republished"][row_id]["task_spec"])
        for key in set(produced) | set(expected):
            if key in ("id", "source"):
                continue
            assert produced[key] == expected[key], f"{row_id}: {key} differs"


@pytest.mark.data_integration
def test_the_repair_pins_both_environments(populations) -> None:
    """Every converted row pins actor and grader onto the rebuilt image with no build context."""
    for row_id in sorted(populations["declared"])[:8]:
        normalized = convert(FakeRow(populations["declared"][row_id]), None)
        task = normalized.task
        actor = task.environment_requirements
        assert actor.docker_build is None and actor.docker_image == REBUILT_IMAGE
        grader = task.grader.environment
        assert grader is not None
        assert grader.docker_build is None and grader.docker_image == REBUILT_IMAGE


@pytest.mark.data_integration
def test_a_row_with_a_tampered_hash_refuses(populations) -> None:
    record = dict(populations["declared"][sorted(populations["declared"])[0]])
    record["task_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="recorded content hash"):
        convert(FakeRow(record), None)


def test_a_row_without_a_serialized_spec_refuses() -> None:
    row = SimpleNamespace(
        id="row",
        source=Source(dataset=DECLARED_REPO, revision=DECLARED_REVISION, row="tasks.parquet:0", importer_revision="t"),
        data={"task_spec": None, "task_sha256": "0" * 64, "path": "tasks.parquet:0"},
    )

    with pytest.raises(ValueError, match="carries no serialized TaskSpec"):
        convert(row, None)
