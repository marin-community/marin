# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The inferredbugs rebuilt-image repair converter reproduces the republished release rows."""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pyarrow.parquet as pq
import pytest
from huggingface_hub import hf_hub_download
from taskcompendium.models import Source

from experiments.post_training.task_curation.datasets.tasktrove.inferredbugs_rebuilt_repair import (
    REBUILT_IMAGE,
    convert,
)

DECLARED_REPO = "open-athena/dcagent__inferredbugs-sandboxes-verifier-2d30ecc2-taskspec-20261124g"
DECLARED_REVISION = "cd4bb8d62e207b5683553691f2ea693040a36eaf"
REPUBLISHED_REPO = (
    "open-athena/task-trove-dcagent-inferredbugs-sandb-2d30ecc2-retained-f2f63f90ff0518c6c52b4b770bce790442cf2d51"
)
REPUBLISHED_REVISION = "7c2933b49cbc029521670751d850d80b72ba4582"


class FakeRow:
    """The staged-row shape the converter consumes: id, source locator, parquet columns."""

    def __init__(self, record: dict):
        self.id = json.loads(record["task_spec"])["id"]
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
    """The declared and republished rows keyed by content fingerprint, downloaded once."""
    declared = {_fingerprint(record["task_spec"]): record for record in _rows(DECLARED_REPO, DECLARED_REVISION)}
    republished = {_fingerprint(record["task_spec"]): record for record in _rows(REPUBLISHED_REPO, REPUBLISHED_REVISION)}
    assert len(declared) == len(republished) == 9659
    return {"declared": declared, "republished": republished}


def _fingerprint(serialized: str) -> str:
    """The content identity outside the fields the repair retargets or re-pins."""
    document = json.loads(serialized)
    document = {key: value for key, value in document.items() if key not in ("id", "source")}
    for environment_key in ("environment_requirements",):
        document[environment_key] = {
            key: value
            for key, value in (document.get(environment_key) or {}).items()
            if key not in ("docker_image", "docker_build")
        }
    grader = document.get("grader")
    if isinstance(grader, dict) and grader.get("environment"):
        grader["environment"] = {
            key: value for key, value in grader["environment"].items() if key not in ("docker_image", "docker_build")
        }
    return hashlib.sha256(json.dumps(document, sort_keys=True).encode()).hexdigest()


def _sample(populations: dict, count: int) -> list[str]:
    return sorted(populations["declared"])[:count]


@pytest.mark.data_integration
def test_conversion_reproduces_the_republished_rows(populations) -> None:
    """The converter's rows equal the republished rows outside the retargeted identity fields."""
    for fingerprint in _sample(populations, 8):
        declared = populations["declared"][fingerprint]
        republished = populations["republished"][fingerprint]
        normalized = convert(FakeRow(declared), None)
        produced = json.loads(normalized.task.model_dump_json())
        expected = json.loads(republished["task_spec"])
        for key in set(produced) | set(expected):
            if key in ("id", "source"):
                continue
            if key == "environment_requirements":
                assert produced[key] == expected[key], f"{fingerprint}: actor environment differs"
                continue
            if key == "grader":
                for grader_key in set(produced[key]) | set(expected[key]):
                    assert (
                        produced[key][grader_key] == expected[key][grader_key]
                    ), f"{fingerprint}: grader.{grader_key} differs"
                continue
            assert produced[key] == expected[key], f"{fingerprint}: {key} differs"


@pytest.mark.data_integration
def test_the_repair_pins_both_environments(populations) -> None:
    """Every converted row pins actor and grader onto the rebuilt image with no build context."""
    for fingerprint in _sample(populations, 8):
        normalized = convert(FakeRow(populations["declared"][fingerprint]), None)
        task = normalized.task
        actor = task.environment_requirements
        assert actor.docker_build is None and actor.docker_image == REBUILT_IMAGE
        grader = task.grader.environment
        assert grader is not None
        assert grader.docker_build is None and grader.docker_image == REBUILT_IMAGE


@pytest.mark.data_integration
def test_a_row_with_a_tampered_hash_refuses(populations) -> None:
    """A row whose recorded content hash does not cover its bytes fails closed."""
    record = dict(populations["declared"][next(iter(sorted(populations["declared"])))])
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
