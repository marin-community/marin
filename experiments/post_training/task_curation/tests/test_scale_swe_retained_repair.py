# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The Scale-SWE retained-pin re-qualification converter keeps the qualified contracts."""

import json
from pathlib import Path
from types import SimpleNamespace

import pyarrow.parquet as pq
import pytest
from huggingface_hub import hf_hub_download
from taskcompendium.models import Source

from experiments.post_training.task_curation.datasets.scale_swe_retained_repair import convert

RETAINED_REPO = (
    "open-athena/primeintellect-primeintellect-scale-s-9aff2d3c-retained-79a03757ecdc58af80965bfd2b19977663f15a22"
)
RETAINED_REVISION = "cd66a7fa14c91f819dfe89c5576dc4b4763300a5"


class FakeRow:
    """The staged-row shape the converter consumes: id, source locator, parquet columns."""

    def __init__(self, record: dict):
        self.id = record["id"]
        self.source = Source(
            dataset=RETAINED_REPO,
            revision=RETAINED_REVISION,
            row=f"tasks.parquet:{record['path']}",
            importer_revision="test",
        )
        self.data = record


def _rows() -> list[dict]:
    path = Path(hf_hub_download(RETAINED_REPO, "tasks.parquet", repo_type="dataset", revision=RETAINED_REVISION))
    return pq.read_table(path).to_pylist()


@pytest.fixture(scope="module")
def retained() -> list[dict]:
    return _rows()


def _sorted_sample(rows: list[dict], count: int) -> list[dict]:
    return sorted(rows, key=lambda record: record["id"])[:count]


@pytest.mark.data_integration
def test_conversion_keeps_the_task_contract_and_retargets_identity(retained) -> None:
    """The converted row's contracts are byte-identical — the declared build contexts
    ride unchanged (the acceptance run builds and executes them declaratively);
    only id and source retarget."""
    for record in _sorted_sample(retained, 4):
        normalized = convert(FakeRow(record), None)
        produced = json.loads(normalized.task.model_dump_json())
        expected = json.loads(record["task_spec"])
        assert produced["id"] == record["id"]
        for key in set(produced) | set(expected):
            if key in ("id", "source"):
                continue
            assert produced[key] == expected[key], f"{record['id']}: {key} differs"
        assert produced["source"]["dataset"] == RETAINED_REPO
        assert produced["source"]["revision"] == RETAINED_REVISION


@pytest.mark.data_integration
def test_the_retained_rows_keep_their_declared_contexts_and_collect_graders(retained) -> None:
    for record in _sorted_sample(retained, 4):
        task = json.loads(record["task_spec"])
        assert task["grader"]["kind"] == "script"
        assert task["environment_requirements"]["docker_build"] is not None


@pytest.mark.data_integration
def test_a_row_with_a_tampered_hash_refuses(retained) -> None:
    record = dict(_sorted_sample(retained, 1)[0])
    record["task_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="recorded content hash"):
        convert(FakeRow(record), None)


def test_a_row_without_a_serialized_spec_refuses() -> None:
    row = SimpleNamespace(id="row-0", data={"path": "row-0", "task_spec": None, "task_sha256": "1" * 64})
    with pytest.raises(ValueError, match="no serialized TaskSpec"):
        convert(row, None)
