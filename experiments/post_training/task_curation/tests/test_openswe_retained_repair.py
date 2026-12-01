# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The openswe retained-pin re-qualification converter keeps the admitted contracts."""

import json
from pathlib import Path
from types import SimpleNamespace

import pyarrow.parquet as pq
import pytest
from huggingface_hub import hf_hub_download
from taskcompendium.models import Source, TaskSpec

from experiments.post_training.task_curation.datasets.openswe.retained_repair import (
    GOLDEN_COMMAND,
    convert,
    golden,
)

RETAINED_REPO = (
    "open-athena/task-trove-gair-openswe-openswe-oss-2ac88a44-retained-d6758d9dcf16f52a0c8b13edb679953109966e2e"
)
RETAINED_REVISION = "d1e1b47c7e07bfd690d47652b63333c1421a6411"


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


def test_conversion_keeps_the_task_contract_and_retargets_identity(retained) -> None:
    """The converted row's contracts are byte-identical; only id and source retarget."""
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


def test_the_golden_control_is_the_gate_oracle_arm(retained) -> None:
    for record in _sorted_sample(retained, 2):
        task = json.loads(record["task_spec"])
        assert golden(TaskSpec.model_validate_json(record["task_spec"])).command == GOLDEN_COMMAND
        assert task["grader"]["kind"] == "script"


def test_a_row_with_a_tampered_hash_refuses(retained) -> None:
    record = dict(_sorted_sample(retained, 1)[0])
    record["task_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="recorded content hash"):
        convert(FakeRow(record), None)


def test_a_row_without_a_serialized_spec_refuses() -> None:
    row = SimpleNamespace(
        id="row",
        source=Source(dataset=RETAINED_REPO, revision=RETAINED_REVISION, row="tasks.parquet:0", importer_revision="t"),
        data={"task_spec": None, "task_sha256": "0" * 64, "path": "tasks.parquet:0"},
    )

    with pytest.raises(ValueError, match="carries no serialized TaskSpec"):
        convert(row, None)
