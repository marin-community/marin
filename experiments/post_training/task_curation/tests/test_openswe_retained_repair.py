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
SERVED_REPO = (
    "open-athena/task-trove-gair-openswe-openswe-oss-2ac88a44-retained-7db96f851f1115c0bad220b3d1c6b46019ff5fe1"
)
SERVED_REVISION = "9ddffef73c66e3bd05827308ae8fa3c68627474e"
"""The readmission's pin: the retained release the first repair landing published and
serves — the first run's census pre-dated the acceptance-evidence classification wiring
(9726cbec8d sealed 9 minutes after its execution revision), so the readmission re-runs
publication over the served release at the wired tip."""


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


@pytest.mark.data_integration
def test_the_golden_control_is_the_gate_oracle_arm(retained) -> None:
    for record in _sorted_sample(retained, 2):
        task = json.loads(record["task_spec"])
        assert golden(TaskSpec.model_validate_json(record["task_spec"])).command == GOLDEN_COMMAND
        assert task["grader"]["kind"] == "script"


@pytest.mark.data_integration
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


@pytest.fixture(scope="module")
def served() -> list[dict]:
    path = Path(hf_hub_download(SERVED_REPO, "tasks.parquet", repo_type="dataset", revision=SERVED_REVISION))
    return pq.read_table(path).to_pylist()


@pytest.mark.data_integration
def test_the_served_release_rows_keep_the_readmission_contracts(served) -> None:
    """The readmission pins the served release: every row verifies against its recorded
    content hash, keeps its executable grader, and retargets onto the served pin — the
    first landing published these rows, so the readmission re-qualifies exactly them."""
    assert len(served) > 0
    for record in _sorted_sample(served, 4):
        row = FakeRow({**record})
        row.source = Source(
            dataset=SERVED_REPO, revision=SERVED_REVISION, row=f"tasks.parquet:{record['path']}", importer_revision="t"
        )
        normalized = convert(row, None)
        produced = json.loads(normalized.task.model_dump_json())
        expected = json.loads(record["task_spec"])
        assert produced["id"] == record["id"]
        for key in set(produced) | set(expected):
            if key in ("id", "source"):
                continue
            assert produced[key] == expected[key], f"{record['id']}: {key} differs"
        assert produced["source"]["dataset"] == SERVED_REPO
        assert produced["source"]["revision"] == SERVED_REVISION


def test_the_readmission_landing_retired_the_stale_projection_doc() -> None:
    """The readmission's landing (20ab2e64bf) re-measured the population the Q1
    reconciliation's placeholder doc said needed re-measuring, so the placeholder is
    retired: an Available declaration under that stale empty-admission doc reads Pending
    with both typed claims at the snapshot boundary, while the landed admission's own
    receipts serve the row. The readmission leaves no doc — the pin passes through
    unverifiable-offline, exactly like the SWE-Lego shape it follows."""
    doc = Path(__file__).parents[1] / "datasets/openswe_oss/qualification.json"
    assert not doc.exists()
