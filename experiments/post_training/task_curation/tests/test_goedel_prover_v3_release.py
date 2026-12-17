# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The whole-file Goedel-ProVer-V3 cohort: one task per frozen contract, and its pin."""

import hashlib
import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.convert.answers import unsupported
from taskcompendium.models import TaskSpec
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import ImportRejection, RawRow

from experiments.post_training.task_curation.datasets.lean import goedel_prover_v3_release as release
from experiments.post_training.task_curation.datasets.lean.lean_grade import Contract
from experiments.post_training.task_curation.datasets.lean.proofs import proof_task

Fields = tuple[str, str]
STATEMENT = "theorem goal : True :="
TARGET = "goal"


def convert(row: RawRow, context: ConversionContext) -> TaskSpec | ImportRejection:
    """A stand-in converter whose rows already carry their frozen contract, or ``None`` if rejected."""
    fields = row.data["contract"]
    if isinstance(fields, str):
        fields = json.loads(fields)
    if fields is None:
        return unsupported("missing_main_lean", "no whole-file read")
    return proof_task(row, context, Contract(*fields, TARGET), "Prove `goal`.", {})


def test_one_task_per_contract_in_upstream_order():
    contracts = [
        ("import Mathlib", STATEMENT),
        ("import Mathlib\ntheorem helper : True := trivial", STATEMENT),
        ("import Mathlib", STATEMENT),
    ]
    records = [(index, {"segment": 0, "contract": contract}) for index, contract in enumerate(contracts)]
    rows = release.cohort_rows("iter1", records, release.conversion_context(), convert)
    assert [row.id for row in rows] == ["goedel-iter1-0", "goedel-iter1-1"]


def test_a_rejected_row_and_a_continuation_segment_add_nothing():
    records = [(0, {"segment": 0, "contract": None}), (1, {"segment": 3, "contract": ("import Mathlib", STATEMENT)})]
    assert release.cohort_rows("iter2", records, release.conversion_context(), convert) == []


def test_a_release_row_records_its_task_hash_and_source_row():
    records = [(0, {"segment": 0, "contract": ("import Mathlib", STATEMENT)})]
    rows = release.cohort_rows("iter1", records, release.conversion_context(), convert)
    (row,) = rows
    assert (row.id, row.path, row.runtime) == ("goedel-iter1-0", "goedel-iter1-0", "{}")
    assert row.task_sha256 == hashlib.sha256(row.task_spec.encode()).hexdigest()
    assert json.loads(row.task_spec)["source"]["row"] == "iter1/train.parquet:0"


def _write_source(path, contracts: list[Fields | None]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.table(
        {
            "segment": [0] * len(contracts),
            "contract": [None if contract is None else json.dumps(contract) for contract in contracts],
        }
    )
    pq.write_table(table, path)


def _pinned(tmp_path, contracts: list[Fields | None]) -> dict[str, object]:
    paths = {}
    for iteration in release.ITERATIONS:
        path = tmp_path / iteration / "train.parquet"
        _write_source(path, contracts)
        paths[f"{iteration}/train.parquet"] = path
    return paths


def _pin_sources(paths, monkeypatch) -> None:
    monkeypatch.setattr(
        release,
        "SOURCE_SHA256",
        tuple((name, release.file_sha256(StoragePath(str(path)))) for name, path in paths.items()),
    )


def test_a_file_that_is_not_the_pinned_source_is_refused(tmp_path, monkeypatch):
    paths = _pinned(tmp_path, [("import Mathlib", STATEMENT)])
    monkeypatch.setattr(release, "SOURCE_SHA256", tuple((name, "0" * 64) for name in paths))
    with pytest.raises(ValueError):
        release.cohort_rows_for(paths, convert=convert)


def test_the_same_rows_convert_to_the_same_cohort(tmp_path, monkeypatch):
    paths = _pinned(tmp_path, [("import Mathlib", STATEMENT)])
    _pin_sources(paths, monkeypatch)
    first = release.cohort_rows_for(paths, convert=convert)
    second = release.cohort_rows_for(paths, convert=convert)
    assert first == second
    assert [row.id for row in first] == ["goedel-iter1-0", "goedel-iter2-0"]


def test_a_cohort_that_is_not_the_published_release_is_refused(tmp_path):
    pq.write_table(pa.Table.from_pylist([], schema=release.COHORT_SCHEMA), tmp_path / "tasks.parquet")
    with pytest.raises(ValueError):
        release.verify_pin(tmp_path / "tasks.parquet")
