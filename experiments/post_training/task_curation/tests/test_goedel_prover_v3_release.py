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
from taskcompendium.convert.script_grader import script_package
from taskcompendium.models import (
    AnswerType,
    EnvironmentRequirements,
    GraderMachine,
    PlainText,
    ScriptGrader,
    StdoutReward,
    TaskSpec,
    TextMessage,
)
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import ImportRejection, RawRow
from taskcompendium.runtime.resources import inline_resource

from experiments.post_training.task_curation.datasets.lean import goedel_prover_v3_release as release

FIXTURE_IMAGE = (
    "ghcr.io/marin-community/rollout-images@sha256:" "0000000000000000000000000000000000000000000000000000000000000000"
)
ANSWER_PATH = "/app/answer.txt"
GRADER_TIMEOUT = 450.0
Contract = tuple[str, str]


def _task(row: RawRow, prefix: str, statement: str) -> TaskSpec:
    environment = EnvironmentRequirements.model_validate(
        {"docker_image": FIXTURE_IMAGE, "command_semantics": "linux_process"}
    )
    package = script_package(
        (inline_resource("grade.py", b"print(0.0)"),),
        {"prefix": prefix, "statement": statement, "target": "goal"},
        environment=environment,
        timeout=GRADER_TIMEOUT,
        answer_path=ANSWER_PATH,
    )
    grader = ScriptGrader(
        argv=("python3", "/tests/grade.py"),
        cwd="/",
        placement=GraderMachine(environment=environment),
        answer_path=ANSWER_PATH,
        reward=StdoutReward(),
        timeout=GRADER_TIMEOUT,
    )
    task = TaskSpec.model_validate(
        {
            "id": row.id,
            "context": {"events": [TextMessage(role="user", content="Prove `goal`.").model_dump()]},
            "environment_requirements": EnvironmentRequirements(),
            "answer_type": AnswerType.TEXT,
            "answer_format": PlainText(),
            "grader": grader,
            "source": row.source,
        }
    )
    return task.model_copy(
        update={"resources": task.resources.model_copy(update={"verifier": tuple(package.resources)})}
    )


def convert(row: RawRow, _context: ConversionContext) -> TaskSpec | ImportRejection:
    """A stand-in converter whose rows already carry their frozen contract."""
    contract = row.data["contract"]
    if isinstance(contract, str):
        contract = json.loads(contract)
    if contract is None:
        return unsupported("missing_main_lean", "no whole-file read")
    return _task(row, *contract)


def test_one_task_per_contract_in_upstream_order():
    contracts = [
        ("import Mathlib", "theorem goal : True :="),
        ("import Mathlib\ntheorem helper : True := trivial", "theorem goal : True :="),
        ("import Mathlib", "theorem goal : True :="),
    ]
    records = [(index, {"segment": 0, "contract": contract}) for index, contract in enumerate(contracts)]
    rows = release.cohort_rows("iter1", records, release.conversion_context(), convert)
    assert [row.id for row in rows] == ["goedel-iter1-0", "goedel-iter1-1"]


def test_a_rejected_row_and_a_continuation_segment_add_nothing():
    records = [
        (0, {"segment": 0, "contract": None}),
        (1, {"segment": 3, "contract": ("import Mathlib", "theorem goal : True :=")}),
    ]
    assert release.cohort_rows("iter2", records, release.conversion_context(), convert) == []


def test_a_release_row_records_its_task_hash_and_source_row():
    records = [(0, {"segment": 0, "contract": ("import Mathlib", "theorem goal : True :=")})]
    rows = release.cohort_rows("iter1", records, release.conversion_context(), convert)
    (row,) = rows
    assert (row.id, row.path, row.runtime) == ("goedel-iter1-0", "goedel-iter1-0", "{}")
    assert row.task_sha256 == hashlib.sha256(row.task_spec.encode()).hexdigest()
    assert json.loads(row.task_spec)["source"]["row"] == "iter1/train.parquet:0"


def _write_source(path, contracts: list[Contract | None]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.table(
        {
            "segment": [0] * len(contracts),
            "contract": [None if contract is None else json.dumps(contract) for contract in contracts],
        }
    )
    pq.write_table(table, path)


def _pinned(tmp_path, contracts: list[Contract | None]):
    paths = {}
    for iteration in release.ITERATIONS:
        path = tmp_path / iteration / "train.parquet"
        _write_source(path, contracts)
        paths[f"{iteration}/train.parquet"] = path
    return paths


def test_build_refuses_a_file_that_is_not_the_pinned_source(tmp_path, monkeypatch):
    paths = _pinned(tmp_path, [("import Mathlib", "theorem goal : True :=")])
    monkeypatch.setattr(release, "SOURCE_SHA256", tuple((name, "0" * 64) for name in paths))
    with pytest.raises(ValueError, match="differs from the pinned upstream file"):
        release.build(paths, tmp_path / "tasks.parquet", convert=convert)


def test_building_the_same_rows_twice_writes_the_same_bytes(tmp_path, monkeypatch):
    paths = _pinned(tmp_path, [("import Mathlib", "theorem goal : True :=")])
    monkeypatch.setattr(
        release, "SOURCE_SHA256", {name: release.file_sha256(StoragePath(str(path))) for name, path in paths.items()}
    )
    first, second = tmp_path / "one.parquet", tmp_path / "two.parquet"
    assert release.build(paths, first, convert=convert) == len(release.ITERATIONS)
    release.build(paths, second, convert=convert)
    assert release.file_sha256(StoragePath(str(first))) == release.file_sha256(StoragePath(str(second)))
    assert pq.read_table(first).to_pylist()[0]["id"] == "goedel-iter1-0"
    assert pq.read_table(first).schema.names == ["id", "path", "task_spec", "task_sha256", "runtime"]
