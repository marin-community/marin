# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The private controls field round-trips without changing either task representation."""

import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from pydantic import ValidationError
from taskcompendium.convert.answers import numeric_answer_task
from taskcompendium.models import Source, TaskSpec
from taskcompendium.pipeline.models import RawRow
from taskcompendium.runtime.resources import inline_resource

from experiments.post_training.task_curation.lowered_envelope import LOWERED_TASK_SPEC_COLUMN, LoweredSpec, MachineShape
from experiments.post_training.task_curation.taskforge_release_controls import (
    CONTROLS_COLUMN,
    ReleaseSubmission,
    decode_release_controls,
    encode_release_controls,
)

WORKPIECE_HASH = "a" * 64


@pytest.fixture
def task() -> TaskSpec:
    source = Source(dataset="release-fixture", revision="test", row="0", importer_revision="test")
    result = numeric_answer_task(
        RawRow("arithmetic", source, {}), prompt="What is 3 + 4?", answer="7", tolerance_abs=0, tolerance_rel=0
    )
    assert isinstance(result, TaskSpec)
    return result


@pytest.fixture
def pair() -> tuple[ReleaseSubmission, ReleaseSubmission]:
    return ReleaseSubmission(reply="7"), ReleaseSubmission(reply="8", files=(inline_resource("candidate.txt", b"8\n"),))


def encoded(
    task_payload: str, pair: tuple[ReleaseSubmission, ReleaseSubmission], runtime_payload: str | None = None
) -> str:
    return encode_release_controls(
        task_payload=task_payload,
        runtime_payload=runtime_payload,
        workpiece_sha256=WORKPIECE_HASH,
        golden_index=0,
        negative_index=3,
        golden=pair[0],
        negative=pair[1],
        negative_outcome="no_credit",
    )


@pytest.mark.parametrize("lowered", [False, True])
def test_release_preserves_task_and_control_pair_across_parquet(tmp_path, task, pair, lowered):
    runtime = MachineShape(cpus=1, memory_mb=1024)
    if lowered:
        column = LOWERED_TASK_SPEC_COLUMN
        task_payload = json.dumps(LoweredSpec(task, runtime, MachineShape()).envelope())
        runtime_payload = None
    else:
        column = "task_spec"
        task_payload = task.model_dump_json()
        runtime_payload = '{"task_machine":{"cpus":1,"memory_mb":1024}}'
    row = {"path": task.id, column: task_payload, CONTROLS_COLUMN: encoded(task_payload, pair, runtime_payload)}
    if runtime_payload is not None:
        row["runtime"] = runtime_payload
    path = tmp_path / "tasks.parquet"
    pq.write_table(pa.Table.from_pylist([row]), path)

    [readback] = pq.read_table(path).to_pylist()
    controls = decode_release_controls(
        readback[CONTROLS_COLUMN], task_payload=readback[column], runtime_payload=readback.get("runtime")
    )

    assert readback[column] == task_payload
    assert (controls.golden, controls.negative) == pair
    assert (controls.workpiece_sha256, controls.golden_index, controls.negative_index) == (WORKPIECE_HASH, 0, 3)


def test_controls_cannot_follow_a_repaired_task_or_changed_runtime(task, pair):
    payload = task.model_dump_json()
    controls = encoded(payload, pair, "original-runtime")
    changed_task = task.model_copy(update={"grader": task.grader.model_copy(update={"parameters": {"expected": "8"}})})
    for task_payload, runtime_payload in (
        (changed_task.model_dump_json(), "original-runtime"),
        (payload, "new-runtime"),
    ):
        with pytest.raises(ValueError, match="do not match"):
            decode_release_controls(controls, task_payload=task_payload, runtime_payload=runtime_payload)


def test_present_controls_require_supported_version(task, pair):
    payload = task.model_dump_json()
    document = json.loads(encoded(payload, pair))
    document.pop("version")
    with pytest.raises(ValidationError):
        decode_release_controls(json.dumps(document), task_payload=payload)
    with pytest.raises(ValidationError):
        decode_release_controls(json.dumps({**document, "version": 2}), task_payload=payload)


def test_authored_pair_requires_a_real_golden_and_distinct_provenance(task, pair):
    payload = task.model_dump_json()
    with pytest.raises(ValidationError):
        encoded(payload, (ReleaseSubmission(reply=""), pair[1]))
    document = json.loads(encoded(payload, pair))
    document["negative_index"] = document["golden_index"]
    with pytest.raises(ValidationError):
        decode_release_controls(json.dumps(document), task_payload=payload)
