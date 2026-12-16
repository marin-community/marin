# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import gzip
import hashlib
import json

import pytest
from taskcompendium.grading_result import Outcome
from taskcompendium.identity import canonical_sha256
from taskforge.model.controls import CONTROLS, Candidate, Control, ControlKind, RewardBand

from experiments.post_training.task_curation.taskforge_control_backfill import (
    decode_archived_controls,
    glm_main_workpiece,
    indexed_workpiece,
    match_indexed_workpiece,
)

TASK_ID = "arithmetic/01"
URI = "s3://fixture-bucket/records/arithmetic/01/state.json"


def authored_workpiece():
    controls = (
        Control(Candidate("7"), RewardBand(Outcome.GRADED, reward_min=1), ControlKind.POSITIVE),
        Control(Candidate("8"), RewardBand(Outcome.GRADED, reward_max=0), ControlKind.NEGATIVE),
    )
    workpiece = {"terminal": "accepted", "submission": {"controls": CONTROLS.dump_python(controls, mode="json")}}
    return controls, workpiece


@pytest.fixture
def archived_pair():
    return authored_workpiece()


@pytest.mark.parametrize(
    ("locator", "digest_key"), [("record", "record_sha256"), ("workpiece", "workpiece_sha256"), ("state", "sha256")]
)
def test_backfill_reads_the_controls_from_each_pinned_archive_shape(archived_pair, locator, digest_key):
    controls, workpiece = archived_pair
    if locator == "record":
        blob = gzip.compress(
            json.dumps({"schema": "forge-task-record/1", "id": TASK_ID, "workpiece": workpiece}).encode()
        )
    else:
        blob = json.dumps({"workpiece": workpiece} if locator == "state" else workpiece).encode()
    digest = hashlib.sha256(blob).hexdigest()
    entry = {"id": TASK_ID, locator: URI, digest_key: digest}
    pointer = indexed_workpiece({"path": TASK_ID}, entry)
    result = decode_archived_controls(pointer, blob)

    assert result.controls == controls
    assert result.archive_sha256 == digest
    with pytest.raises(ValueError, match="does not match its inventory digest"):
        decode_archived_controls(pointer, blob + b" ")


def test_original_remainder_checks_both_record_digests(archived_pair):
    controls, workpiece = archived_pair
    record = {"schema": "forge-task-record/1", "id": TASK_ID, "workpiece": workpiece}
    blob = gzip.compress(json.dumps(record).encode())
    digest = hashlib.sha256(blob).hexdigest()
    entry = {"id": TASK_ID, "record": URI, "record_sha256": digest}
    row = {"path": TASK_ID}
    pointer, pinned = match_indexed_workpiece(row, [entry], "forge-task-records", canonical_sha256(record))
    assert pointer.digest == digest
    assert decode_archived_controls(pointer, blob, pinned_record_sha256=pinned).controls == controls
    with pytest.raises(ValueError, match="published task's source digest"):
        decode_archived_controls(pointer, blob, pinned_record_sha256="f" * 64)
    with pytest.raises(ValueError, match="inventory digest"):
        decode_archived_controls(pointer, blob + b" ", pinned_record_sha256=pinned)


def test_glm_main_uses_the_published_source_digest_not_just_the_path(archived_pair):
    controls, workpiece = archived_pair
    record = {"schema": "forge-task-record/1", "id": TASK_ID, "workpiece": workpiece}
    source = {"dataset": "forge-task-records", "row": TASK_ID, "revision": canonical_sha256(record)}
    row = {"path": TASK_ID, "lowered_task_spec": json.dumps({"task": {"id": TASK_ID, "source": source}})}
    pointer = glm_main_workpiece(row, "s3://fixture-bucket/records")
    assert pointer.uri == "s3://fixture-bucket/records/arithmetic/01/task.json.gz"
    assert decode_archived_controls(pointer, gzip.compress(json.dumps(record).encode())).controls == controls
    record["workpiece"]["submission"]["controls"][0]["candidate"]["reply"] = "8"
    with pytest.raises(ValueError, match="published task's source digest"):
        decode_archived_controls(pointer, gzip.compress(json.dumps(record).encode()))


@pytest.mark.parametrize("identity", ["/arithmetic/01", "arithmetic/01/", "arithmetic/../01"])
def test_glm_main_rejects_nonrelative_record_identities(identity):
    source = {"dataset": "forge-task-records", "row": identity, "revision": "0" * 64}
    row = {"path": identity, "lowered_task_spec": json.dumps({"task": {"id": identity, "source": source}})}
    with pytest.raises(ValueError, match="relative record path"):
        glm_main_workpiece(row, "s3://fixture-bucket/records")
