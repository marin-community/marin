# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from experiments.post_training.task_curation.selection import TRAIN_FILENAME
from experiments.post_training.task_sets.calibforge_drops import CONTRACT_DROPS, classify, verify


def _document(task_id: str, instruction: str = "") -> dict:
    return {
        "id": task_id,
        "context": {"events": [{"type": "message", "role": "user", "content": instruction}]},
        "resources": {},
    }


def test_classify_marks_a_contract_drop_without_reading_its_resources():
    task_id = next(iter(CONTRACT_DROPS))
    reasons = classify(_document(task_id))
    assert [(reason.check, reason.task_id) for reason in reasons] == [("prompt_contract_mismatch", task_id)]
    assert reasons[0].evidence == CONTRACT_DROPS[task_id]


def test_classify_leaves_an_unreviewed_row_alone():
    assert classify(_document("fixture/unreviewed")) == []


def test_verify_rejects_changed_payloads_from_other_families(tmp_path):
    selection = tmp_path / "rl-data" / "task-selection" / "big-mochi-pilot"
    before, after = selection / "before", selection / "after"
    before.mkdir(parents=True)
    after.mkdir()
    for panel, instruction in ((before, "original"), (after, "edited")):
        rows = pa.table({"task_spec": [json.dumps(_document("fixture/polaris", instruction))], "family": ["polaris"]})
        pq.write_table(rows, panel / TRAIN_FILENAME)

    with pytest.raises(ValueError, match=r"changed=\['fixture/polaris'\]"):
        verify("before", str(tmp_path), "after", name="big-mochi-pilot")
