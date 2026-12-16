# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from experiments.post_training.task_sets.calibforge_drops import CONTRACT_DROPS, classify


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
