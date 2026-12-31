# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Parser guards for the MultiChallenge SAMPLE QC audit replies."""

import json

import pytest

from experiments.post_training.task_curation.datasets.tasktrove.multichallenge.scripts.sample_qc import (
    parse_audit,
    raise_verdict,
)


def _audit(entries: list[dict], verdict: str = "good", missing_history: bool = False) -> str:
    return json.dumps(
        {
            "verdict": verdict,
            "criteria": entries,
            "missing_history": {"flag": missing_history, "reason": ""},
            "summary": "summary",
        }
    )


def _none(index: int) -> dict:
    return {"index": index, "pattern": "none", "reason": ""}


def test_parse_audit_rejects_a_repeated_index():
    with pytest.raises(ValueError, match="exactly once"):
        parse_audit(_audit([_none(0), _none(0), _none(2)]), 3)


def test_parse_audit_orders_the_entries_by_checklist_index():
    audit = parse_audit(_audit([_none(2), _none(0), _none(1)]), 3)
    assert [entry["index"] for entry in audit["criteria"]] == [0, 1, 2]


def test_parse_audit_rejects_a_non_integer_index():
    with pytest.raises(ValueError, match="must be an integer"):
        parse_audit(_audit([{"index": "0", "pattern": "none"}, _none(1)]), 2)


def test_raise_verdict_elevates_a_reported_missing_history():
    assert raise_verdict("good", [_none(0)], True) == "some_issues"


def test_raise_verdict_keeps_a_clean_good_verdict():
    assert raise_verdict("good", [_none(0)], False) == "good"
