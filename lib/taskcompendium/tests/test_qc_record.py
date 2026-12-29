# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The content-QC record rule: counts, per-task findings and a reviewer JudgeSpec."""

import dataclasses

import pytest

from taskcompendium.pipeline.assessment_specs import (
    ATLAS_QC_JUDGE,
    DRY_RUN_QC_JUDGE,
    UnknownJudgeSpecError,
    require_qc_judge_spec,
)
from taskcompendium.pipeline.qc_record import (
    IncompleteQcRecord,
    qc_findings,
    qc_record_defects,
    qc_record_findings,
    require_complete_qc_record,
)


def _finding(task_id: str, verdict: str = "some_issues", note: str = "The prompt names a file the solver cannot see"):
    return {"task_id": task_id, "verdict": verdict, "note": note}


def _record(**overrides):
    record = {
        "qc_tier": "SAMPLE",
        "qc_result": "SOME_ISSUES",
        "issue_rate": 0.24,
        "judge_spec": ATLAS_QC_JUDGE.spec_id,
        "reviewed": 100,
        "issue_count": 24,
        "findings": [_finding(f"t{index}") for index in range(24)],
        "panel_uri": "s3://bucket/qc/source/sample/panel.parquet",
    }
    record.update(overrides)
    return record


def test_complete_record_carries_findings_and_reviewer() -> None:
    require_complete_qc_record(_record())
    assert qc_record_findings(_record()) == [_finding(f"t{index}") for index in range(24)]


def test_bad_verdict_with_full_findings_is_complete() -> None:
    bad = _record(
        qc_result="BAD",
        issue_rate=0.6,
        issue_count=60,
        findings=[_finding(f"t{index}", "bad") for index in range(60)],
    )
    require_complete_qc_record(bad)
    assert qc_record_findings(bad)[0] == _finding("t0", "bad")


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"findings": []}, "issue_count 24 but 0 per-task findings"),
        (
            {"qc_result": "GOOD", "issue_count": 3, "findings": [_finding("t0"), _finding("t1")]},
            "issue_count 3 but 2 per-task findings",
        ),
        (
            {
                "qc_result": "GOOD",
                "issue_count": 3,
                "findings": [_finding("t0"), _finding("t1", note=""), _finding("t2")],
            },
            "finding t1 has no reviewer note",
        ),
        ({"judge_spec": "unknown judge"}, "'unknown judge' is not a JudgeSpec defined in"),
        (
            {
                "qc_result": "GOOD",
                "reviewed": 10,
                "issue_count": 3,
                "findings": [_finding(f"t{index}") for index in range(3)],
            },
            "verdict 'good' does not follow from 3 of 10",
        ),
        ({"panel_uri": ""}, "no panel evidence uri"),
    ],
)
def test_incomplete_record_is_refused(overrides: dict, message: str) -> None:
    with pytest.raises(IncompleteQcRecord, match=message):
        require_complete_qc_record(_record(**overrides))


def test_verdict_without_counts_is_refused() -> None:
    defects = qc_record_defects(
        {"qc_result": "SOME_ISSUES", "judge_spec": ATLAS_QC_JUDGE.spec_id, "panel_uri": "s3://bucket/panel"}
    )
    assert any(defect.startswith("no reviewed count") for defect in defects)
    assert any(defect.startswith("no issue_count") for defect in defects)


def test_qc_findings_keep_only_non_good_reviewed_tasks() -> None:
    rows = [
        {"task_id": "t0", "verdict": "good", "explanation": "No issue"},
        {"task_id": "t1", "verdict": "some_issues", "explanation": "Ambiguous"},
        {"task_id": "t2", "verdict": "bad", "explanation": "Wrong reference"},
        {"task_id": "t3", "verdict": "unknown", "explanation": "Unavailable"},
    ]
    assert [finding.to_dict() for finding in qc_findings(rows)] == [
        {"task_id": "t1", "verdict": "some_issues", "note": "Ambiguous"},
        {"task_id": "t2", "verdict": "bad", "note": "Wrong reference"},
    ]


@pytest.mark.parametrize("judge", [ATLAS_QC_JUDGE, DRY_RUN_QC_JUDGE])
def test_every_defined_judge_spec_resolves_from_its_id(judge) -> None:
    assert require_qc_judge_spec(judge.spec_id) is judge


def test_editing_a_spec_mints_an_id_that_no_longer_resolves() -> None:
    """A record cites the spec it ran: a prompt change mints a new id and the old one is refused."""
    edited = dataclasses.replace(ATLAS_QC_JUDGE, spec=dataclasses.replace(ATLAS_QC_JUDGE.spec, system_prompt="edited"))
    assert edited.spec_id != ATLAS_QC_JUDGE.spec_id
    with pytest.raises(UnknownJudgeSpecError):
        require_qc_judge_spec(edited.spec_id)


def test_an_undefined_reviewer_id_does_not_resolve() -> None:
    with pytest.raises(UnknownJudgeSpecError):
        require_qc_judge_spec("judge-spec-0000000000000000")
