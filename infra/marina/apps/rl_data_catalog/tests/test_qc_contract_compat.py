# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The runtime shim must describe exactly the reviewer contracts the codebase defines.

``server/_qc_contract_compat.py`` exists because ``marina.oa.dev`` builds this app against
``origin/main``'s libraries, which carry no ``taskcompendium.pipeline.assessment_specs`` or
``qc_record``. It is only safe while it says the same thing, so these tests compare every
published descriptor and every completeness verdict against the real modules.
"""

from typing import Any

import pytest
from rl_data_catalog.server import _qc_contract_compat as compat
from taskcompendium.pipeline.assessment_specs import QC_JUDGE_SPECS, UnknownJudgeSpecError, require_qc_judge_spec
from taskcompendium.pipeline.qc_record import (
    IncompleteQcRecord as LibraryIncompleteQcRecord,
)
from taskcompendium.pipeline.qc_record import (
    qc_findings as library_qc_findings,
)
from taskcompendium.pipeline.qc_record import qc_record_findings as library_findings
from taskcompendium.pipeline.qc_record import (
    require_complete_qc_record as library_require,
)
from taskcompendium.pipeline.qc_record import (
    verdict_for_counts as library_verdict,
)

PANEL = "s3://marin-us-east-02a/marin/scratch/qc/panel.parquet"
SPEC_ID = "sha256:20f7ddee59b3c4290cffc981ed12638164a3ec19ae2c0ac0da67923d32148742"

COMPLETE = {
    "qc_result": "some_issues",
    "reviewed": 10,
    "issue_count": 2,
    "findings": [
        {"task_id": "a", "verdict": "some_issues", "note": "note a"},
        {"task_id": "b", "verdict": "bad", "note": "note b"},
    ],
    "judge_spec": SPEC_ID,
    "panel_uri": PANEL,
}


def _records() -> list[dict[str, Any]]:
    """Every defect shape the rule distinguishes, plus the complete record."""
    return [
        COMPLETE,
        {**COMPLETE, "findings": []},
        {**COMPLETE, "findings": COMPLETE["findings"][:1]},
        {**COMPLETE, "findings": [{"task_id": "a", "verdict": "some_issues", "note": ""}]},
        {**COMPLETE, "findings": [{"task_id": "a", "verdict": "good", "note": "n"}]},
        {**COMPLETE, "findings": "free text"},
        {**COMPLETE, "judge_spec": "some model"},
        {**COMPLETE, "judge_spec": None},
        {**COMPLETE, "panel_uri": ""},
        {**COMPLETE, "reviewed": 0},
        {**COMPLETE, "issue_count": None},
        {**COMPLETE, "qc_result": "good"},
        {**COMPLETE, "qc_result": "GOOD_HIGH_UNKNOWN"},
        {**COMPLETE, "findings": [COMPLETE["findings"][0]] * 2},
        {**COMPLETE, "reviewed": 1, "issue_count": 1, "findings": COMPLETE["findings"][:1]},
    ]


def test_every_reviewer_descriptor_matches_the_codebase_registry() -> None:
    assert {entry.name for entry in compat.QC_JUDGE_SPECS.values()} == {entry.name for entry in QC_JUDGE_SPECS.values()}
    assert set(compat.QC_JUDGE_SPECS) == set(QC_JUDGE_SPECS)
    for spec_id, entry in QC_JUDGE_SPECS.items():
        assert compat.QC_JUDGE_SPECS[spec_id].reviewer() == entry.reviewer(), spec_id
        assert compat.QC_JUDGE_SPECS[spec_id].spec.model == entry.spec.model
        assert compat.QC_JUDGE_SPECS[spec_id].spec.system_prompt == entry.spec.system_prompt, spec_id


def test_resolver_refuses_an_unknown_reviewer_with_the_same_message() -> None:
    with pytest.raises(compat.UnknownJudgeSpecError) as compat_error:
        compat.require_qc_judge_spec("some model", source_id="Org:x")
    with pytest.raises(UnknownJudgeSpecError) as library_error:
        require_qc_judge_spec("some model", source_id="Org:x")
    assert str(compat_error.value) == str(library_error.value)


@pytest.mark.parametrize("record", _records())
def test_the_rule_accepts_and_refuses_exactly_what_the_codebase_rule_does(record: dict[str, Any]) -> None:
    compat_accepts = not compat.qc_record_defects(record)
    library_accepts = True
    try:
        library_require(record)
    except LibraryIncompleteQcRecord:
        library_accepts = False
    assert compat_accepts is library_accepts
    if library_accepts:
        assert compat.qc_record_findings(record) == library_findings(record)


@pytest.mark.parametrize(
    "reviewed,issue_count", [(0, 0), (10, 0), (10, 1), (10, 5), (10, 6), (100, 9), (100, 11), (3, 4)]
)
def test_verdict_boundaries_match_source_quality_result(reviewed: int, issue_count: int) -> None:
    assert compat.verdict_for_counts(reviewed, issue_count) == str(library_verdict(reviewed, issue_count))


def test_findings_selection_matches_the_codebase_rule() -> None:
    rows = [
        {"task_id": "a", "verdict": "good", "explanation": "clean"},
        {"task_id": "b", "verdict": "SOME_ISSUES", "explanation": "thin reference"},
        {"task_id": "c", "verdict": "bad", "explanation": "wrong answer"},
        {"task_id": "d", "verdict": "unknown", "explanation": "no evidence"},
    ]
    assert [finding.to_dict() for finding in compat.qc_findings(rows)] == [
        finding.to_dict() for finding in library_qc_findings(rows)
    ]
