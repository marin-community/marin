# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The completeness rule for a content-QC record: counts, per-task findings and a real reviewer.

A QC record is valid only when it states the summary counts and verdict
(``reviewed``, ``issue_count``, ``verdict``), carries one finding per non-good
reviewed task with the task id and the reviewer's note (``len(findings) ==
issue_count``), and names a ``JudgeSpec`` this codebase defines by its stable id.
``require_complete_qc_record`` refuses anything else; callers apply it wherever a
record is written, frozen into a load or served. Verdicts stay advisory for
admission: the rule checks that a record is complete, never that it is favourable.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from finestore.rl.curation import SourceQualityResult, Verdict

from taskcompendium.pipeline.assessment_specs import UnknownJudgeSpecError, require_qc_judge_spec

QC_VERDICTS: frozenset[str] = frozenset({Verdict.GOOD.value, Verdict.SOME_ISSUES.value, Verdict.BAD.value})
"""The conclusive verdicts a QC record states; ``unknown`` never concludes a review."""

NON_GOOD_VERDICTS: frozenset[str] = frozenset({Verdict.SOME_ISSUES.value, Verdict.BAD.value})
"""The verdicts that owe a per-task finding."""


class IncompleteQcRecord(ValueError):
    """A QC record is missing its summary counts, its per-task findings or its reviewer spec."""


@dataclass(frozen=True)
class QcFinding:
    """One non-good reviewed task: its id, verdict and the reviewer's note."""

    task_id: str
    verdict: str
    note: str

    def to_dict(self) -> dict[str, str]:
        return {"task_id": self.task_id, "verdict": self.verdict, "note": self.note}

    @classmethod
    def from_row(cls, row: Mapping[str, Any]) -> "QcFinding":
        return cls(
            task_id=str(row.get("task_id") or ""),
            verdict=str(row.get("verdict") or "unknown").lower(),
            note=str(row.get("explanation") or row.get("note") or "").strip(),
        )


def qc_findings(rows: Sequence[Mapping[str, Any]]) -> list[QcFinding]:
    """Turn reviewed panel rows into one finding per non-good task, in panel order."""
    return [finding for finding in map(QcFinding.from_row, rows) if finding.verdict in NON_GOOD_VERDICTS]


def verdict_for_counts(reviewed: int, issue_count: int) -> str:
    """The conclusive verdict these counts imply, at ``SourceQualityResult``'s own boundaries."""
    if reviewed <= 0 or issue_count > reviewed:
        return Verdict.UNKNOWN.value
    return SourceQualityResult(
        reviewed=reviewed, issue_count=issue_count, issues=[], repair_recommendation=""
    ).verdict.value


def _non_negative_int(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def qc_record_defects(record: Mapping[str, Any]) -> tuple[str, ...]:
    """Every way a QC record fails completeness, in reading order; empty means valid."""
    defects: list[str] = []
    raw_verdict = str(record.get("qc_result") or record.get("verdict") or "").strip().lower()
    verdict = raw_verdict if raw_verdict in QC_VERDICTS else None
    if verdict is None:
        defects.append(f"no conclusive verdict (got {raw_verdict or 'nothing'!r})")
    reviewed = _non_negative_int(record.get("reviewed"))
    if not reviewed:
        defects.append(f"no reviewed count (got {record.get('reviewed')!r})")
    issue_count = _non_negative_int(record.get("issue_count"))
    if issue_count is None:
        defects.append(f"no issue_count (got {record.get('issue_count')!r})")
    if verdict is not None and reviewed and issue_count is not None and issue_count <= reviewed:
        implied = verdict_for_counts(reviewed, issue_count)
        if implied != verdict:
            defects.append(f"verdict {verdict!r} does not follow from {issue_count} of {reviewed} reviewed tasks")
    defects.extend(_finding_defects(record.get("findings"), reviewed, issue_count))
    defects.extend(_reviewer_defects(record.get("judge_spec")))
    if not str(record.get("panel_uri") or "").strip():
        defects.append("no panel evidence uri")
    return tuple(defects)


def _finding_defects(raw: Any, reviewed: int | None, issue_count: int | None) -> list[str]:
    if not isinstance(raw, list):
        return [f"no per-task findings list (got {type(raw).__name__})"]
    findings: list[QcFinding] = [QcFinding.from_row(row) for row in raw if isinstance(row, Mapping)]
    if len(findings) != len(raw):
        return [f"{len(raw) - len(findings)} findings are not records"]
    defects: list[str] = []
    for index, finding in enumerate(findings):
        label = finding.task_id or f"#{index}"
        if not finding.task_id:
            defects.append(f"finding {label} has no task_id")
        if not finding.note:
            defects.append(f"finding {label} has no reviewer note")
        if finding.verdict not in NON_GOOD_VERDICTS:
            defects.append(f"finding {label} has verdict {finding.verdict!r}, which owes no finding")
    task_ids = [finding.task_id for finding in findings]
    if len(set(task_ids)) != len(task_ids):
        defects.append("per-task findings repeat a task_id")
    if issue_count is not None and len(findings) != issue_count:
        defects.append(f"issue_count {issue_count} but {len(findings)} per-task findings")
    if reviewed is not None and len(findings) > reviewed:
        defects.append(f"{len(findings)} per-task findings exceed {reviewed} reviewed tasks")
    return defects


def _reviewer_defects(raw: Any) -> list[str]:
    try:
        require_qc_judge_spec(raw)
    except UnknownJudgeSpecError as error:
        return [str(error)]
    return []


def require_complete_qc_record(record: Mapping[str, Any], *, source_id: str | None = None) -> None:
    """Refuse a QC record that lacks counts, per-task findings or a defined reviewer."""
    defects = qc_record_defects(record)
    if defects:
        where = f"{source_id}: " if source_id else ""
        raise IncompleteQcRecord(f"{where}incomplete QC record: {'; '.join(defects)}")


def qc_record_findings(record: Mapping[str, Any]) -> list[dict[str, str]]:
    """The validated per-task findings of a complete QC record, ready to serve."""
    require_complete_qc_record(record)
    return [QcFinding.from_row(row).to_dict() for row in record["findings"]]
