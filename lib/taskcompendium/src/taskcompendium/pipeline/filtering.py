# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Apply a policy to retained curation evidence without new model calls."""

from taskcompendium.pipeline.models import (
    REJECTING_CHECK_STATUSES,
    REPAIR_CHECK_NAMES,
    CheckResult,
    CheckStatus,
    Confidence,
    Decision,
    Disposition,
    FilterPolicy,
    Quality,
    ReferenceStatus,
    ReviewRecord,
    ReviewStatus,
)

CONFIDENCE_RANK = {Confidence.LOW: 0, Confidence.MEDIUM: 1, Confidence.HIGH: 2}


def check_disposition(check: CheckResult) -> Disposition | None:
    """Route a check's outcome: rejected rows, rows held for repair, and rows left for review.

    A rejecting outcome rejects its row. An undecidable output contract stays undecided here so the
    reviewer answers its QC criterion, and a failing one holds the row for prompt repair instead of
    excluding the source.
    """
    if check.status is CheckStatus.PASS:
        return None
    if check.check in REPAIR_CHECK_NAMES:
        return Disposition.DEFER if check.status is CheckStatus.FAIL else None
    if check.status in REJECTING_CHECK_STATUSES:
        return Disposition.REJECT
    return None


def check_reasons(checks: list[CheckResult]) -> tuple[list[str], list[str]]:
    """The ``check:<name>`` reasons that reject a row, and the ones that hold it for repair."""
    rejected = [f"check:{check.check}" for check in checks if check_disposition(check) is Disposition.REJECT]
    repair = [f"check:{check.check}" for check in checks if check_disposition(check) is Disposition.DEFER]
    return rejected, repair


def check_outcome(checks: list[CheckResult]) -> tuple[Disposition, list[str]] | None:
    """The one row-level outcome its checks impose: rejection wins over repair, otherwise none."""
    rejected, repair = check_reasons(checks)
    if rejected:
        return Disposition.REJECT, rejected
    if repair:
        return Disposition.DEFER, repair
    return None


def check_filter_status(checks: list[CheckResult]) -> tuple[str, list[str]] | None:
    """The filter status and reasons a row's checks impose, or ``None`` when they impose none."""
    outcome = check_outcome(checks)
    return None if outcome is None else (outcome[0].value, outcome[1])


def task_decision(task_id: str, checks: list[CheckResult], review: ReviewRecord, policy: FilterPolicy) -> Decision:
    """Separate quality decisions from incomplete review evidence."""
    outcome = check_outcome(checks)
    if outcome is not None:
        disposition, reasons = outcome
        return Decision(task_id=task_id, disposition=disposition, reasons=reasons)
    if review.status != ReviewStatus.REVIEWED or review.verdict is None:
        return Decision(task_id=task_id, disposition=Disposition.DEFER, reasons=[f"review:{review.status}"])
    verdict = review.verdict
    if verdict.quality == Quality.BAD or verdict.reference_status == ReferenceStatus.CONFLICT or verdict.defects:
        reasons = [f"defect:{defect}" for defect in verdict.defects] or ["review:bad_or_conflicting_reference"]
        return Decision(task_id=task_id, disposition=Disposition.REJECT, reasons=reasons)
    if verdict.quality != Quality.GOOD:
        return Decision(task_id=task_id, disposition=Disposition.REJECT, reasons=[f"review:{verdict.quality}"])
    if CONFIDENCE_RANK[verdict.confidence] < CONFIDENCE_RANK[policy.minimum_confidence]:
        return Decision(task_id=task_id, disposition=Disposition.REJECT, reasons=["review:below_confidence_threshold"])
    return Decision(task_id=task_id, disposition=Disposition.KEEP, reasons=[])
