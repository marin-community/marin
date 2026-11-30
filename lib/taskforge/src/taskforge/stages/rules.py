# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Review stage, evidence assessment rules, and compact prompt artifact helpers."""

import json
import math
from collections import Counter
from pathlib import PurePosixPath

from taskcompendium.grading_result import GradeResult, Outcome
from taskcompendium.models import TaskSpec

from taskforge.config import TaskforgeConfig
from taskforge.effects.context import Context
from taskforge.models import (
    Accept,
    AdversaryFinding,
    AdversaryOutcome,
    BandOutcome,
    BandRules,
    Budget,
    Cause,
    Decided,
    Decision,
    Incomplete,
    Modify,
    Reject,
    RejectKind,
    Retry,
    TrialResult,
    ValidationResult,
    Workpiece,
)
from taskforge.resources.runtime import Resources
from taskforge.stages.classify import CAUSE_DECISIONS

# ---------------------------------------------------------------------------
# Workspace summary helpers
# ---------------------------------------------------------------------------


def _manifest(value: object, role: str = "") -> object:
    if isinstance(value, dict):
        source = value.get("source")
        if isinstance(source, dict) and source.get("kind") == "inline_file":
            encoded = source["content_base64"]
            return {
                "path": value["path"],
                "bytes": len(encoded) * 3 // 4 - len(encoded) + len(encoded.rstrip("=")),
                "role": role,
            }
        return {key: _manifest(child, f"{role}.{key}".strip(".")) for key, child in value.items()}
    if isinstance(value, list):
        return [_manifest(child, role) for child in value]
    return value


def task_manifest(task: TaskSpec) -> str:
    """Compact JSON view of ``task`` replacing inline file contents with byte sizes."""
    return json.dumps(_manifest(task.model_dump(mode="json")), separators=(",", ":"))


def validation_path(workdir: str, index: int) -> PurePosixPath:
    """Path where validation evidence for round ``index`` is hydrated in the author workspace."""
    return PurePosixPath(workdir, ".validation", f"{index}.json")


# ---------------------------------------------------------------------------
# Review stage and decision rules
# ---------------------------------------------------------------------------


def passed(grade: GradeResult) -> bool:
    """Return whether ``grade`` counts as a solved trial."""
    if grade.status is Outcome.SUBMISSION_FAILURE:
        return False
    if grade.passed is not None:
        return grade.passed
    reward = grade.reward or 0.0
    score_max = grade.score_max
    return reward >= score_max or math.isclose(reward, score_max, rel_tol=1e-9, abs_tol=1e-9)


def actionable(finding: AdversaryFinding) -> bool:
    """Return whether review acts on ``finding``: its defect reproduced or replay hit a grader fault."""
    return finding.met or CAUSE_DECISIONS.get(finding.cause) is Modify


def _exhausted_notes(result: ValidationResult) -> tuple[str, ...]:
    """Audit notes explaining why acceptance proceeded with an exhausted adversary."""
    return tuple(
        f"{trial.name}: {reason}"
        for trial in result.adversary
        if trial.outcome in (AdversaryOutcome.EXHAUSTED_OUTPUT, AdversaryOutcome.EXHAUSTED_CONTEXT)
        for reason in trial.reasons
    )


async def review(_ctx: Context, workpiece: Workpiece, config: TaskforgeConfig, _resources: Resources) -> Decided:
    """Evaluate the latest validation evidence for the current submission."""
    if not workpiece.evidence:
        raise ValueError("Review requires validation evidence")
    result = workpiece.evidence[-1]
    if workpiece.submission is None or result.task_digest != workpiece.submission.digest:
        raise ValueError("Validation evidence does not cover the current submission")
    return Decided(config.review(workpiece, config.band, config.budget))


def default_review(workpiece: Workpiece, band: BandRules, budget: Budget) -> Decision:
    """Apply retry and hardening budgets on top of ``assess``."""
    result = workpiece.evidence[-1]
    decision = assess(result, band)
    if isinstance(decision, Incomplete):
        retryable = [
            t.cause or (Cause.NO_GRADE if t.grade is None else None) for t in (*result.solver, *result.controls)
        ]
        retries = sum(isinstance(item, Retry) for item in workpiece.decisions)
        cause = next((cause for cause in retryable if CAUSE_DECISIONS.get(cause) is Retry), None)
        if cause is not None and retries < budget.max_validation_retries:
            return Retry(cause, retries + 1)
    if isinstance(decision, Modify) and BandOutcome.TOO_EASY in band.accepted:
        if workpiece.too_easy_baseline is not None:
            revert = decision.placement is not BandOutcome.TOO_EASY
            reasons = ("accepted_with: too_easy",)
            if revert:
                reasons += ("Hardening regressed; reverted to the previously validated submission", *decision.findings)
            return Accept(BandOutcome.TOO_EASY, (*reasons, *_exhausted_notes(result)), revert=revert)
        if decision.placement is BandOutcome.TOO_EASY and workpiece.round >= budget.max_modify_rounds:
            reasons = ("accepted_with: too_easy", "Shared modification budget exhausted", *_exhausted_notes(result))
            return Accept(BandOutcome.TOO_EASY, reasons)
    return decision


def assess(result: ValidationResult, band: BandRules) -> Decision:
    """Pure decision over one completed ``ValidationResult``."""
    if result.lowering_error is not None:
        decision_cls = Modify if result.lowering_cause is Cause.INVALID_TASK else Incomplete
        return decision_cls((f"Lowering failed: {result.lowering_error}",))
    if not result.solver or not result.controls:
        return Incomplete(("Required solver or control evidence is absent",))
    trials = (*result.solver, *result.controls, *(f for a in result.adversary for f in a.findings))
    causes = Counter(
        t.cause or (Cause.NO_GRADE if t.grade is None else None)
        for t in trials
        if not (isinstance(t, TrialResult) and t.cause is Cause.GENERATION_LIMIT)
    )
    unavailable = tuple(
        f"{count} ungraded trial(s): {cause}"
        for cause, count in sorted((cause, count) for cause, count in causes.items() if cause is not None)
        if CAUSE_DECISIONS[cause] not in (Modify, Reject)
    )
    unavailable += tuple(
        f"{trial.name}: {reason}"
        for trial in result.adversary
        if trial.outcome is AdversaryOutcome.FAILED
        for reason in trial.reasons or ("Adversary search is incomplete (reason unavailable)",)
    )
    if unavailable:
        return Incomplete(unavailable)
    if causes[Cause.BUDGET_EXHAUSTED]:
        return Reject(RejectKind.BUDGET, ("An explicitly configured trial budget was exhausted",))
    findings = tuple(
        f"Control {control.index} violates its expected reward" for control in result.controls if not control.met
    )
    findings += tuple(
        f"{count} ungraded trial(s): {cause}" for cause, count in causes.items() if CAUSE_DECISIONS.get(cause) is Modify
    )
    findings += tuple(
        f"{trial.grade.error or trial.cause}\n{trial.grade.diagnostics.get('stderr', '')}"
        for trial in trials
        if CAUSE_DECISIONS.get(trial.cause) is Modify and trial.grade is not None
    )
    findings += tuple(
        f"{trial.name}: {finding.claim if finding.met else f'its replay showed {finding.cause}, not the claimed defect'}"
        for trial in result.adversary
        for finding in trial.findings
        if actionable(finding)
    )
    if findings:
        return Modify(findings)
    solved = sum(
        passed(trial.grade)
        for trial in result.solver
        if trial.grade is not None and trial.cause is not Cause.GENERATION_LIMIT
    )
    place = band.place(solved / len(result.solver))
    if place is BandOutcome.IN_BAND and place in band.accepted:
        return Accept(place, _exhausted_notes(result))
    finding = f"{solved} of {len(result.solver)} trials solved: {place}"
    if place is BandOutcome.TOO_EASY:
        finding += (
            ". Make the task harder while preserving correct controls and grading. This is the one hardening attempt."
        )
    return Modify((finding,), placement=place)
