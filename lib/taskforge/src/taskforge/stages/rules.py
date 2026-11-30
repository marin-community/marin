# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Review stage, single-owner decision rules, and compact prompt artifact helpers."""

import json
import math
from collections import Counter
from dataclasses import replace
from pathlib import PurePosixPath

from taskcompendium.grading_result import GradeResult, Outcome
from taskcompendium.models import TaskSpec

from taskforge.config import TaskforgeConfig
from taskforge.effects.context import Context
from taskforge.models import (
    CAUSE_META,
    LIMIT_OUTCOMES,
    PLACED_OUTCOMES,
    Abandon,
    Accept,
    AdversaryFinding,
    AdversaryOutcome,
    BandOutcome,
    BandRules,
    Budget,
    Cause,
    ControlResult,
    Decided,
    Decision,
    Fallback,
    Incomplete,
    Modify,
    Placement,
    Reject,
    RejectKind,
    Retry,
    TrialOutcome,
    TrialResult,
    ValidationResult,
    Workpiece,
)
from taskforge.resources.runtime import Resources

INSTRUCTIONS: dict[BandOutcome, str] = {
    BandOutcome.IN_BAND: "Keep the difficulty.",
    BandOutcome.TOO_EASY: "Make the task harder while preserving correct controls and grading.",
    BandOutcome.TOO_HARD: "Make the task more tractable while preserving its objective, correct controls and grading.",
}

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
# Structured placement and evidence summaries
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


def solved(trial: TrialResult) -> bool:
    """Return whether ``trial`` is a cleanly graded, passing solver trial."""
    return trial.outcome is TrialOutcome.GRADED and trial.grade is not None and passed(trial.grade)


def place_trials(result: ValidationResult, band: BandRules) -> Placement:
    """Compute structured ``Placement`` over graded and limited solver trials."""
    placed = [trial for trial in result.solver if trial.outcome in PLACED_OUTCOMES]
    solved_count = sum(1 for trial in placed if solved(trial))
    return Placement(solved_count, len(placed), band.place(solved_count / len(placed)))


def format_placement(placement: Placement) -> str:
    """Render author-facing prose from a structured ``Placement``."""
    return f"{placement.summary()}. {INSTRUCTIONS[placement.band]}"


def actionable(finding: AdversaryFinding) -> bool:
    """Return whether review acts on ``finding``: its defect reproduced or replay hit a grader fault."""
    return finding.met or (finding.cause is not None and CAUSE_META[finding.cause].decision is Modify)


def _decision_cause(trial: TrialResult | ControlResult | AdversaryFinding) -> Cause | None:
    if isinstance(trial, TrialResult) and trial.outcome in LIMIT_OUTCOMES:
        return None
    return trial.cause or (Cause.NO_GRADE if trial.grade is None else None)


def _unscored_notes(result: ValidationResult) -> tuple[str, ...]:
    absent = sum(trial.outcome is TrialOutcome.UNSCORED for trial in result.solver)
    over = sum(trial.outcome in PLACED_OUTCOMES for trial in result.solver)
    return (f"{absent} of {len(result.solver)} solver trials have no score; placed over {over}",) if absent else ()


def _limited_notes(result: ValidationResult) -> tuple[str, ...]:
    counts = Counter(trial.outcome for trial in result.solver if trial.outcome in LIMIT_OUTCOMES)
    if not counts:
        return ()
    named = ", ".join(f"{count} {outcome}" for outcome, count in sorted(counts.items()))
    return (f"Counted unsolved without a gradable answer: {named}",)


def _exhausted_notes(result: ValidationResult) -> tuple[str, ...]:
    """Audit notes explaining why acceptance proceeded with an exhausted adversary."""
    return tuple(
        f"{trial.name}: {reason}"
        for trial in result.adversary
        if trial.outcome in (AdversaryOutcome.EXHAUSTED_OUTPUT, AdversaryOutcome.EXHAUSTED_CONTEXT)
        for reason in trial.reasons
    )


def _tagged(band: BandOutcome) -> tuple[str, ...]:
    return () if band is BandOutcome.IN_BAND else (f"accepted_with: {band}",)


def _select_fallback(workpiece: Workpiece, placement: Placement | None, band: BandRules) -> Fallback | None:
    """Sole owner of fallback selection: current accepted placement, else stored fallback if still accepted."""
    if workpiece.submission is not None and placement is not None and placement.band in band.accepted:
        return Fallback(workpiece.submission, placement.band, len(workpiece.evidence) - 1)
    if workpiece.fallback is not None and workpiece.fallback.band in band.accepted:
        return workpiece.fallback
    return None


def _is_band_only(decision: Decision) -> bool:
    return isinstance(decision, Modify) and decision.placement is not None and not decision.final


# ---------------------------------------------------------------------------
# Review stage and single-owner decision rules
# ---------------------------------------------------------------------------


def _restore_fallback(workpiece: Workpiece, kept: Fallback, why: str, extra: tuple[str, ...] = ()) -> Decided:
    restored = f"{why}; restored submission {kept.submission.digest[:12]}"
    restored_ev = workpiece.evidence[kept.evidence] if kept.evidence < len(workpiece.evidence) else None
    restored_notes = (
        (*_unscored_notes(restored_ev), *_exhausted_notes(restored_ev), *_limited_notes(restored_ev))
        if restored_ev is not None
        else ()
    )
    decision = Accept(
        kept.band, (*_tagged(kept.band), restored, *extra, *restored_notes), restore=kept.submission.digest
    )
    return Decided(decision, fallback=kept)


def author_stopped(workpiece: Workpiece, summary: str, band: BandRules) -> Decided:
    """Resolve an author stop by restoring an accepted fallback or abandoning."""
    why = f"author stopped: {summary}"
    kept = workpiece.fallback if workpiece.fallback and workpiece.fallback.band in band.accepted else None
    if kept is None:
        return Decided(Abandon((why,)))
    return _restore_fallback(workpiece, kept, why)


def assess(result: ValidationResult, band: BandRules, max_missing: int = 0) -> Decision:
    """Pure decision over one completed ``ValidationResult`` using ``CAUSE_META``."""
    if result.lowering_error is not None:
        decision_cls = Modify if result.lowering_cause is Cause.INVALID_TASK else Incomplete
        return decision_cls((f"Lowering failed: {result.lowering_error}",))
    if not result.solver or not result.controls:
        return Incomplete(("Required solver or control evidence is absent",))
    scored = tuple(trial for trial in result.solver if trial.outcome is not TrialOutcome.UNSCORED)
    absent = len(result.solver) - len(scored)
    solver = scored if absent <= max_missing else result.solver
    trials = (*solver, *result.controls, *(f for a in result.adversary for f in a.findings))
    causes = Counter(_decision_cause(t) for t in trials)
    unavailable = tuple(
        f"{count} ungraded trial(s): {cause}"
        for cause, count in sorted((c, n) for c, n in causes.items() if c is not None)
        if CAUSE_META[cause].decision not in (Modify, Reject)
    )
    unavailable += tuple(
        f"{trial.name}: {reason}"
        for trial in result.adversary
        if trial.outcome is AdversaryOutcome.FAILED
        for reason in trial.reasons or ("Adversary search is incomplete (reason unavailable)",)
    )
    unavailable += tuple(f"solver trial {t.trial}: {t.detail}" for t in solver if t.detail)
    if not scored:
        unavailable += ("No solver trial has a score",)
    if unavailable:
        return Incomplete(unavailable)
    if causes[Cause.BUDGET_EXHAUSTED]:
        return Reject(RejectKind.BUDGET, ("An explicitly configured trial budget was exhausted",))

    findings = tuple(
        f"Control {control.index} violates its expected reward" for control in result.controls if not control.met
    )
    findings += tuple(
        f"{count} ungraded trial(s): {cause}"
        for cause, count in sorted((c, n) for c, n in causes.items() if c is not None)
        if CAUSE_META[cause].decision is Modify
    )
    findings += tuple(
        f"{trial.grade.error or trial.cause}\n{trial.grade.diagnostics.get('stderr', '')}"
        for trial in trials
        if trial.cause is not None and CAUSE_META[trial.cause].decision is Modify and trial.grade is not None
    )
    findings += tuple(
        f"{trial.name}: {finding.claim if finding.met else f'its replay showed {finding.cause}, not the claimed defect'}"
        for trial in result.adversary
        for finding in trial.findings
        if actionable(finding)
    )
    if findings:
        return Modify(findings)

    placement = place_trials(result, band)
    notes = (*_unscored_notes(result), *_limited_notes(result))
    if placement.band is BandOutcome.IN_BAND and placement.band in band.accepted:
        return Accept(placement.band, (*notes, *_exhausted_notes(result)))
    return Modify((format_placement(placement), *notes), placement=placement)


def _resolve_decision(workpiece: Workpiece, decision: Decision, band: BandRules, budget: Budget) -> Decided:
    """Apply modification/retry/band budgets and fallback selection to an assessed round decision."""
    result = workpiece.evidence[-1]
    if isinstance(decision, Incomplete):
        retryable = (_decision_cause(t) for t in (*result.solver, *result.controls))
        retries = sum(isinstance(item, Retry) for item in workpiece.decisions)
        cause = next((c for c in retryable if c is not None and CAUSE_META[c].decision is Retry), None)
        if cause is not None and retries < budget.max_validation_retries:
            return Decided(Retry(cause, retries + 1), fallback=workpiece.fallback)
        return Decided(decision, fallback=workpiece.fallback)
    if not isinstance(decision, Modify):
        return Decided(decision, fallback=workpiece.fallback)

    budget_left = workpiece.round < budget.max_modify_rounds
    placement = decision.placement
    accepted_band = placement.band if placement is not None and placement.band in band.accepted else None
    stored = workpiece.fallback
    notes = (*_exhausted_notes(result), *_limited_notes(result))

    if accepted_band is not None:
        if stored is not None and accepted_band is not stored.band:
            why = f"Clean revision placed {accepted_band}, not {stored.band}: a placement change is tagged, not reverted"
        elif any(_is_band_only(d) for d in workpiece.decisions):
            why = "The one band-only round is used"
        elif not budget_left:
            why = "Shared modification budget exhausted"
        else:
            why = ""
        if why:
            accept = Accept(accepted_band, (*_tagged(accepted_band), why, *decision.findings[1:], *notes))
            return Decided(accept, fallback=stored)

    chosen = _select_fallback(workpiece, placement, band)
    if accepted_band is not None or chosen is None:
        if not budget_left:
            return Decided(
                Abandon(
                    (f"budget.max_modify_rounds exhausted after {workpiece.round} modify rounds", *decision.findings)
                )
            )
        fallback_digest = chosen.submission.digest if chosen is not None else None
        return Decided(replace(decision, fallback=fallback_digest), fallback=chosen)

    fault_label = "has a fault" if placement is None else f"placed {placement.band}"
    prefix = "Revision fault" if placement is None else "Revision placement"
    fault_notes = tuple(f"{prefix}: {finding}" for finding in decision.findings)
    return _restore_fallback(workpiece, chosen, f"The revision {fault_label}", fault_notes)


def evaluate_round(workpiece: Workpiece, band: BandRules, budget: Budget) -> Decided:
    """Sole owner of band acceptance, modification/retry/final-revision budgets, and fallback selection."""
    decision = assess(workpiece.evidence[-1], band, budget.max_missing_trials)
    return _resolve_decision(workpiece, decision, band, budget)


async def review(_ctx: Context, workpiece: Workpiece, config: TaskforgeConfig, _resources: Resources) -> Decided:
    """Evaluate the latest validation evidence for the current submission."""
    if not workpiece.evidence:
        raise ValueError("Review requires validation evidence")
    result = workpiece.evidence[-1]
    if workpiece.submission is None or result.task_digest != workpiece.submission.digest:
        raise ValueError("Validation evidence does not cover the current submission")
    return config.review(workpiece, config.band, config.budget)
