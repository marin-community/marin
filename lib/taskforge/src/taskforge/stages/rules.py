# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Review stage, single-owner decision rules, confirmation rules, and prompt summary helpers."""

import json
import math
from collections import Counter
from collections.abc import Sequence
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
    Confirm,
    ControlResult,
    Decided,
    Decision,
    EvidenceKind,
    Fallback,
    Incomplete,
    MissingEvidence,
    Modify,
    Placement,
    Reject,
    RejectKind,
    Response,
    Retry,
    ReviewFinding,
    SolveReview,
    TrialOutcome,
    TrialResult,
    ValidationResult,
    Workpiece,
    unique_findings,
)
from taskforge.resources.runtime import Resources

CONFIRMATION_REVISION_FAILED = "Confirmation revision failed"
CONFIRMATION_FAILED = "Confirmation failed"

INSTRUCTIONS: dict[BandOutcome, str] = {
    BandOutcome.IN_BAND: "Keep the difficulty.",
    BandOutcome.TOO_EASY: "Make the task harder while preserving correct controls and grading.",
    BandOutcome.TOO_HARD: "Make the task more tractable while preserving its objective, correct controls and grading.",
}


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
    """Compact JSON representation of ``task`` with inline file payloads replaced by byte counts."""
    return json.dumps(_manifest(task.model_dump(mode="json")), sort_keys=True, separators=(",", ":"))


def validation_path(workdir: str, index: int) -> PurePosixPath:
    return PurePosixPath(workdir, ".validation", f"{index}.json")


def passed(grade: GradeResult) -> bool:
    """Return whether ``grade`` meets the task's passing threshold."""
    if grade.status is Outcome.SUBMISSION_FAILURE:
        return False
    if grade.passed is not None:
        return grade.passed
    reward, score_max = grade.reward or 0.0, grade.score_max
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


def _unscored_notes(trials: Sequence[TrialResult]) -> tuple[str, ...]:
    absent = sum(trial.outcome is TrialOutcome.UNSCORED for trial in trials)
    over = sum(trial.outcome in PLACED_OUTCOMES for trial in trials)
    return (f"{absent} of {len(trials)} solver trials have no score; placed over {over}",) if absent else ()


def _limited_notes(trials: Sequence[TrialResult]) -> tuple[str, ...]:
    counts = Counter(trial.outcome for trial in trials if trial.outcome in LIMIT_OUTCOMES)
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


def combined_trials(workpiece: Workpiece, result: ValidationResult) -> tuple[TrialResult, ...]:
    """Return all trials for ``result``, prepending the confirmed round's scored base trials."""
    if result.confirms is None:
        return result.solver
    base = tuple(t for t in workpiece.evidence[result.confirms].solver if t.outcome is not TrialOutcome.UNSCORED)
    return (*base, *result.solver)


def earlier_findings(review: SolveReview) -> tuple[ReviewFinding, ...]:
    return (*review.findings, *review.notes)


def shipped_round(decision: Accept | Confirm, workpiece: Workpiece) -> int:
    """Evidence index of the round whose submission ``decision`` ships."""
    return workpiece.fallback.evidence if decision.restore and workpiece.fallback else len(workpiece.evidence) - 1


def final_revision(workpiece: Workpiece) -> Modify | None:
    """Return the latest final-review revision requested on ``workpiece``, if any."""
    return next((d for d in reversed(workpiece.decisions) if isinstance(d, Modify) and d.final), None)


def revision_left(workpiece: Workpiece, budget: Budget) -> bool:
    return sum(isinstance(d, Modify) and d.final for d in workpiece.decisions) < budget.final_revisions


def _select_fallback(workpiece: Workpiece, placement: Placement | None, band: BandRules) -> Fallback | None:
    """Sole owner of fallback selection: current accepted placement, else stored fallback if still accepted."""
    if workpiece.submission is not None and placement is not None and placement.band in band.accepted:
        return Fallback(workpiece.submission, placement.band, len(workpiece.evidence) - 1)
    if workpiece.fallback is not None and workpiece.fallback.band in band.accepted:
        return workpiece.fallback
    return None


def _is_band_only(decision: Decision) -> bool:
    return isinstance(decision, Modify) and decision.placement is not None and not decision.final and not decision.review


def _unrevised(revise: Modify | None, why: str, details: Sequence[str] = ()) -> Abandon:
    if revise is None:
        return Abandon((f"{CONFIRMATION_FAILED}: {why}", *details))
    unresolved = tuple(f"Unresolved final-review finding: {f.description}" for f in revise.review)
    return Abandon((f"{CONFIRMATION_REVISION_FAILED}: {why}", *details, *revise.findings, *unresolved))


def _enrich_accept(decision: Accept, workpiece: Workpiece) -> Accept:
    result = workpiece.evidence[shipped_round(decision, workpiece)] if workpiece.evidence else None
    review = result.review if result is not None else None
    missing = (MissingEvidence(EvidenceKind.SOLVE_REVIEW, "no solve-review ran"),) if review is None else review.missing
    notes = () if review is None else review.findings
    why = "of the restored round recorded as notes" if decision.restore else "recorded as notes: no revision round left"
    note_reason = (f"Solve-review findings {why}",) * bool(notes)
    return replace(decision, reasons=(*decision.reasons, *note_reason), missing=missing, notes=notes)


def _restore_fallback(workpiece: Workpiece, kept: Fallback, why: str, extra: Sequence[str] = ()) -> Decided:
    restored = f"{why}; restored submission {kept.submission.digest[:12]}"
    restored_ev = workpiece.evidence[kept.evidence] if kept.evidence < len(workpiece.evidence) else None
    restored_notes = (
        (*_unscored_notes(restored_ev.solver), *_exhausted_notes(restored_ev), *_limited_notes(restored_ev.solver))
        if restored_ev is not None
        else ()
    )
    decision = _enrich_accept(
        Accept(kept.band, (*_tagged(kept.band), restored, *extra, *restored_notes), restore=kept.submission.digest),
        workpiece,
    )
    return Decided(decision, fallback=kept)


def author_stopped(workpiece: Workpiece, summary: str, band: BandRules) -> Decided:
    """Resolve an author stop by restoring an accepted fallback, or abandoning on final revisions / no fallback."""
    why = f"author stopped: {summary}"
    if (revise := final_revision(workpiece)) is not None:
        return Decided(_unrevised(revise, why))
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
    notes = (*_unscored_notes(result.solver), *_limited_notes(result.solver))
    if placement.band is BandOutcome.IN_BAND and placement.band in band.accepted:
        return Accept(placement.band, (*notes, *_exhausted_notes(result)))
    return Modify((format_placement(placement), *notes), placement=placement)


def should_solve_review(result: ValidationResult, band: BandRules, max_missing: int) -> bool:
    """Return whether ``result`` has enough healthy evidence to run solve-review or final review."""
    return not isinstance(assess(result, band, max_missing), Reject | Incomplete)


def _reopened_findings(workpiece: Workpiece, shipped_idx: int) -> set[tuple[str, str, str]]:
    """Findings whose attempted fix failed before ``shipped_idx`` or was discarded by a fallback restore."""
    latest = {r.finding.key: r for r in workpiece.responses if r.review <= shipped_idx}
    return {
        key
        for key, resp in latest.items()
        if resp.discarded or (resp.review < shipped_idx and resp.response is Response.REVISED)
    }


def _refused_band(
    workpiece: Workpiece, budget: Budget, place: Placement, revise: Modify | None, asked: Sequence[ReviewFinding]
) -> Abandon:
    setting = (
        "band.accept_too_easy is false" if place.band is BandOutcome.TOO_EASY else f"the policy refuses {place.band}"
    )
    first = CONFIRMATION_FAILED if revise is None else CONFIRMATION_REVISION_FAILED
    spent = f"budget.final_revisions ({budget.final_revisions}) is spent"
    why = (
        f"{first}: confirmation placed {place.band} ({place.solved} of {place.total} trials solved); "
        f"{setting} and {spent}"
    )
    reported = {f.key for f in asked}
    latest = {r.finding.key: r.response for r in workpiece.responses if not r.discarded}
    declined = {key for key, resp in latest.items() if resp is Response.DECLINED}
    unresolved = [f for f in (revise.review if revise else ()) if f.key in reported | declined]
    return Abandon((why, *(f"Unresolved final-review finding: {f.description}" for f in unresolved)))


def confirmation_review(workpiece: Workpiece, band: BandRules, budget: Budget) -> Decided:
    """Decide on a confirmation record over its combined base + newly added trials."""
    result, pending = workpiece.evidence[-1], workpiece.decisions[-1]
    assert isinstance(pending, Confirm) and result.confirms is not None, "confirmation follows a Confirm decision"
    confirmed = workpiece.evidence[result.confirms]
    all_trials = combined_trials(workpiece, result)
    review, revise, left = result.review, final_revision(workpiece), revision_left(workpiece, budget)
    probe = ValidationResult(result.task_digest, all_trials, confirmed.controls, ())
    decision = assess(probe, band, budget.max_missing_trials)
    if isinstance(decision, Reject | Incomplete):
        return Decided(decision, fallback=workpiece.fallback)
    reopened = _reopened_findings(workpiece, result.confirms)
    known = {
        f.key
        for earlier in workpiece.evidence[: result.confirms + 1]
        if earlier.review
        for f in earlier_findings(earlier.review)
    }
    asked = () if review is None else review.findings
    fresh = tuple(f for f in asked if f.key not in known or f.key in reopened)
    faults = decision.findings if isinstance(decision, Modify) and decision.placement is None else ()
    notes = unique_findings((*(f for f in asked if f not in fresh), *(() if review is None else review.notes)))
    if faults:
        return Decided(
            Modify(faults, review=fresh, notes=notes, final=True)
            if left
            else _unrevised(revise, "its confirmation has a fault", faults)
        )
    place = place_trials(probe, band)
    if (fresh or place.band not in band.accepted) and left:
        return Decided(Modify((format_placement(place),), placement=place, review=fresh, notes=notes, final=True))
    if place.band not in band.accepted:
        return Decided(_refused_band(workpiece, budget, place, revise, asked))
    reasons = (
        *_tagged(place.band),
        f"Confirmation: {place.summary()}",
        *_unscored_notes(all_trials),
        *_limited_notes(all_trials),
        *_exhausted_notes(confirmed),
        *((f"Confirmed restored submission {pending.restore[:12]}",) if pending.restore else ()),
        *(
            ("No final revision is left: the final review's revise findings are recorded as notes",)
            if asked and not left
            else ()
        ),
    )
    absent = [t.trial for t in all_trials if t.outcome is TrialOutcome.UNSCORED]
    found = (MissingEvidence(EvidenceKind.SOLVE_REVIEW, "no final review ran"),) if review is None else review.missing
    if absent:
        found = (*found, MissingEvidence(EvidenceKind.CONFIRMATION_TRIALS, f"solver trials {absent} have no score"))
    missing = tuple(dict.fromkeys((*pending.missing, *found)))
    return Decided(Accept(place.band, reasons, missing=missing, notes=result.notes))


def _resolve_decision(workpiece: Workpiece, decision: Decision, band: BandRules, budget: Budget) -> Decided:
    """Apply modification/retry/band/solve-review budgets and fallback selection to an assessed round decision."""
    result = workpiece.evidence[-1]
    if isinstance(decision, Incomplete):
        retryable = (_decision_cause(t) for t in (*result.solver, *result.controls))
        retries = sum(isinstance(item, Retry) for item in workpiece.decisions)
        cause = next((c for c in retryable if c is not None and CAUSE_META[c].decision is Retry), None)
        if cause is not None and retries < budget.max_validation_retries:
            return Decided(Retry(cause, retries + 1), fallback=workpiece.fallback)
        return Decided(decision, fallback=workpiece.fallback)

    budget_left = workpiece.round < budget.max_modify_rounds
    stored = workpiece.fallback
    revise = final_revision(workpiece)
    review_findings = result.review.findings if result.review is not None else ()
    notes = (*_exhausted_notes(result), *_limited_notes(result.solver))

    if (
        revise
        and isinstance(decision, Modify)
        and decision.placement is not None
        and decision.placement.band in band.accepted
    ):
        final_note = "Placement is final after the final review's revision"
        decision = Accept(
            decision.placement.band, (*_tagged(decision.placement.band), final_note, *decision.findings[1:], *notes)
        )

    placement = decision.placement if isinstance(decision, Modify) else None
    accepted_band = placement.band if placement is not None and placement.band in band.accepted else None
    if isinstance(decision, Modify) and accepted_band is not None:
        if stored is not None and accepted_band is not stored.band:
            why = f"Clean revision placed {accepted_band}, not {stored.band}: a placement change is tagged, not reverted"
        elif any(_is_band_only(d) for d in workpiece.decisions):
            why = "The one band-only round is used"
        elif not budget_left:
            why = "Shared modification budget exhausted"
        else:
            why = ""
        if why:
            decision = Accept(accepted_band, (*_tagged(accepted_band), why, *decision.findings[1:], *notes))

    if isinstance(decision, Accept) and review_findings and budget_left and not revise:
        place = place_trials(result, band)
        decision = Modify((format_placement(place),), placement=place)
        placement, accepted_band = place, place.band

    if not isinstance(decision, Modify):
        final_dec = _enrich_accept(decision, workpiece) if isinstance(decision, Accept) else decision
        return Decided(final_dec, fallback=stored)

    chosen = _select_fallback(workpiece, placement, band)
    fault_label = "has a fault" if placement is None else f"placed {placement.band}"
    if revise:
        return Decided(_unrevised(revise, f"the revision {fault_label}", decision.findings))
    if accepted_band is not None or chosen is None:
        if not budget_left:
            return Decided(
                Abandon(
                    (f"budget.max_modify_rounds exhausted after {workpiece.round} modify rounds", *decision.findings)
                )
            )
        fallback_digest = chosen.submission.digest if chosen is not None else None
        return Decided(replace(decision, fallback=fallback_digest, review=review_findings), fallback=chosen)

    prefix = "Revision fault" if placement is None else "Revision placement"
    fault_notes = tuple(f"{prefix}: {finding}" for finding in decision.findings)
    return _restore_fallback(workpiece, chosen, f"The revision {fault_label}", fault_notes)


def evaluate_round(workpiece: Workpiece, band: BandRules, budget: Budget) -> Decided:
    """Sole owner of band acceptance, modification/retry/final-revision budgets, and fallback selection."""
    result = workpiece.evidence[-1]
    if result.confirms is not None:
        return confirmation_review(workpiece, band, budget)
    decision = assess(result, band, budget.max_missing_trials)
    return _resolve_decision(workpiece, decision, band, budget)


async def review(_ctx: Context, workpiece: Workpiece, config: TaskforgeConfig, _resources: Resources) -> Decided:
    """Evaluate the latest validation or confirmation evidence for the current submission."""
    if not workpiece.evidence:
        raise ValueError("Review requires validation evidence")
    result = workpiece.evidence[-1]
    if workpiece.submission is None or result.task_digest != workpiece.submission.digest:
        raise ValueError("Validation evidence does not cover the current submission")
    return config.review(workpiece, config.band, config.budget)
