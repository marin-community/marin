# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0


"""Review complete evidence before accepting or requesting author repair."""

import math
from collections import Counter

from taskcompendium.grading_result import GradeResult, Outcome

from taskforge.model.quality import QualityProfile
from taskforge.model.review import (
    Accept,
    AdversaryStatus,
    BandOutcome,
    BandRules,
    Budget,
    Cause,
    ControlResult,
    Decision,
    Difficulty,
    DifficultyUse,
    Incomplete,
    Modify,
    Reject,
    RejectKind,
    Retry,
    TrialResult,
    ValidationResult,
)
from taskforge.model.workpiece import Workpiece
from taskforge.stages.classify import CAUSE_DECISIONS

NO_CONTROLS = "The task has no controls: add controls that test its grader"
HARDENING_FINDING = "Make the task harder while preserving correct controls and grading."
SOLVER_LIMITS = frozenset({Cause.AGENT_TIMEOUT, Cause.BUDGET_EXHAUSTED, Cause.GENERATION_LIMIT})


def control_defects(controls: tuple[ControlResult, ...]) -> tuple[ControlResult, ...]:
    """Identify graded mismatches and invalid verifiers that require author revision."""
    return tuple(
        control
        for control in controls
        if control.grade is not None and not control.met and control.cause in (None, Cause.INVALID_TASK)
    )


def passed(grade: GradeResult) -> bool:
    if grade.status is Outcome.SUBMISSION_FAILURE:
        return False
    if grade.passed is not None:
        return grade.passed
    reward, score_max = grade.reward or 0.0, grade.score_max
    return reward >= score_max or math.isclose(reward, score_max, rel_tol=1e-9, abs_tol=1e-9)


def measure_difficulty(solver: tuple[TrialResult, ...], band: BandRules) -> Difficulty | None:
    """Measure completed solver trials and count solver limits as unsuccessful attempts."""
    measured = tuple(
        trial for trial in solver if trial.cause in SOLVER_LIMITS or (trial.cause is None and trial.grade is not None)
    )
    if not measured:
        return None
    solved = sum(trial.cause is None and trial.grade is not None and passed(trial.grade) for trial in measured)
    rate = solved / len(measured)
    return Difficulty(rate, band.place(rate), len(measured))


def exhausted_notes(result: ValidationResult) -> tuple[str, ...]:
    """Why acceptance stands without an adversary report; never author-facing findings."""
    return tuple(
        f"{trial.name}: {reason}"
        for trial in result.adversary
        if trial.status is AdversaryStatus.EXHAUSTED
        for reason in trial.reasons
    )


def default_review(workpiece: Workpiece, band: BandRules, budget: Budget) -> Decision:
    result = workpiece.evidence[-1]
    decision = assess(result, band)
    if isinstance(decision, Incomplete):
        limits = SOLVER_LIMITS if band.use is not DifficultyUse.ADMISSION else ()
        retryable = [
            t.cause or (Cause.NO_GRADE if t.grade is None else None)
            for t in (*result.solver, *result.controls)
            if not (isinstance(t, TrialResult) and t.cause in limits)
        ]
        retries = sum(isinstance(item, Retry) for item in workpiece.decisions)
        cause = next((cause for cause in retryable if CAUSE_DECISIONS.get(cause) is Retry), None)
        if cause is not None and retries < budget.max_validation_retries:
            return Retry(cause, retries + 1)
    # A too-easy task gets one hardening round and is then accepted with `accepted_with: too_easy`.
    # If the hardening moved it out of the too-easy band, the pre-hardening submission is restored.
    if band.use is DifficultyUse.ADMISSION and isinstance(decision, Modify) and BandOutcome.TOO_EASY in band.accepted:
        if workpiece.too_easy_baseline is not None:
            revert = decision.placement is not BandOutcome.TOO_EASY
            reasons = ("accepted_with: too_easy",)
            if revert:
                reasons += ("Hardening regressed; reverted to the previously validated submission", *decision.findings)
            return Accept(BandOutcome.TOO_EASY, (*reasons, *exhausted_notes(result)), revert=revert)
        if decision.placement is BandOutcome.TOO_EASY and workpiece.modify_rounds >= budget.max_modify_rounds:
            reasons = ("accepted_with: too_easy", "Shared modification budget exhausted", *exhausted_notes(result))
            return Accept(BandOutcome.TOO_EASY, reasons)
    return decision


def assess(result: ValidationResult, band: BandRules) -> Decision:
    if result.lowering_error is not None:
        decision = Modify if result.lowering_cause is Cause.INVALID_TASK else Incomplete
        return decision((f"Lowering failed: {result.lowering_error}",))
    if (
        result.quality is not None
        and result.quality.profile is QualityProfile.WORKSPACE_STATE
        and (defects := control_defects(result.controls))
    ):
        findings = tuple(f"Control {control.index} violates its expected reward" for control in defects)
        findings += tuple(
            control.grade.error
            for control in defects
            if control.cause is Cause.INVALID_TASK and control.grade is not None and control.grade.error
        )
        return Modify(findings)
    if not result.solver:
        return Incomplete(("Required solver evidence is absent",))
    trials = (*result.solver, *result.controls, *(f for a in result.adversary for f in a.findings))
    limits = SOLVER_LIMITS if band.use is not DifficultyUse.ADMISSION else (Cause.GENERATION_LIMIT,)
    causes = Counter(
        t.cause or (Cause.NO_GRADE if t.grade is None else None)
        for t in trials
        if not (isinstance(t, TrialResult) and t.cause in limits)
    )
    unavailable = tuple(
        f"{count} ungraded trial(s): {cause}"
        for cause, count in sorted((cause, count) for cause, count in causes.items() if cause is not None)
        if CAUSE_DECISIONS[cause] not in (Modify, Reject)
    )
    unavailable += tuple(
        f"{trial.name}: {reason}"
        for trial in result.adversary
        if trial.status is AdversaryStatus.FAILED
        for reason in trial.reasons or ("Adversary search is incomplete (reason unavailable)",)
    )
    if unavailable:
        return Incomplete(unavailable)
    if causes[Cause.BUDGET_EXHAUSTED]:
        return Reject(RejectKind.BUDGET, ("An explicitly configured trial budget was exhausted",))
    # The submit gate requires a control, so only a task from another source arrives without one.
    findings: tuple[str, ...] = () if result.controls else (NO_CONTROLS,)
    findings += tuple(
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
        f"{trial.name}: {finding.claim}"
        for trial in result.adversary
        for finding in trial.findings
        if finding.met or CAUSE_DECISIONS.get(finding.cause) is Modify
    )
    unstarted = tuple(
        f"{trial.name}: {reason}"
        for trial in result.adversary
        if trial.status is AdversaryStatus.UNSTARTED
        for reason in trial.reasons
    )
    if band.use is not DifficultyUse.ADMISSION:
        if findings:
            return Modify(findings)
        if unstarted:
            return Incomplete(unstarted)
        return Accept(None, exhausted_notes(result))
    solved = sum(
        passed(trial.grade)
        for trial in result.solver
        if trial.grade is not None and trial.cause is not Cause.GENERATION_LIMIT
    )
    place = band.place(solved / len(result.solver))
    finding = f"{solved} of {len(result.solver)} trials solved: {place}"
    if findings:
        # A source task's first author also needs the solve rate its review measured, not only the missing
        # controls; trials that failed as task defects measured nothing, so then there is no rate to report.
        measured = not any(CAUSE_DECISIONS.get(trial.cause) is Modify for trial in result.solver)
        return Modify((*findings, finding) if NO_CONTROLS in findings and measured else findings)
    if unstarted:
        # The setup failure that stopped an adversary normally fails the solver trials too; alone it is incomplete.
        return Incomplete(unstarted)
    if place is BandOutcome.IN_BAND and place in band.accepted:
        return Accept(place, exhausted_notes(result))
    if place is BandOutcome.TOO_EASY:
        finding += f". {HARDENING_FINDING} This is the one hardening attempt."
    return Modify((finding,), placement=place)
