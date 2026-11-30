# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Build validation and confirmation evidence through concurrent grading, solver waves, adversaries, and review."""

import asyncio
import contextlib
import logging
import time
from collections.abc import Awaitable, Callable, Sequence
from functools import partial

from rolloutengine.models import Rollout, TaskRolloutSpec, TraceMode
from taskcompendium.grading_result import GradeResult, Outcome

from taskforge.config import TaskforgeConfig
from taskforge.content_hash import digest
from taskforge.effects.context import Context
from taskforge.effects.events import Billing, Note, Resolved, event_digest
from taskforge.effects.issues import DecisionModelUnavailable, Hold, OutputBudgetExhausted, Restart
from taskforge.harness.tools.evidence import FinalReportTool
from taskforge.lowering import InvalidTaskSpec, lower, lowering_settings
from taskforge.models import (
    Accept,
    Cause,
    Confirm,
    Control,
    ControlResult,
    Modify,
    SolveReview,
    Submission,
    TrialOutcome,
    TrialResult,
    Validated,
    ValidationResult,
    Workpiece,
)
from taskforge.resources.grading import GradeCandidate
from taskforge.resources.rollouts import GenerateRollout, GradeRollout, HeldSlot, LimitedTrial
from taskforge.resources.runtime import Resources
from taskforge.stages.adversary import adversary_result
from taskforge.stages.classify import grade_cause, grader_infra_unavailable, trial_cause
from taskforge.stages.rules import earlier_findings, shipped_round, should_solve_review
from taskforge.stages.solve_review import build_evidence, earlier_reports, shipped_notes, solve_review

logger = logging.getLogger(__name__)

type SolverPair = tuple[TrialResult, Rollout | None]


async def control_result(ctx: Context, spec: TaskRolloutSpec, index: int, control: Control) -> ControlResult:
    grade = await ctx.emit(GradeCandidate(spec, control.candidate))
    cause = grade_cause(grade, spec.task)
    return ControlResult(index, grade, cause is None and control.expected.met_by(grade), cause)


async def solver_result(ctx: Context, spec: TaskRolloutSpec, trial: int, attempt: int) -> SolverPair:
    """Run one solver slot via split ``GenerateRollout`` + ``GradeRollout`` cached effects."""
    for retry in range(2):
        request = GenerateRollout(spec, trial, attempt)
        generated = None
        try:
            generated = await ctx.emit(request)
        except* OutputBudgetExhausted:
            ctx.notify(Note(f"Solver {trial}: output budget exhausted on attempt {retry + 1} of 2"))
        if generated is None:
            continue
        rollout_key = event_digest(request)
        outcome = await ctx.emit(GradeRollout(spec, trial, attempt, rollout_key, digest(generated), generated=generated))
        if isinstance(outcome, HeldSlot):
            return TrialResult(trial, None, Cause.HELD, outcome.reason, rollout_key=rollout_key), outcome.rollout
        if isinstance(outcome, LimitedTrial):
            return TrialResult(trial, outcome.grade, outcome.limit, rollout_key=rollout_key), outcome.rollout
        return (
            TrialResult(trial, outcome.grade, trial_cause(outcome, spec.task), rollout_key=rollout_key),
            outcome.rollout,
        )
    return TrialResult(trial, GradeResult(Outcome.SUBMISSION_FAILURE, 0.0, "output budget exhausted")), None


def _batch_refusal(trials: Sequence[TrialResult], max_missing: int) -> Hold | None:
    held = [f"solver trial {t.trial}: {t.detail}" for t in trials if t.cause is Cause.HELD]
    return Hold("; ".join(held)) if len(held) > max_missing else None


async def _run_solver_wave(
    ctx: Context,
    spec: TaskRolloutSpec,
    phase: str,
    attempt: int,
    occupied: Sequence[int],
    count: int,
    *,
    concurrency: int,
    heartbeat: float,
    max_missing: int = 0,
    should_stop: Callable[[], bool] = lambda: False,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> tuple[SolverPair, ...]:
    """Run ``count`` solver slots numbered past ``occupied`` with bounded concurrency and heartbeat logging.

    Every admitted slot settles before raising ``Hold``, ``DecisionModelUnavailable``, or ``Restart``;
    unstarted slots exit early once any sibling holds or defers.
    """
    if count <= 0:
        return ()
    first = max(occupied, default=-1) + 1
    gate = asyncio.Semaphore(concurrency)
    running: dict[int, float] = {}
    stop_early = False

    async def _run_slot(trial: int) -> SolverPair | None:
        nonlocal stop_early
        async with gate:
            if stop_early or should_stop():
                return None
            running[trial] = clock()
            try:
                return await solver_result(ctx, spec, trial, attempt)
            except (DecisionModelUnavailable, Hold):
                stop_early = True
                raise
            finally:
                running.pop(trial, None)

    async def _heartbeat() -> None:
        while True:
            await sleep(heartbeat)
            now = clock()
            listed = "".join(f" [trial {t} {now - started:.0f}s]" for t, started in running.items())
            msg = f"Solver {phase} attempt {attempt}: {len(running)} running{listed}"
            logger.info("%s", msg)
            ctx.notify(Note(msg))

    ticker = asyncio.create_task(_heartbeat())
    try:
        raw_results = await asyncio.gather(*(_run_slot(t) for t in range(first, first + count)), return_exceptions=True)
    finally:
        ticker.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await ticker

    done = [r for r in raw_results if isinstance(r, tuple)]
    errors = [r for r in raw_results if isinstance(r, BaseException)]
    for err in errors:
        if not isinstance(err, Restart | Hold | DecisionModelUnavailable):
            raise err

    hard_holds = [e for e in errors if isinstance(e, Hold) and not isinstance(e, DecisionModelUnavailable)]
    unfinished = [e for e in errors if isinstance(e, Restart | DecisionModelUnavailable)]
    refusal = _batch_refusal([trial for trial, _ in done], max_missing)
    if hard_holds:
        raise ExceptionGroup(f"Solver {phase} slots held", [*hard_holds, *([refusal] if refusal else [])])
    if unfinished and refusal:
        raise refusal
    if unfinished:
        raise ExceptionGroup(f"Solver {phase} slots did not finish", unfinished)
    return tuple(done)


def _solver_spec(submission: Submission, config: TaskforgeConfig, resources: Resources) -> TaskRolloutSpec:
    settings = lowering_settings(config.policy)
    return lower(submission.task, settings, resources.factories).model_copy(update={"trace": TraceMode.MESSAGES})


async def _maybe_review(
    ctx: Context,
    workpiece: Workpiece,
    config: TaskforgeConfig,
    resources: Resources,
    solver_task: asyncio.Task[tuple[SolverPair, ...]],
    control_tasks: Sequence[asyncio.Task[ControlResult]],
) -> SolveReview | None:
    pairs = await solver_task
    trials = tuple(trial for trial, _ in pairs)
    controls = tuple([await task for task in control_tasks])
    submission = workpiece.submission
    if submission is None:
        return None
    probe = ValidationResult(submission.digest, trials, controls, ())
    if not should_solve_review(probe, config.band, config.budget.max_missing_trials):
        return None
    return await solve_review(ctx, config, resources, workpiece.proposal, submission, pairs)


async def validate(ctx: Context, workpiece: Workpiece, config: TaskforgeConfig, resources: Resources) -> Validated:
    """Lower the current submission and run controls, the solver wave, adversaries, and solve-review."""
    submission = workpiece.submission
    if submission is None:
        raise ValueError("Validation requires a submission")
    try:
        spec = _solver_spec(submission, config, resources)
    except (ValueError, NotImplementedError) as error:
        return Validated(
            ValidationResult(
                submission.digest,
                (),
                (),
                (),
                lowering_error=str(error),
                lowering_cause=Cause.INVALID_TASK if isinstance(error, InvalidTaskSpec) else Cause.GRADER_INFRA,
            )
        )
    solver_cfg = config.policy.settings.solver
    async with ctx.scope("validate", bills=Billing.SOLVER):
        ctx.observe(Resolved, grader_infra_unavailable)
        async with asyncio.TaskGroup() as group:
            controls = [
                group.create_task(control_result(ctx, spec, index, control))
                for index, control in enumerate(submission.controls)
            ]
            solver = group.create_task(
                _run_solver_wave(
                    ctx,
                    spec,
                    "validation",
                    len(workpiece.evidence),
                    (),
                    solver_cfg.k,
                    concurrency=solver_cfg.concurrency,
                    heartbeat=solver_cfg.heartbeat_interval,
                    max_missing=config.budget.max_missing_trials,
                )
            )
            adversary = [
                group.create_task(adversary_result(ctx, workpiece, config, resources, spec, name))
                for name in config.policy.settings.adversary.roster
            ]
            review = group.create_task(_maybe_review(ctx, workpiece, config, resources, solver, controls))
        await ctx.check()
        return Validated(
            ValidationResult(
                submission.digest,
                tuple(trial for trial, _ in solver.result()),
                tuple(control.result() for control in controls),
                tuple(result.result() for result in adversary),
                review=review.result(),
            )
        )


async def confirm(ctx: Context, workpiece: Workpiece, config: TaskforgeConfig, resources: Resources) -> Validated:
    """Run additional confirmation solver trials and final review; store only the newly added trials."""
    accepted, submission = workpiece.decisions[-1], workpiece.submission
    assert isinstance(accepted, Confirm) and submission is not None, "confirmation follows a Confirm decision"
    index = shipped_round(accepted, workpiece)
    round_, cfg = workpiece.evidence[index], config.policy.settings
    spec = _solver_spec(submission, config, resources)
    base = tuple(t for t in round_.solver if t.outcome is not TrialOutcome.UNSCORED)
    base_pairs: list[SolverPair] = []
    async with ctx.scope("confirm", bills=Billing.CONFIRMATION):
        ctx.observe(Resolved, grader_infra_unavailable)
        for trial in base:
            rollout: Rollout | None = None
            if trial.rollout_key is not None:
                cached = await ctx.cached_value(GenerateRollout(spec, trial.trial, index))
                rollout = cached.rollout if cached is not None else resources.rollouts.retained.get(trial.rollout_key)
            base_pairs.append((trial, rollout))
        added_pairs = await _run_solver_wave(
            ctx,
            spec,
            "confirmation",
            len(workpiece.evidence),
            [t.trial for t in round_.solver],
            cfg.solver.confirmation_k,
            concurrency=cfg.solver.concurrency,
            heartbeat=cfg.solver.heartbeat_interval,
            max_missing=config.budget.max_missing_trials,
        )
        await ctx.check()
        added = tuple(trial for trial, _ in added_pairs)
        if (held := _batch_refusal(added, config.budget.max_missing_trials)) is not None:
            raise held
        pairs = (*base_pairs, *added_pairs)
        all_trials = tuple(trial for trial, _ in pairs)
        earlier = tuple(f for r in workpiece.evidence if r.review for f in earlier_findings(r.review))
        evidence = build_evidence(submission, pairs, cfg.tools.output_chars)
        probe = ValidationResult(submission.digest, all_trials, round_.controls, ())
        review: SolveReview | None = None
        if should_solve_review(probe, config.band, config.budget.max_missing_trials):
            review = await solve_review(
                ctx,
                config,
                resources,
                workpiece.proposal,
                submission,
                pairs,
                prompts="solve_review.final",
                report=partial(FinalReportTool, earlier=earlier),
                previous=earlier_reports(workpiece),
                bills=Billing.FINAL_REVIEW,
                index=evidence,
            )
    noted = (
        *(
            f
            for d in workpiece.decisions
            if isinstance(d, Accept | Confirm) or (isinstance(d, Modify) and d.final)
            for f in d.notes
        ),
        *(() if review is None else (*review.notes, *review.findings)),
    )
    notes = shipped_notes(evidence, noted)
    return Validated(ValidationResult(submission.digest, added, (), (), review=review, confirms=index, notes=notes))
