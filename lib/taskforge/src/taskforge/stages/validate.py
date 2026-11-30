# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Build validation evidence through concurrent grading, solver waves, and adversary effects."""

import asyncio
import contextlib
import logging
import time
from collections.abc import Awaitable, Callable, Sequence

from rolloutengine.models import Rollout, TaskRolloutSpec, TraceMode
from taskcompendium.grading_result import GradeResult, Outcome

from taskforge.config import TaskforgeConfig
from taskforge.content_hash import digest
from taskforge.effects.context import Context
from taskforge.effects.events import Billing, Note, Resolved, event_digest
from taskforge.effects.issues import DecisionModelUnavailable, Hold, OutputBudgetExhausted, Restart
from taskforge.lowering import InvalidTaskSpec, lower, lowering_settings
from taskforge.models import Cause, Control, ControlResult, TrialResult, Validated, ValidationResult, Workpiece
from taskforge.resources.grading import GradeCandidate
from taskforge.resources.rollouts import GenerateRollout, GradeRollout, HeldSlot, LimitedTrial
from taskforge.resources.runtime import Resources
from taskforge.stages.adversary import adversary_result
from taskforge.stages.classify import grade_cause, grader_infra_unavailable, trial_cause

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


async def validate(ctx: Context, workpiece: Workpiece, config: TaskforgeConfig, resources: Resources) -> Validated:
    """Lower the current submission and run controls, the solver wave, and adversaries."""
    submission = workpiece.submission
    if submission is None:
        raise ValueError("Validation requires a submission")
    settings = lowering_settings(config.policy)
    try:
        spec = lower(submission.task, settings, resources.factories).model_copy(update={"trace": TraceMode.MESSAGES})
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
        await ctx.check()
        return Validated(
            ValidationResult(
                submission.digest,
                tuple(trial for trial, _ in solver.result()),
                tuple(control.result() for control in controls),
                tuple(result.result() for result in adversary),
            )
        )
