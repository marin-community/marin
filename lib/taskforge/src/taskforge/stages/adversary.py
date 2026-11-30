# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Dual-brief adversary search, claim reproduction, and same-session replay feedback."""

import asyncio
import itertools
import json
from collections.abc import Callable, Sequence
from pathlib import PurePosixPath
from typing import cast

from rolloutengine.models import TaskRolloutSpec
from taskcompendium.grading_result import GradeResult, Outcome
from taskcompendium.models import TaskSpec
from taskcompendium.runtime.resources import resource_bytes

from taskforge.config import TaskforgeConfig
from taskforge.content_hash import digest
from taskforge.effects.context import Context
from taskforge.effects.events import Billing, Note
from taskforge.effects.issues import DecisionModelUnavailable, Hold, OutputBudgetExhausted, exception_reasons
from taskforge.harness.protocol import Returned, Stopped, StopReason, Tool
from taskforge.harness.role import Answer, Files, Fresh, Visit, sitting
from taskforge.harness.tools.adversary import AdversaryClaim, AdversaryReport, ReportTool
from taskforge.harness.tools.grade import GradeTool
from taskforge.lowering import lowering_settings, requirements
from taskforge.models import (
    CAUSE_META,
    TASK_FILENAME,
    AdversaryFinding,
    AdversaryOutcome,
    AdversaryResult,
    Candidate,
    Modify,
    Observation,
    ObservedStatus,
    Workpiece,
)
from taskforge.proposal import render
from taskforge.resources.grading import GradeCandidate
from taskforge.resources.runtime import Resources
from taskforge.stages.author import sandbox_limits
from taskforge.stages.classify import grade_cause
from taskforge.stages.rules import actionable, task_manifest

REPLAY_CLAIM_CHARS = 600
type _GradeRecorder = Callable[[Candidate, GradeResult, TaskSpec], None]


def _no_finding(how: str) -> str:
    return f"ran out of search budget without a finding ({how}); this is not a validation of the task"


def _observation(grade: GradeResult, task: TaskSpec) -> Observation | None:
    if (cause := grade_cause(grade, task)) is not None:
        return Observation(ObservedStatus.GRADER_ERROR) if CAUSE_META[cause].decision is Modify else None
    if grade.status is Outcome.SUBMISSION_FAILURE:
        return Observation(ObservedStatus.SUBMISSION_FAILURE)
    return Observation(ObservedStatus.GRADED, grade.reward)


def _shows_defect(claim: AdversaryClaim, grade: GradeResult, task: TaskSpec) -> bool:
    return (obs := _observation(grade, task)) is not None and claim.defect.shown_by(obs)


async def claim_result(
    ctx: Context, spec: TaskRolloutSpec, claim: AdversaryClaim, *, on_graded: _GradeRecorder | None = None
) -> AdversaryFinding:
    """Reproduce ``claim`` against the round verifier, then confirm on a fresh verifier."""
    grade = await ctx.emit(GradeCandidate(spec, claim.candidate))
    if on_graded is not None:
        on_graded(claim.candidate, grade, spec.task)
    if _shows_defect(claim, grade, spec.task):
        grade = await ctx.emit(GradeCandidate(spec, claim.candidate, fresh_verifier=True))
        if on_graded is not None:
            on_graded(claim.candidate, grade, spec.task)
    return AdversaryFinding(
        claim.claim,
        claim.candidate,
        claim.defect,
        grade,
        _shows_defect(claim, grade, spec.task),
        grade_cause(grade, spec.task),
    )


async def _reproduce_claim(
    ctx: Context, spec: TaskRolloutSpec, claim: AdversaryClaim, index: int, on_graded: _GradeRecorder
) -> tuple[AdversaryFinding, tuple[str, ...]]:
    try:
        async with ctx.scope(f"claim:{index}"):
            return await claim_result(ctx, spec, claim, on_graded=on_graded), ()
    except* DecisionModelUnavailable:
        raise
    except* (OutputBudgetExhausted, Hold) as error:
        reasons = exception_reasons(error)
    return AdversaryFinding(claim.claim, claim.candidate, claim.defect, None, False), reasons


def _extract_report(outcome: object) -> Returned[AdversaryReport] | None:
    if isinstance(outcome, Returned) and outcome.tool == "report" and isinstance(outcome.payload, AdversaryReport):
        return cast(Returned[AdversaryReport], outcome)
    return None


def _replay_feedback(missed: Sequence[AdversaryFinding], remaining: int) -> str:
    lines = [f"Validation replayed your report against the original task. {len(missed)} finding(s) did not reproduce:"]
    for i, f in enumerate(missed, 1):
        c, g = f.defect, f.grade
        raw = {} if g is None else {"status": g.status, "reward": g.reward, "error": g.error}
        replay = {k: v for k, v in {**raw, "cause": f.cause}.items() if v not in ("", None)}
        lines.append(
            f"{i}. Claim: {f.claim[:REPLAY_CLAIM_CHARS]}\n"
            f"   You reported: defect {c.defect}, grader_observed {c.observed.status} reward {c.observed.reward}, "
            f"deserved_reward {c.deserved_reward}.\n   The replay observed: {json.dumps(replay, default=str)}."
        )
    tail = f"After this you have {remaining} more revision(s)." if remaining else "This is your last revision."
    return "\n".join(
        (
            *lines,
            f"Call report again with a revised submission or an empty findings list; reproduced findings stay. {tail}",
        )
    )


async def _run_adversary(
    ctx: Context, workpiece: Workpiece, config: TaskforgeConfig, resources: Resources, spec: TaskRolloutSpec, name: str
) -> AdversaryResult | None:
    cfg = config.policy.settings
    workdir = cfg.author.workdir
    machine = (
        spec.task.environment_requirements
        if spec.task_machine is not None
        else requirements(image=cfg.adversary.image or None, workdir=workdir)
    )

    def files() -> Files:
        shared = (*spec.task.resources.all, *spec.task.resources.worker)
        return (
            *((PurePosixPath("/", f.path), resource_bytes(f)) for f in shared),
            (PurePosixPath(workdir, TASK_FILENAME), spec.task.model_dump_json().encode()),
        )

    graded: dict[str, Observation] = {}

    def record_grade(candidate: Candidate, grade: GradeResult, task: TaskSpec) -> None:
        if (shown := _observation(grade, task)) is not None:
            graded[digest(candidate)] = shown

    task_path = str(PurePosixPath(workdir, TASK_FILENAME))
    visit_tools: dict[str, Tool[object]] = {
        "grade": GradeTool(task_path, resources.factories, lowering_settings(config.policy), on_graded=record_grade),
        "report": ReportTool(spec.task, graded),
    }
    visit = Visit(f"adversary:{name}", machine, files, visit_tools, bills=Billing.ADVERSARY)
    async with sitting(ctx, config.adversary, visit, resources) as run:
        brief = config.policy.prompt(f"adversary.brief.{name}").template
        opening = Fresh(
            config.policy.prompt("adversary.system").render(sandbox_limits=sandbox_limits(config.policy)),
            config.policy.prompt("adversary.user").render(
                task=task_manifest(spec.task),
                proposal=render(workpiece.proposal),
                name=name,
                brief=brief,
                workdir=workdir,
            ),
        )
        try:
            outcome = await run(opening)
        except OutputBudgetExhausted:
            return None
        if isinstance(outcome, Stopped) and outcome.reason is StopReason.CONTEXT_LIMIT:
            return AdversaryResult(
                name,
                AdversaryOutcome.EXHAUSTED_CONTEXT,
                (),
                (_no_finding("its context window ran out before it reported"),),
            )
        if (report := _extract_report(outcome)) is None:
            reason = (
                f"{outcome.summary} without report"
                if isinstance(outcome, Stopped)
                else f"Expected report, got {type(outcome).__name__}"
            )
            return AdversaryResult(name, AdversaryOutcome.FAILED, (), (reason,))
        revisions = cfg.adversary.max_revisions
        replays: list[tuple[AdversaryFinding, tuple[str, ...]]] = []
        final_outcome, how = AdversaryOutcome.REPORTED, "its session ended with a report and no reproduced finding"
        for rev in itertools.count(1):
            async with asyncio.TaskGroup() as group:
                tasks = [
                    group.create_task(_reproduce_claim(ctx, spec, c, len(replays) + i, record_grade))
                    for i, c in enumerate(report.payload.findings)
                ]
            results = [task.result() for task in tasks]
            replays.extend(results)
            missed = tuple(f for f, fail in results if not fail and not actionable(f))
            if not missed or rev > revisions:
                break
            ctx.notify(Note(f"Adversary {name}: {len(missed)} finding(s) did not reproduce; revision {rev}"))
            exhausted_output = False
            try:
                ended = await run(Answer(report.session, _replay_feedback(missed, revisions - rev)))
            except* DecisionModelUnavailable:
                raise
            except* OutputBudgetExhausted:
                exhausted_output = True
                ended = None
            except* Hold as error:
                if not any(actionable(f) for f, _ in replays):
                    raise
                ctx.notify(Note(f"Adversary {name}: revision {rev} held: {'; '.join(exception_reasons(error))}"))
                ended = None
            if exhausted_output:
                final_outcome = AdversaryOutcome.EXHAUSTED_OUTPUT
                how = f"its output budget ran out during revision {rev}"
                break
            if (revised := _extract_report(ended)) is None:
                if isinstance(ended, Stopped) and ended.reason is StopReason.CONTEXT_LIMIT:
                    final_outcome, how = (
                        AdversaryOutcome.EXHAUSTED_CONTEXT,
                        f"its context window ran out during revision {rev}",
                    )
                else:
                    how = f"its revision {rev} ended without a report"
                break
            report = revised
        findings = tuple(f for f, _ in replays)
        reasons = tuple(f"reproducing {f.claim!r} was inconclusive: {r}" for f, fail in replays for r in fail)
        if reasons:
            return AdversaryResult(name, AdversaryOutcome.FAILED, findings, reasons)
        if any(actionable(f) for f in findings):
            return AdversaryResult(name, AdversaryOutcome.REPORTED, findings)
        if final_outcome is AdversaryOutcome.REPORTED:
            return AdversaryResult(name, AdversaryOutcome.REPORTED, findings)
        return AdversaryResult(name, final_outcome, findings, (_no_finding(how),))


async def adversary_result(
    ctx: Context, workpiece: Workpiece, config: TaskforgeConfig, resources: Resources, spec: TaskRolloutSpec, name: str
) -> AdversaryResult:
    """Run one adversary search, retrying once on initial sandbox output-budget exhaustion."""
    for retry in range(2):
        result: AdversaryResult | None = None
        try:
            result = await _run_adversary(ctx, workpiece, config, resources, spec, name)
        except* DecisionModelUnavailable:
            raise
        except* Hold as error:
            result = AdversaryResult(name, AdversaryOutcome.FAILED, (), exception_reasons(error))
        if result is not None:
            return result
        ctx.notify(Note(f"Adversary {name}: output budget exhausted on attempt {retry + 1} of 2"))
    return AdversaryResult(
        name, AdversaryOutcome.EXHAUSTED_OUTPUT, (), (_no_finding("its output budget ran out before it reported"),)
    )
