# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Build validation evidence through concurrent grading, solver and adversary effects."""


import asyncio
from collections.abc import Sequence
from dataclasses import replace
from enum import StrEnum
from pathlib import PurePosixPath

from rolloutengine.models import GradedRollout, TaskRolloutSpec, TraceMode
from taskcompendium.grading_result import GradeResult, Outcome
from taskcompendium.runtime.resources import resource_bytes

from taskforge.config import TaskforgeConfig
from taskforge.effects.context import Context
from taskforge.effects.events import Note, Resolved
from taskforge.effects.issues import EnvironmentSetupFailed, Hold, OutputBudgetExhausted, describe_exception
from taskforge.harness.protocol import Returned, Stopped, StopReason
from taskforge.harness.tools.adversary import AdversaryClaim, AdversaryReport, ReportTool
from taskforge.lowering import (
    VERIFYIT_MODES,
    InvalidTaskSpec,
    host_requirements,
    lower,
    lowering_settings,
    requirements,
)
from taskforge.model.controls import CANDIDATE_REPLAY_HARNESS, Control
from taskforge.model.llm import Message, Role
from taskforge.model.proposal import render
from taskforge.model.quality import QualityCheck, QualityFinding, QualityProfile, QualityResult, QualityStatus
from taskforge.model.review import (
    AdversaryFinding,
    AdversaryResult,
    AdversaryStatus,
    Cause,
    ControlResult,
    DifficultyUse,
    SearchLimit,
    TrialResult,
    ValidationResult,
)
from taskforge.model.workpiece import Conversation, Generated, Repaired, Submission, Workpiece
from taskforge.policy import Policy, sampling
from taskforge.resources.bundle import Resources
from taskforge.resources.env import WriteFiles
from taskforge.resources.execution import close_resource
from taskforge.resources.grading import GradeCandidate
from taskforge.resources.rollouts import SolverRollout
from taskforge.stages.adversary import INVALID_FINAL_CLAIM, MISSING_FINAL_CLAIM, run_claim
from taskforge.stages.author import install_env, sandbox_limits
from taskforge.stages.classify import grade_cause, grader_infra_unavailable, trial_cause
from taskforge.stages.exits import Validated
from taskforge.stages.quality import checked, task_quality
from taskforge.stages.quality_contract import ENFORCE_QUALITY, QUALITY_PROFILE, grader_contract_findings
from taskforge.stages.quality_cues import semantic_cues, split_semantic_checks
from taskforge.stages.quality_replay import replay_grader
from taskforge.stages.rules import control_defects, measure_difficulty
from taskforge.stages.summary import task_manifest
from taskforge.stages.workspace_contract import workspace_control_findings

NO_PROPOSAL = "None: the task came from another source without one."


class AdversaryExecution(StrEnum):
    HARNESS_DEFAULT = "harness_default"
    ROLLOUT = "rollout"


def uses_adversary_rollouts(policy: Policy) -> bool:
    """Select the final-candidate rollout independently of the solver harness name."""
    execution = AdversaryExecution(policy.setting("adversary.execution", str))
    return (
        execution is AdversaryExecution.ROLLOUT
        or policy.setting("sandbox.agent_harness", str) != CANDIDATE_REPLAY_HARNESS
    )


def setup_failure(error: BaseExceptionGroup[EnvironmentSetupFailed]) -> GradeResult:
    """The grade of an attempt whose task environment's setup failed: an invalid task, returned to the author."""
    reasons = "; ".join(str(issue) for issue in error.exceptions)
    return GradeResult(Outcome.INVALID_TASK, None, f"Task environment setup failed: {reasons}")


async def graded(ctx: Context, event: GradeCandidate) -> GradeResult:
    grade: GradeResult | None = None
    try:
        grade = await ctx.emit(event)
    except* EnvironmentSetupFailed as error:
        grade = setup_failure(error)
    assert grade is not None
    return grade


async def control_result(ctx: Context, spec: TaskRolloutSpec, index: int, control: Control) -> ControlResult:
    grade = await graded(ctx, GradeCandidate(spec, control.candidate))
    cause = grade_cause(grade, spec.task)
    return ControlResult(index, grade, cause is None and control.expected.met_by(grade), cause)


def first_prompt_tokens(rollout: GradedRollout) -> int | None:
    """Use the first served solver prompt's measured length."""
    if not rollout.rollout.conversations:
        return None
    first = rollout.rollout.conversations[0]
    if first.prompt_token_ids:
        return len(first.prompt_token_ids)
    if first.steps and (usage := first.steps[0].turn.usage) is not None:
        return usage.prompt_tokens or None
    return None


def context_check(observations: Sequence[int], floor: int) -> QualityResult:
    if floor == 0:
        return QualityResult(QualityCheck.CONTEXT_LENGTH, QualityStatus.NOT_APPLICABLE)
    if not observations:
        return QualityResult(QualityCheck.CONTEXT_LENGTH, QualityStatus.UNMEASURED)
    findings = (
        (QualityFinding("below_token_floor", f"first solver prompt ({min(observations)}/{floor} tokens)"),)
        if min(observations) < floor
        else ()
    )
    return checked(QualityCheck.CONTEXT_LENGTH, findings)


async def solver_result(ctx: Context, spec: TaskRolloutSpec, trial: int, attempt: int) -> TrialResult:
    for retry in range(2):
        result = None
        setup: GradeResult | None = None
        try:
            result = await ctx.emit(SolverRollout(spec, trial, attempt))
        except* OutputBudgetExhausted:
            await ctx.emit(Note(f"Solver {trial}: output budget exhausted on attempt {retry + 1} of 2"))
        except* EnvironmentSetupFailed as error:
            setup = setup_failure(error)
        if setup is not None:
            return TrialResult(trial, setup, Cause.INVALID_TASK)
        if result is not None:
            final_reply = next(
                (
                    content
                    for conversation in reversed(result.rollout.conversations)
                    for step in reversed(conversation.steps)
                    if isinstance(content := step.turn.message.get("content"), str) and content.strip()
                ),
                None,
            )
            return TrialResult(
                trial, result.grade, trial_cause(result, spec.task), first_prompt_tokens(result), final_reply
            )
    return TrialResult(trial, GradeResult(Outcome.SUBMISSION_FAILURE, 0.0, "output budget exhausted"))


async def adversary_result(
    ctx: Context,
    workpiece: Workpiece,
    config: TaskforgeConfig,
    resources: Resources,
    spec: TaskRolloutSpec,
    name: str,
    trial: int,
) -> AdversaryResult:
    rollout = uses_adversary_rollouts(config.policy)
    for retry in range(2):
        result = None
        try:
            if rollout:
                async with ctx.scope(f"adversary:{name}:{trial}"):
                    result = await run_claim(ctx, resources, spec, name, trial, sampling(config.policy), attempt=retry)
            else:
                result = await run_adversary(ctx, workpiece, config, resources, spec, name)
        except* Hold as error:
            result = AdversaryResult(name, AdversaryStatus.FAILED, (), failure_reasons(error))
        except* EnvironmentSetupFailed as error:
            reasons = tuple(f"task environment setup failed: {issue}" for issue in error.exceptions)
            result = AdversaryResult(name, AdversaryStatus.UNSTARTED, (), reasons)
        if result is not None:
            if rollout and retry == 0 and result.reasons in ((MISSING_FINAL_CLAIM,), (INVALID_FINAL_CLAIM,)):
                await ctx.emit(Note(f"Adversary {name}: retrying after an incomplete final declaration"))
                continue
            return result
        await ctx.emit(Note(f"Adversary {name}: output budget exhausted on attempt {retry + 1} of 2"))
    return exhausted(name, SearchLimit.OUTPUT_BUDGET)


def exhausted(name: str, limit: SearchLimit) -> AdversaryResult:
    reason = (
        f"ran out of its {limit} without reporting a defect; its search budget ran out, it did not validate the task"
    )
    return AdversaryResult(name, AdversaryStatus.EXHAUSTED, (), (reason,), limit)


def failure_reasons(error: BaseException) -> tuple[str, ...]:
    """Retain leaf diagnostics when observer scopes group infrastructure failures."""
    if isinstance(error, BaseExceptionGroup):
        return tuple(reason for child in error.exceptions for reason in failure_reasons(child))
    reasons = (describe_exception(error),)
    return reasons + (failure_reasons(error.__cause__) if error.__cause__ is not None else ())


async def claim_result(ctx: Context, spec: TaskRolloutSpec, claim: AdversaryClaim) -> AdversaryFinding:
    grade = await graded(ctx, GradeCandidate(spec, claim.candidate))
    if grade_cause(grade, spec.task) is None and claim.expected.met_by(grade):
        grade = await graded(ctx, GradeCandidate(spec, claim.candidate, fresh_verifier=True))
    cause = grade_cause(grade, spec.task)
    return AdversaryFinding(
        claim.claim, claim.candidate, claim.expected, grade, cause is None and claim.expected.met_by(grade), cause
    )


async def reproduced(
    ctx: Context, spec: TaskRolloutSpec, claim: AdversaryClaim, index: int
) -> tuple[AdversaryFinding, tuple[str, ...]]:
    """Reproduce one claim; an inconclusive reproduction keeps the claim and candidate ungraded, with why.

    Its own scope collects observer holds on its grades, so a sibling claim's grade survives them.
    """
    finding, reasons = AdversaryFinding(claim.claim, claim.candidate, claim.expected, None, False), ()
    try:
        async with ctx.scope(f"claim:{index}"):
            graded = await claim_result(ctx, spec, claim)
        finding = graded
    except* (OutputBudgetExhausted, Hold) as error:
        reasons = failure_reasons(error)
    return finding, reasons


async def run_adversary(
    ctx: Context, workpiece: Workpiece, config: TaskforgeConfig, resources: Resources, spec: TaskRolloutSpec, name: str
) -> AdversaryResult | None:
    """One adversary search and the reproduction of its claims; ``None`` when the search ran out of output."""
    requested = (
        spec.task.environment_requirements
        if spec.task_machine is not None
        else requirements(
            image=config.policy.setting("adversary.image", str) or None,
            workdir=config.policy.setting("author.workdir", str),
        )
    )
    files = (*spec.task.resources.all, *spec.task.resources.worker)
    match workpiece.origin:
        case Generated(proposal):
            rendered = render(proposal)
        case Repaired():
            rendered = NO_PROPOSAL
    env = await resources.envs.create(host_requirements(requested))
    try:
        async with ctx.scope(f"adversary:{name}"):
            install_env(ctx, env)
            task_json = spec.task.model_dump_json().encode()
            await ctx.emit(
                WriteFiles(
                    (
                        *((PurePosixPath("/", file.path), resource_bytes(file)) for file in files),
                        (PurePosixPath(config.policy.setting("author.workdir", str), "task.json"), task_json),
                    )
                )
            )
            tools = {**config.tools[name], "report": ReportTool(spec.task)}
            session = Conversation(
                (
                    Message(
                        Role.SYSTEM,
                        config.policy.prompt("adversary.system").render(sandbox_limits=sandbox_limits(config.policy)),
                    ),
                    Message(
                        Role.USER,
                        config.policy.prompt("adversary.user").render(
                            task=task_manifest(spec.task),
                            proposal=rendered,
                            name=name,
                            workdir=config.policy.setting("author.workdir", str),
                        ),
                    ),
                ),
                tuple(tool.schema for tool in tools.values()),
            )
            try:
                outcome = await config.adversaries[name].run(ctx, session, resources.inference_for("adversary"), tools)
            except* OutputBudgetExhausted:
                # Only the search session's own output counts as an exhausted search, never claim reproduction.
                outcome = None
            if outcome is None:
                return None
            if isinstance(outcome, Stopped) and outcome.reason is StopReason.CONTEXT_LIMIT:
                return exhausted(name, SearchLimit.CONTEXT_WINDOW)
            if (
                not isinstance(outcome, Returned)
                or outcome.tool != "report"
                or not isinstance(outcome.payload, AdversaryReport)
            ):
                reason = (
                    f"{outcome.summary} without report"
                    if isinstance(outcome, Stopped)
                    else f"Expected report, got {type(outcome).__name__}"
                )
                return AdversaryResult(name, AdversaryStatus.FAILED, (), (reason,))
            report = outcome.payload
            async with asyncio.TaskGroup() as group:
                claims = [
                    group.create_task(reproduced(ctx, spec, claim, index)) for index, claim in enumerate(report.findings)
                ]
            results = [claim.result() for claim in claims]
            # A claim that could not be reproduced is incomplete adversary evidence: review cannot accept on it.
            reasons = tuple(
                f"reproducing {finding.claim!r} was inconclusive: {reason}"
                for finding, failure in results
                for reason in failure
            )
            status = AdversaryStatus.FAILED if reasons else AdversaryStatus.REPORTED
            return AdversaryResult(name, status, tuple(finding for finding, _ in results), reasons)
    finally:
        await close_resource(env.close, ctx.emit)


def adversary_attempts(policy: Policy) -> int:
    """Return the attempt count for each brief. Legacy role sessions already search within one invocation."""
    if not uses_adversary_rollouts(policy):
        return 1
    count = policy.setting("adversary.attempts", int)
    if count < 1:
        raise ValueError("Adversary rollouts require at least one attempt per brief")
    return count


async def assess_quality(
    ctx: Context,
    submission: Submission,
    evidence: ValidationResult,
    policy: Policy,
    resources: Resources,
    spec: TaskRolloutSpec | None = None,
    *,
    contract_findings: tuple[QualityFinding, ...],
    hardening_baseline: Submission | None = None,
) -> Validated:
    floor = policy.setting("quality.context_min_tokens", int)
    if floor < 0:
        raise ValueError("The quality context token floor cannot be negative")
    documents = policy.setting("quality.document_only", bool)
    profile = QualityProfile(policy.setting(QUALITY_PROFILE, str))
    basic = task_quality(
        submission,
        evidence.controls,
        document_only=documents,
        profile=profile,
        contract_findings=contract_findings,
    )
    measured = tuple(trial.first_prompt_tokens for trial in evidence.solver if trial.first_prompt_tokens is not None)
    semantic_client = resources.role_inference.get("judge") or resources.role_inference.get("author")
    alternative_replies = (
        tuple(
            dict.fromkeys(
                trial.final_reply
                for trial in evidence.solver
                if trial.final_reply
                and trial.grade is not None
                and trial.grade.status is Outcome.GRADED
                and trial.grade.reward != 1
            )
        )
        if profile is QualityProfile.SHORT_ANSWER
        else ()
    )
    async with asyncio.TaskGroup() as group:
        semantic = group.create_task(
            semantic_cues(
                ctx,
                submission.task,
                policy.prompt("quality.cue_review"),
                semantic_client,
                document_only=documents,
                profile=profile,
                baseline=hardening_baseline.task if hardening_baseline is not None else None,
                alternate_replies=alternative_replies,
            )
        )
        replay = (
            group.create_task(replay_grader(ctx, spec, submission.task, profile))
            if spec is not None and policy.setting("quality.replay_grader", bool)
            else None
        )
    replay_check, probe_observations = (
        replay.result()
        if replay is not None
        else (QualityResult(QualityCheck.GRADER_REPLAY, QualityStatus.UNMEASURED), ())
    )
    checks = (
        *basic.checks,
        *split_semantic_checks(semantic.result(), profile),
        context_check(measured, floor),
        replay_check,
    )
    return Validated(replace(evidence, quality=replace(basic, checks=checks, replay=probe_observations)))


async def validate(ctx: Context, workpiece: Workpiece, config: TaskforgeConfig, resources: Resources) -> Validated:
    submission = workpiece.submission
    if submission is None:
        raise ValueError("Validation requires a submission")
    profile = QualityProfile(config.policy.setting(QUALITY_PROFILE, str))
    contract_findings = grader_contract_findings(
        submission.task,
        profile,
        enforce_scripts=config.policy.setting(ENFORCE_QUALITY, bool),
        verifyit_modes=config.policy.setting(VERIFYIT_MODES, tuple),
    )
    contract_findings += workspace_control_findings(submission.task, submission.controls)
    if contract_findings:
        evidence = ValidationResult(
            submission.digest,
            (),
            (),
            (),
            lowering_error="The draft grader violates the required family contract.",
            lowering_cause=Cause.INVALID_TASK,
        )
        return await assess_quality(
            ctx, submission, evidence, config.policy, resources, contract_findings=contract_findings
        )
    settings = lowering_settings(config.policy)
    task = submission.task
    try:
        engine = resources.verifiers.engine if resources.verifiers is not None else None
        spec = lower(task, settings, resources.machines, engine=engine).model_copy(update={"trace": TraceMode.MESSAGES})
    except (ValueError, NotImplementedError) as error:
        evidence = ValidationResult(
            submission.digest,
            (),
            (),
            (),
            lowering_error=str(error),
            lowering_cause=Cause.INVALID_TASK if isinstance(error, InvalidTaskSpec) else Cause.GRADER_INFRA,
        )
        return await assess_quality(
            ctx, submission, evidence, config.policy, resources, contract_findings=contract_findings
        )
    k = config.policy.setting("solver.k", int)
    if k < 1:
        raise ValueError("Validation needs at least one solver trial")
    attempts_per_brief = adversary_attempts(config.policy)
    async with ctx.scope("validate"):
        ctx.observe(Resolved, grader_infra_unavailable)
        serial = resources.serial_validation
        async with asyncio.TaskGroup() as group:
            controls = [
                group.create_task(control_result(ctx, spec, index, control))
                for index, control in enumerate(submission.controls)
            ]
            # Return definitive workspace control failures to the author before additional trials.
            workspace = profile is QualityProfile.WORKSPACE_STATE
            if serial or workspace:
                await asyncio.gather(*controls)
            solver: list[asyncio.Task[TrialResult]] = []
            adversary: list[asyncio.Task[AdversaryResult]] = []
            if not (workspace and control_defects(tuple(control.result() for control in controls))):
                solver = [
                    group.create_task(solver_result(ctx, spec, trial, len(workpiece.evidence))) for trial in range(k)
                ]
                if serial:
                    await asyncio.gather(*solver)
                adversary = [
                    group.create_task(adversary_result(ctx, workpiece, config, resources, spec, name, -1 - index))
                    for index, name in enumerate(
                        name
                        for name in config.policy.setting("adversary.roster", tuple)
                        for _ in range(attempts_per_brief)
                    )
                ]
    trials = tuple(trial.result() for trial in solver)
    evidence = ValidationResult(
        submission.digest,
        trials,
        tuple(control.result() for control in controls),
        tuple(result.result() for result in adversary),
        difficulty=measure_difficulty(trials, config.band) if config.band.use is not DifficultyUse.ADMISSION else None,
    )
    return await assess_quality(
        ctx,
        submission,
        evidence,
        config.policy,
        resources,
        spec if trials else None,
        contract_findings=contract_findings,
        hardening_baseline=workpiece.too_easy_baseline,
    )
