# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import asyncio
import json
from dataclasses import replace
from functools import partial
from pathlib import PurePosixPath
from unittest.mock import AsyncMock

import pytest
from jsonschema import Draft202012Validator
from rolloutengine.models import GradedRollout, Model, TaskRolloutSpec
from rolloutengine.test_support import arithmetic_task, rollout_spec
from taskcompendium.grading_result import GradeResult, GradingFailure, Outcome
from taskcompendium.models import EnvironmentRequirements, TaskSpec
from taskcompendium.runtime.resources import inline_resource

from taskforge.config import TaskforgeConfig, WorkspaceHydration
from taskforge.coordinator import apply_decision
from taskforge.effects.cache import MemoryCache
from taskforge.effects.context import Context
from taskforge.effects.events import Note, Resolved
from taskforge.effects.issues import ContextExceeded, Hold, OutputBudgetExhausted, Restart
from taskforge.harness.loop import AgenticHarness
from taskforge.harness.protocol import Returned, Stopped, StopReason, Submitted
from taskforge.harness.role import Role as HarnessRole
from taskforge.harness.tools.adversary import AdversaryClaim, AdversaryReport
from taskforge.lowering import machine_backend, requirements
from taskforge.models import (
    CONTROL,
    CONTROLS,
    WORKPIECE,
    Accept,
    AdversaryFinding,
    AdversaryOutcome,
    AdversaryResult,
    BandOutcome,
    BandRules,
    Budget,
    Candidate,
    Cause,
    ControlResult,
    Conversation,
    Defect,
    DefectClaim,
    Fallback,
    Incomplete,
    Message,
    Modify,
    Observation,
    ObservedStatus,
    Retry,
    Role,
    Terminal,
    TrialResult,
    ValidationResult,
    Workpiece,
)
from taskforge.policy import DEFAULT_POLICY, GRADER_BASE_IMAGE, sampling
from taskforge.proposal import REQUIRED_HEADINGS, ResearchNeed, TaskProposal, render
from taskforge.resources.grading import GradeCandidate, GradingResource, grade
from taskforge.resources.rollouts import GeneratedRollout, GenerateRollout
from taskforge.stages.adversary import adversary_result, claim_result
from taskforge.stages.author import author
from taskforge.stages.classify import grade_cause, replayable_grade
from taskforge.stages.rules import evaluate_round, review
from taskforge.stages.validate import control_result, solver_result, validate
from taskforge.test_support import (
    FakeEngine,
    FakeEnvFactory,
    FakeInference,
    RecordingHarness,
    fake_resources,
    fixed_model,
    sample_workpiece,
)
from taskforge.wiring import build_config


@pytest.fixture
def workpiece(proposal: TaskProposal) -> Workpiece:
    proposal = replace(
        proposal,
        header=replace(proposal.header, id="sum", research=(), research_need=ResearchNeed.NOT_NEEDED),
        body="\n\n".join(f"## {h}\n" + "Compute the exact sum using a script. " * 7 for h in REQUIRED_HEADINGS),
    )
    return sample_workpiece(proposal)


def _config(harness: RecordingHarness | None = None) -> TaskforgeConfig:
    setup = build_config(DEFAULT_POLICY.overlaid({"adversary.roster": []}), {})
    return replace(
        setup,
        author=replace(
            setup.author,
            harness=harness or RecordingHarness(Stopped(StopReason.FINISHED, Conversation((), ()))),
        ),
    )


def _adversary_config(harness: RecordingHarness) -> TaskforgeConfig:
    setup = _config(harness)
    return replace(
        setup,
        policy=setup.policy.overlaid({"adversary.roster": ["false_accept"], "adversary.max_revisions": 0}),
        adversary=HarnessRole("adversary", harness, {}),
    )


_FALSE_ACCEPT = DefectClaim(Defect.FALSE_ACCEPT, Observation(ObservedStatus.GRADED, 1.0), 0.0)


def _evidence(solved: int = 1, *, controls_met: bool = True) -> ValidationResult:
    return ValidationResult(
        "task",
        tuple(TrialResult(i, GradeResult(Outcome.GRADED, float(i < solved))) for i in range(3)),
        (ControlResult(0, GradeResult(Outcome.GRADED, 1), controls_met),),
        (),
    )


def _decide(wp: Workpiece) -> Workpiece:
    wp = replace(wp, session=wp.session or Conversation((Message(Role.SYSTEM, "author"),), ()))
    setup = build_config(DEFAULT_POLICY.overlaid({"solver.confirmation_k": 0}), {})
    return apply_decision(wp, evaluate_round(wp, setup.band, setup.budget), band=setup.band, policy=setup.policy)


async def test_author_hydrates_revision_caller_files_and_valid_schema_prompt(workpiece: Workpiece) -> None:
    assert workpiece.submission is not None
    task = workpiece.submission.task.model_copy(
        update={
            "resources": workpiece.submission.task.resources.model_copy(
                update={"worker": (inline_resource("workspace/notes", b"revision"),)}
            )
        }
    )
    submission = replace(workpiece.submission, task=task)
    saved = Conversation((Message(Role.USER, "Continue with feedback"),), ())
    harness = RecordingHarness(Submitted(submission, saved))
    hydration = WorkspaceHydration(
        (inline_resource("workspace/reference/static.txt", b"static"),),
        lambda entry, _p: (inline_resource("workspace/reference/id.txt", entry.proposal.header.id.encode()),),
    )
    ctx = Context(cache=MemoryCache())
    bundle = fake_resources(ctx)
    setup = replace(_config(harness), workspace=hydration)
    assert await author(ctx, replace(workpiece, submission=submission, session=saved), setup, bundle) == harness.result
    assert isinstance(bundle.envs, FakeEnvFactory)
    files = bundle.envs.created[0].files
    assert files[PurePosixPath("/workspace/notes")] == b"revision"
    assert files[PurePosixPath("/workspace/reference/static.txt")] == b"static"
    assert TaskSpec.model_validate_json(files[PurePosixPath("/workspace/task.json")]) == task
    assert CONTROLS.validate_json(files[PurePosixPath("/workspace/controls.json")]) == submission.controls
    assert files[PurePosixPath("/workspace/proposal.json")] == render(workpiece.proposal).encode()
    assert bundle.envs.created[0].closed

    fresh_harness = RecordingHarness(Stopped(StopReason.FINISHED, Conversation((), ())))
    setup2 = replace(_config(fresh_harness), policy=DEFAULT_POLICY.overlaid({"sandbox.memory_mb": 16384}))
    await author(ctx, workpiece, setup2, bundle)
    assert fresh_harness.session is not None
    system = fresh_harness.session.messages[0].content
    assert "memory limit: 16384 MiB" in system
    envs_json, task_envs_json, schemas = (json.loads(b.split("```", 1)[0]) for b in system.split("```json\n")[1:])
    Draft202012Validator(schemas["TaskSpec"]).validate(json.loads(workpiece.submission.task.model_dump_json()))
    Draft202012Validator(schemas["Control"]).validate(json.loads(CONTROL.dump_json(workpiece.submission.controls[0])))
    assert tuple(machine_backend(EnvironmentRequirements.model_validate(v)).value for v in envs_json) == (
        "gvisor",
        "shellsim",
    )
    assert all(EnvironmentRequirements.model_validate(v).capabilities == ("shell",) for v in task_envs_json)
    await ctx.drain()


async def test_validate_restart_joins_adversary_and_author_cleanup_warns(
    workpiece: Workpiece, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx = Context(cache=MemoryCache())
    bundle = fake_resources(ctx, restart_trial=1)
    harness = RecordingHarness(Stopped(StopReason.FINISHED, Conversation((), ())))
    started = asyncio.Event()

    async def blocked(*_a: object, **_kw: object) -> None:
        started.set()
        await asyncio.Event().wait()

    original = bundle.rollouts.engine.run_task

    async def solver(spec: TaskRolloutSpec, model: Model, *, run_id: str | None = None) -> GradedRollout:
        await started.wait()
        return await original(spec, model, run_id=run_id)

    monkeypatch.setattr(harness, "run", blocked)
    monkeypatch.setattr(bundle.rollouts.engine, "run_task", solver)
    with pytest.raises(ExceptionGroup) as error:
        await validate(ctx, workpiece, _adversary_config(harness), bundle)
    assert error.value.subgroup(Restart) is not None
    assert isinstance(bundle.envs, FakeEnvFactory) and bundle.envs.created[0].closed
    assert isinstance(bundle.rollouts.engine, FakeEngine) and len(bundle.rollouts.engine.run_ids) == 3

    notes: list[Note] = []

    async def record_note(record: Note) -> None:
        notes.append(record)

    ctx.observe(Note, record_note)
    env = await bundle.envs.create(EnvironmentRequirements())
    monkeypatch.setattr(env, "close", AsyncMock(side_effect=RuntimeError("machine_close failed")))
    monkeypatch.setattr(bundle.envs, "create", AsyncMock(return_value=env))
    with pytest.raises(Restart, match="primary"):
        await author(ctx, workpiece, _config(RecordingHarness(Restart("primary"))), bundle)
    await ctx.drain()
    assert len(notes) == 1 and "machine_close" in notes[0].msg


@pytest.mark.parametrize("reply,confirmed", [("9", False), ("12", True)])
async def test_validate_adversary_reports_are_graded_and_closed(
    workpiece: Workpiece, reply: str, confirmed: bool
) -> None:
    claim = AdversaryClaim("wrong answer accepted", Candidate(reply), _FALSE_ACCEPT)
    harness = RecordingHarness(Returned("report", AdversaryReport((claim,)), Conversation((), ())))
    setup = _adversary_config(harness)
    ctx = Context(cache=MemoryCache())
    adversary_client = FakeInference(())
    bundle = replace(fake_resources(ctx), role_inference={"adversary": adversary_client})
    evidence = (await validate(ctx, workpiece, setup, bundle)).result
    await ctx.drain()
    finding = evidence.adversary[0].findings[0]
    assert evidence.adversary[0].outcome is AdversaryOutcome.REPORTED and finding.met is confirmed
    assert harness.client is adversary_client
    assert isinstance(
        evaluate_round(replace(workpiece, evidence=(evidence,)), setup.band, setup.budget).decision,
        Modify if confirmed else Accept,
    )
    assert isinstance(bundle.envs, FakeEnvFactory) and bundle.envs.created[0].closed
    assert bundle.envs.requested[0].docker_image == GRADER_BASE_IMAGE


@pytest.mark.parametrize("failure_mode", ["output_limit", "grader_outage"])
async def test_inconclusive_claim_reproduction_keeps_sibling_and_cannot_accept(
    workpiece: Workpiece, failure_mode: str
) -> None:
    claims = tuple(AdversaryClaim(f"{r} earns credit", Candidate(r), _FALSE_ACCEPT) for r in ("13", "9"))
    setup = _adversary_config(RecordingHarness(Returned("report", AdversaryReport(claims), Conversation((), ()))))
    ctx = Context(cache=MemoryCache())
    bundle = fake_resources(ctx)

    async def faulted(event: GradeCandidate, grading: GradingResource) -> GradeResult:
        if event.candidate.reply == "13":
            if failure_mode == "output_limit":
                raise OutputBudgetExhausted("output budget exhausted")
            return GradeResult(Outcome.INFRA_ERROR, None, "grader machine lost", failure=GradingFailure.EXECUTION)
        return await grade(event, grading, notify=ctx.notify)

    ctx.handle(GradeCandidate, faulted, bundle.grading)
    evidence = (await validate(ctx, workpiece, setup, bundle)).result
    await ctx.drain()
    (adv,) = evidence.adversary
    assert adv.outcome is AdversaryOutcome.FAILED and adv.findings[0].grade is None and adv.findings[1].grade is not None
    restored = WORKPIECE.validate_json(WORKPIECE.dump_json(replace(workpiece, evidence=(evidence,))))
    assert isinstance(evaluate_round(restored, setup.band, setup.budget).decision, Incomplete)


@pytest.mark.parametrize("authored", [False, True])
async def test_validate_returns_lowering_failure_and_manifest_prompt(workpiece: Workpiece, authored: bool) -> None:
    assert workpiece.submission is not None
    task = workpiece.submission.task.model_copy(
        update=(
            {
                "resources": workpiece.submission.task.resources.model_copy(
                    update={"worker": (inline_resource("input.txt", b"input"),)}
                )
            }
            if authored
            else {"environment_requirements": requirements(image="example.org/task@sha256:" + "0" * 64)}
        )
    )
    wp = replace(workpiece, submission=replace(workpiece.submission, task=task))
    ctx = Context(cache=MemoryCache())
    setup = _config()
    bundle = fake_resources(ctx)
    result = (await validate(ctx, wp, setup, bundle)).result
    assert result.lowering_error is not None and not result.solver and not result.controls
    assert result.lowering_cause is (Cause.INVALID_TASK if authored else Cause.GRADER_INFRA)
    assert isinstance(
        evaluate_round(replace(wp, evidence=(result,)), setup.band, setup.budget).decision,
        Modify if authored else Incomplete,
    )

    if authored:
        payload = b"large-payload" * 50000
        big = workpiece.submission.task.model_copy(
            update={
                "resources": workpiece.submission.task.resources.model_copy(
                    update={"all": (inline_resource("workspace/input.bin", payload),)}
                )
            }
        )
        harness = RecordingHarness(Returned("report", AdversaryReport(()), Conversation((), ())))
        await adversary_result(
            ctx,
            replace(workpiece, submission=replace(workpiece.submission, task=big)),
            _adversary_config(harness),
            bundle,
            rollout_spec(big),
            "false_accept",
        )
        assert harness.session is not None and len(harness.session.messages[-1].content) < 10000
    await ctx.drain()


@pytest.mark.parametrize(
    "status,failure,cause",
    [
        (Outcome.INFRA_ERROR, GradingFailure.MISSING_REWARD, Cause.GRADER_MISSING_REWARD),
        (Outcome.GRADED, None, Cause.GRADER_INVALID_CHECKS),
        (Outcome.INFRA_ERROR, GradingFailure.GRADER_TIMEOUT, Cause.GRADER_TIMEOUT),
        (Outcome.UNAVAILABLE, None, Cause.NO_GRADE),
        (Outcome.INFRA_ERROR, None, Cause.GRADER_INFRA),
    ],
)
async def test_validate_observer_holds_grader_outage_but_preserves_authored_defect(
    workpiece: Workpiece, status: Outcome, failure: GradingFailure | None, cause: Cause
) -> None:
    setup = _config()
    ctx = Context(cache=MemoryCache())
    bundle = fake_resources(ctx)
    grader = GradingResource(
        FakeEngine(
            grade=GradeResult(
                status,
                1 if status is Outcome.GRADED else None,
                failure=failure,
                detail={"checks": {"total": True}} if cause is Cause.GRADER_INVALID_CHECKS else None,
            )
        ),
        "broken",
    )
    ctx.handle(GradeCandidate, partial(grade, notify=ctx.notify), grader)
    if cause is Cause.GRADER_INFRA:
        with pytest.raises(ExceptionGroup) as caught:
            await validate(ctx, workpiece, setup, bundle)
        assert caught.value.subgroup(Hold) is not None
    else:
        result = (await validate(ctx, workpiece, setup, bundle)).result
        assert all(c.cause is cause for c in result.controls)
        decision = evaluate_round(replace(workpiece, evidence=(result,)), setup.band, setup.budget).decision
        assert isinstance(decision, Retry if cause is Cause.NO_GRADE else Modify)
    await ctx.drain()


@pytest.mark.parametrize("solver", [False, True])
@pytest.mark.parametrize("failures", [1, 2])
async def test_output_budget_retry(workpiece: Workpiece, solver: bool, failures: int) -> None:
    ctx = Context(cache=MemoryCache())
    bundle = fake_resources(ctx)
    success = await FakeEngine().run_task(rollout_spec(arithmetic_task()), fixed_model)
    outcome = (
        GeneratedRollout(success.rollout, success.grade)
        if solver
        else Returned("report", AdversaryReport(()), Conversation((), ()))
    )
    if solver:
        run = AsyncMock(side_effect=[*[OutputBudgetExhausted("output budget exhausted")] * failures, outcome])
        ctx.handle(GenerateRollout, run)
        trial, _ = await solver_result(ctx, rollout_spec(arithmetic_task()), 0, 0)
        assert trial.cause is None
        assert trial.grade == (
            success.grade if failures == 1 else GradeResult(Outcome.SUBMISSION_FAILURE, 0.0, "output budget exhausted")
        )
    else:
        assert isinstance(outcome, Returned)
        exhausted = OutputBudgetExhausted("output budget exhausted")
        run = AsyncMock(side_effect=[*[exhausted] * failures, outcome])
        harness = RecordingHarness(outcome)
        harness.run = run
        setup = _adversary_config(harness)
        result = await adversary_result(ctx, workpiece, setup, bundle, rollout_spec(arithmetic_task()), "false_accept")
        assert result.outcome is (AdversaryOutcome.EXHAUSTED_OUTPUT if failures == 2 else AdversaryOutcome.REPORTED)
        assert isinstance(bundle.envs, FakeEnvFactory) and len(bundle.envs.created) == 2
    await ctx.drain()
    assert run.await_count == 2


@pytest.mark.parametrize(
    "solved,controls_met,revert", [(2, True, False), (3, True, False), (0, True, True), (3, False, True)]
)
def test_hardening_accepts_or_restores_baseline(
    workpiece: Workpiece, solved: int, controls_met: bool, revert: bool
) -> None:
    original = workpiece.submission
    assert original is not None
    pending = _decide(replace(workpiece, round=1, decisions=(Modify(("repair",)),), evidence=(_evidence(3),)))
    assert pending.round == 2 and pending.fallback == Fallback(original, BandOutcome.TOO_EASY, 0)
    assert isinstance(pending.decisions[-1], Modify)
    updated = replace(original, task=original.task.model_copy(update={"labels": {"revision": "harder"}}))
    final = WORKPIECE.validate_json(
        WORKPIECE.dump_json(
            _decide(replace(pending, submission=updated, evidence=(_evidence(solved, controls_met=controls_met),)))
        )
    )
    assert final.terminal is Terminal.ACCEPTED and final.submission == (original if revert else updated)
    assert isinstance(final.decisions[-1], Accept) and final.decisions[-1].restore == (
        original.digest if revert else None
    )
    assert final.accepted_with is (None if solved == 2 else BandOutcome.TOO_EASY)


def test_review_budget_generation_limit_and_grader_failure_classification(workpiece: Workpiece) -> None:
    exhausted = _decide(replace(workpiece, round=2, evidence=(_evidence(3),)))
    assert exhausted.terminal is Terminal.ACCEPTED and exhausted.accepted_with is BandOutcome.TOO_EASY
    retry = _decide(
        replace(
            workpiece,
            evidence=(replace(_evidence(3, controls_met=False), solver=(TrialResult(0, None, Cause.AGENT_TIMEOUT),)),),
        )
    )
    assert isinstance(retry.decisions[-1], Retry) and retry.terminal is None

    gen_limited = replace(_evidence(), solver=(TrialResult(0, None, Cause.GENERATION_LIMIT), _evidence().solver[0]))
    band = BandRules(0.5, 0.5, frozenset({BandOutcome.IN_BAND}))
    assert isinstance(evaluate_round(replace(workpiece, evidence=(gen_limited,)), band, Budget(2, 2)).decision, Accept)

    for failure, cause in (
        (GradingFailure.GRADER_EXIT, Cause.GRADER_EXECUTION),
        (GradingFailure.GRADER_TIMEOUT, Cause.GRADER_TIMEOUT),
        (GradingFailure.EXECUTION, Cause.GRADER_INFRA),
        (GradingFailure.TIMEOUT, Cause.GRADER_INFRA),
    ):
        grade_res = GradeResult(
            Outcome.INFRA_ERROR, None, "grader failed", failure=failure, diagnostics={"stderr": "OverflowError"}
        )
        assert grade_cause(grade_res) is cause
        resolved = Resolved(GradeCandidate(rollout_spec(arithmetic_task()), Candidate("12")), (), grade_res, False)
        assert replayable_grade(resolved) is (cause is not Cause.GRADER_INFRA)
        if cause is not Cause.GRADER_INFRA:
            finding = AdversaryFinding("Huge int", Candidate("999"), _FALSE_ACCEPT, grade_res, False, cause)
            ev = replace(_evidence(), adversary=(AdversaryResult("adv", AdversaryOutcome.REPORTED, (finding,)),))
            revised = _decide(replace(workpiece, evidence=(ev,)))
            assert (
                revised.round == 1
                and revised.session is not None
                and "OverflowError" in revised.session.messages[-1].content
            )


@pytest.mark.parametrize("kind", [Hold, Restart])
async def test_adversary_interruptions_window_exhaustion_and_preemption(
    workpiece: Workpiece, kind: type[Hold] | type[Restart]
) -> None:
    assert workpiece.submission is not None
    setup = _adversary_config(RecordingHarness(ExceptionGroup("observer", [kind("unavailable")])))
    ctx = Context(cache=MemoryCache())
    bundle = fake_resources(ctx)
    if kind is Restart:
        with pytest.raises(ExceptionGroup) as caught:
            await validate(ctx, workpiece, setup, bundle)
        assert caught.value.subgroup(Restart) is not None
    else:
        result = (await validate(ctx, workpiece, setup, bundle)).result
        assert result.adversary == (
            AdversaryResult("false_accept", AdversaryOutcome.FAILED, (), ("Hold: unavailable",)),
        )
        assert isinstance(
            evaluate_round(replace(workpiece, evidence=(result,)), setup.band, setup.budget).decision, Incomplete
        )
    await ctx.drain()
    assert isinstance(bundle.envs, FakeEnvFactory) and bundle.envs.created[0].closed

    ctx2 = Context(cache=MemoryCache())
    exhaust = AgenticHarness(32, sampling(DEFAULT_POLICY), "report", 20000)
    setup2 = replace(_config(), adversary=HarnessRole("adversary", exhaust, {}))
    bundle2 = replace(fake_resources(ctx2), role_inference={"adversary": FakeInference((ContextExceeded("window"),))})
    adv = await adversary_result(ctx2, workpiece, setup2, bundle2, rollout_spec(arithmetic_task()), "false_accept")
    assert adv.outcome is AdversaryOutcome.EXHAUSTED_CONTEXT
    current = replace(_evidence(), task_digest=workpiece.submission.digest, adversary=(adv,))
    decision = (await review(ctx2, replace(workpiece, evidence=(current,)), setup2, bundle2)).decision
    assert isinstance(decision, Accept) and any("false_accept:" in r for r in decision.reasons)

    async def preempted(_event: GradeCandidate) -> GradeResult:
        raise Restart("verifier preempted")

    ctx2.handle(GradeCandidate, preempted)
    control = workpiece.submission.controls[0]
    spec = rollout_spec(workpiece.submission.task)
    with pytest.raises(Restart, match="verifier preempted"):
        await control_result(ctx2, spec, 0, control)
    with pytest.raises(Restart, match="verifier preempted"):
        await claim_result(ctx2, spec, AdversaryClaim("wrong", control.candidate, _FALSE_ACCEPT))
    await ctx2.drain()
