# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for solver waves, split Generate/Grade effects, typed outcomes, and strict band rules."""

import asyncio
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import override

import pytest
from rolloutengine.models import (
    LENGTH_STOP_REASON,
    GenerationLimitReached,
    GradedRollout,
    Model,
    ModelRequest,
    ModelTurn,
    Rollout,
    RolloutInterrupted,
    RolloutOperation,
    TaskRolloutSpec,
)
from rolloutengine.test_support import arithmetic_task, rollout_spec
from taskcompendium.grading_result import GradeResult, Outcome
from taskcompendium.models import DecisionModelGrader

from taskforge.coordinator import apply_decision
from taskforge.effects.cache import CacheKey, MemoryCache, ObjectEffectCache
from taskforge.effects.context import Context
from taskforge.effects.events import Note, cache_digest, event_digest
from taskforge.effects.issues import DecisionModelUnavailable, Hold
from taskforge.llm.client import GenerationTimedOut, ModelRequestRejected
from taskforge.models import (
    CAUSE_META,
    Abandon,
    Accept,
    BandOutcome,
    BandRules,
    Budget,
    Cause,
    ControlResult,
    Conversation,
    Decided,
    Fallback,
    Incomplete,
    Message,
    Modify,
    Placement,
    Role,
    Terminal,
    TrialOutcome,
    TrialResult,
    ValidationResult,
)
from taskforge.policy import DEFAULT_POLICY
from taskforge.resources.rollouts import (
    Engine,
    GenerateRollout,
    GradedTrial,
    GradeRollout,
    HeldSlot,
    LimitedTrial,
    RolloutResource,
    SlotOutcome,
    run_generate,
    run_grade,
)
from taskforge.stages.classify import replayable_grade
from taskforge.stages.rules import author_stopped, evaluate_round
from taskforge.stages.validate import _run_solver_wave, solver_result
from taskforge.test_support import FakeEngine, fixed_model, sample_workpiece


def _install_rollouts(ctx: Context, resource: RolloutResource) -> None:
    ctx.handle(GenerateRollout, partial(run_generate, notify=ctx.notify), resource)
    ctx.handle(GradeRollout, partial(run_grade, notify=ctx.notify), resource)


def _evidence(trials: tuple[TrialResult, ...], *, controls_met: bool = True) -> ValidationResult:
    return ValidationResult("task", trials, (ControlResult(0, GradeResult(Outcome.GRADED, 1.0), controls_met),), ())


async def test_solver_wave_slot_numbering_concurrency_resume_and_heartbeat() -> None:
    active = peak = 0
    started = asyncio.Event()
    release = asyncio.Event()
    calls: list[str] = []

    class _BoundedEngine(Engine):
        @override
        async def run_task(self, spec: TaskRolloutSpec, model: Model, *, run_id: str | None = None) -> GradedRollout:
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            assert run_id is not None
            calls.append(run_id)
            if len(calls) == 2:
                started.set()
            await release.wait()
            active -= 1
            trial = int(run_id.split(":")[-2])
            return GradedRollout(Rollout(run_id, (), "stop"), GradeResult(Outcome.GRADED, float(trial % 2 == 0)))

    notes: list[str] = []
    now = 10.0
    ticks = 0

    async def record_note(note: Note) -> None:
        notes.append(note.msg)

    async def fake_sleep(delay: float) -> None:
        nonlocal now, ticks
        ticks += 1
        if ticks == 1:
            await started.wait()
            now += delay
            return
        release.set()
        await asyncio.Event().wait()

    spec = rollout_spec(arithmetic_task())
    cache = MemoryCache()
    ctx = Context(cache=cache)
    ctx.observe(Note, record_note)
    _install_rollouts(ctx, RolloutResource(_BoundedEngine(), fixed_model, "cfg"))
    first_pairs = await _run_solver_wave(
        ctx, spec, "validate", 0, (0, 1, 2), 4, concurrency=2, heartbeat=5.0, sleep=fake_sleep, clock=lambda: now
    )
    first = tuple(t for t, _ in first_pairs)
    await ctx.drain()

    assert [t.trial for t in first] == [3, 4, 5, 6] and peak == 2 and len(calls) == 4
    assert all(isinstance(t.rollout_key, str) and len(t.rollout_key) == 64 for t in first)
    assert any("Solver validate attempt 0: 2 running" in msg for msg in notes)

    replay = Context(cache=cache)
    _install_rollouts(replay, RolloutResource(FakeEngine(()), fixed_model, "cfg"))
    resumed_pairs = await _run_solver_wave(replay, spec, "validate", 0, (0, 1, 2), 4, concurrency=4, heartbeat=60.0)
    await replay.drain()
    assert tuple(t for t, _ in resumed_pairs) == first


async def test_split_generate_and_grade_caches_generation_across_deferred_clef_outage() -> None:
    grader = DecisionModelGrader(deliverable="Six plus six.", rubric="Sum as number.", reference="12", cut=3.0)
    spec = rollout_spec(arithmetic_task(grader=grader))
    engine = FakeEngine((GradedRollout(Rollout("r0", (), "stop"), GradeResult(Outcome.UNAVAILABLE, None, "deferred")),))

    async def down_grader(_spec: TaskRolloutSpec, _rollout: Rollout) -> GradeResult:
        raise DecisionModelUnavailable("clef unreachable")

    cache = MemoryCache()
    ctx = Context(cache=cache)
    _install_rollouts(ctx, RolloutResource(engine, fixed_model, "clef-cfg", grader=down_grader))

    with pytest.raises(DecisionModelUnavailable):
        await solver_result(ctx, spec, 0, 0)
    await ctx.drain()
    assert len(engine.run_ids) == 1

    graded_calls = 0

    async def clef_grader(_spec: TaskRolloutSpec, _rollout: Rollout) -> GradeResult:
        nonlocal graded_calls
        graded_calls += 1
        return GradeResult(Outcome.GRADED, 1.0, "clef ok")

    replay = Context(cache=cache)
    _install_rollouts(replay, RolloutResource(FakeEngine(()), fixed_model, "clef-cfg", grader=clef_grader))
    trial, _ = await solver_result(replay, spec, 0, 0)
    await replay.drain()
    assert graded_calls == 1 and trial.grade == GradeResult(Outcome.GRADED, 1.0, "clef ok")
    assert trial.rollout_key == event_digest(GenerateRollout(spec, 0, 0))


async def test_slot_local_hold_settles_siblings_and_enforces_max_missing() -> None:
    spec = rollout_spec(arithmetic_task())
    rejected = RolloutInterrupted(Rollout("r0", (), "interrupted"), RolloutOperation.MODEL)
    rejected.__cause__ = ModelRequestRejected(400, "content policy", ())
    restarted = RolloutInterrupted(Rollout("r2", (), "interrupted"), RolloutOperation.MODEL)
    engine = FakeEngine(
        (
            rejected,
            GradedRollout(Rollout("r1", (), "stop"), GradeResult(Outcome.GRADED, 1.0)),
            GradedRollout(Rollout("r2", (), "stop"), GradeResult(Outcome.GRADED, 0.0)),
        )
    )
    ctx = Context(cache=MemoryCache())
    _install_rollouts(ctx, RolloutResource(engine, fixed_model, "hold-cfg"))
    trials = tuple(
        t
        for t, _ in await _run_solver_wave(ctx, spec, "validate", 0, (), 3, concurrency=1, heartbeat=60.0, max_missing=1)
    )
    await ctx.drain()

    assert trials[0].cause is Cause.HELD and trials[0].outcome is TrialOutcome.UNSCORED
    assert [t.outcome for t in trials[1:]] == [TrialOutcome.GRADED, TrialOutcome.GRADED]
    wp = replace(sample_workpiece(), evidence=(_evidence(trials),))
    strict = BandRules(0.2, 0.8, frozenset({BandOutcome.IN_BAND}))
    assert isinstance(evaluate_round(wp, strict, Budget(1, 2, max_missing_trials=1)).decision, Accept)
    assert isinstance(evaluate_round(wp, strict, Budget(1, 2, max_missing_trials=0)).decision, Incomplete)

    ctx2 = Context(cache=MemoryCache())
    _install_rollouts(ctx2, RolloutResource(FakeEngine((rejected, restarted)), fixed_model, "hold-cfg"))
    with pytest.raises(Hold, match="content policy"):
        await _run_solver_wave(ctx2, spec, "validate", 0, (), 2, concurrency=1, heartbeat=60.0, max_missing=0)
    await ctx2.drain()

    # Slot-local HeldSlot is not cached, so resuming re-runs the held slot while healthy sibling slots stay cached.
    reopen_cache = MemoryCache()
    c1 = Context(cache=reopen_cache, cacheable=replayable_grade)
    _install_rollouts(
        c1,
        RolloutResource(
            FakeEngine((rejected, GradedRollout(Rollout("r1", (), "stop"), GradeResult(Outcome.GRADED, 1.0)))),
            fixed_model,
            "hold-cfg",
        ),
    )
    first_wave = tuple(
        t
        for t, _ in await _run_solver_wave(c1, spec, "validate", 0, (), 2, concurrency=1, heartbeat=60.0, max_missing=1)
    )
    await c1.drain()
    assert first_wave[0].cause is Cause.HELD and first_wave[1].outcome is TrialOutcome.GRADED
    retry_engine = FakeEngine((GradedRollout(Rollout("r0-fixed", (), "stop"), GradeResult(Outcome.GRADED, 0.0)),))
    c2 = Context(cache=reopen_cache, cacheable=replayable_grade)
    _install_rollouts(c2, RolloutResource(retry_engine, fixed_model, "hold-cfg"))
    resumed_wave = tuple(
        t
        for t, _ in await _run_solver_wave(c2, spec, "validate", 0, (), 2, concurrency=1, heartbeat=60.0, max_missing=0)
    )
    await c2.drain()
    assert [t.outcome for t in resumed_wave] == [TrialOutcome.GRADED, TrialOutcome.GRADED]
    assert len(retry_engine.run_ids) == 1


async def test_generation_and_time_limit_outcomes_preserve_stop_reason_and_cache_round_trip(tmp_path: Path) -> None:
    spec = rollout_spec(arithmetic_task())
    turn = 0

    async def scripted_model(request: ModelRequest) -> ModelTurn:
        nonlocal turn
        current = turn
        turn += 1
        if current == 0:
            raise GenerationLimitReached(()) from GenerationTimedOut("deadline")
        if current == 1:
            raise GenerationLimitReached(())
        return await fixed_model(request)

    class _LimitEngine(Engine):
        @override
        async def run_task(self, spec: TaskRolloutSpec, model: Model, *, run_id: str | None = None) -> GradedRollout:
            try:
                await model(ModelRequest((), {}))
            except GenerationLimitReached:
                return GradedRollout(Rollout(run_id or "lim", (), LENGTH_STOP_REASON), GradeResult(Outcome.GRADED, 0.0))
            return GradedRollout(Rollout(run_id or "ok", (), "stop"), GradeResult(Outcome.GRADED, 1.0))

    ctx = Context(cache=MemoryCache())
    _install_rollouts(ctx, RolloutResource(_LimitEngine(), scripted_model, "lim-cfg"))
    wave = await _run_solver_wave(ctx, spec, "validate", 0, (), 3, concurrency=1, heartbeat=60.0)
    trials = tuple(t for t, _ in wave)
    rollouts = [r for _, r in wave]
    await ctx.drain()

    assert [t.outcome for t in trials] == [TrialOutcome.TIME_LIMIT, TrialOutcome.GENERATION_LIMIT, TrialOutcome.GRADED]
    assert rollouts[0] is not None and rollouts[0].stop_reason == LENGTH_STOP_REASON
    assert rollouts[1] is not None and rollouts[1].stop_reason == LENGTH_STOP_REASON
    wp = replace(sample_workpiece(), evidence=(_evidence(trials),))
    strict = BandRules(0.2, 0.8, frozenset({BandOutcome.IN_BAND}))
    assert isinstance(evaluate_round(wp, strict, Budget(1, 2)).decision, Accept)

    sample_outcomes: tuple[SlotOutcome, ...] = (
        GradedTrial(Rollout("g", (), "stop"), GradeResult(Outcome.GRADED, 1.0)),
        LimitedTrial(Rollout("l", (), LENGTH_STOP_REASON), Cause.TIME_LIMIT),
        HeldSlot(Rollout("h", (), "interrupted"), "rejected"),
    )
    store = ObjectEffectCache(str(tmp_path))
    for i, value in enumerate(sample_outcomes):
        request = GradeRollout(spec, i, 0, f"k{i}", f"g{i}")
        key = CacheKey(request.kind, cache_digest(request, ()))
        await store.put(key, value, GradeRollout.result_type)
        assert await ObjectEffectCache(str(tmp_path)).get(key, GradeRollout.result_type) == value

    # An uncached UNAVAILABLE GenerateRollout must never replay a stale LimitedTrial on regeneration.
    gen_cache = MemoryCache()
    stale_ctx = Context(cache=gen_cache, cacheable=replayable_grade)
    stale_out = GradedRollout(Rollout("lim", (), LENGTH_STOP_REASON), GradeResult(Outcome.UNAVAILABLE, None, "down"))
    _install_rollouts(stale_ctx, RolloutResource(FakeEngine((stale_out,)), fixed_model, "regen-cfg"))
    first_try, _ = await solver_result(stale_ctx, spec, 0, 0)
    await stale_ctx.drain()
    assert first_try.outcome is TrialOutcome.GENERATION_LIMIT

    fresh_ctx = Context(cache=gen_cache, cacheable=replayable_grade)
    fresh_out = GradedRollout(Rollout("ok", (), "stop"), GradeResult(Outcome.GRADED, 1.0))
    _install_rollouts(fresh_ctx, RolloutResource(FakeEngine((fresh_out,)), fixed_model, "regen-cfg"))
    second_try, _ = await solver_result(fresh_ctx, spec, 0, 0)
    await fresh_ctx.drain()
    assert second_try.outcome is TrialOutcome.GRADED and second_try.grade == GradeResult(Outcome.GRADED, 1.0)


def test_strict_band_rules_refuse_too_easy_and_fallback_transitions() -> None:
    assert set(CAUSE_META) == set(Cause)
    wp = replace(sample_workpiece(), session=Conversation((Message(Role.SYSTEM, "author"),), ()))
    assert wp.submission is not None
    too_easy = _evidence(tuple(TrialResult(i, GradeResult(Outcome.GRADED, 1.0)) for i in range(3)))
    too_hard = _evidence(tuple(TrialResult(i, GradeResult(Outcome.GRADED, 0.0)) for i in range(3)))
    no_confirm = DEFAULT_POLICY.overlaid({"solver.confirmation_k": 0})
    strict = BandRules(0.2, 0.8, frozenset({BandOutcome.IN_BAND}))

    first = evaluate_round(replace(wp, evidence=(too_easy,)), strict, Budget(1, 2))
    assert isinstance(first.decision, Modify) and first.decision.placement == Placement(3, 3, BandOutcome.TOO_EASY)
    assert first.fallback is None
    assert isinstance(evaluate_round(replace(wp, round=1, evidence=(too_easy,)), strict, Budget(1, 2)).decision, Abandon)

    stale = replace(
        wp,
        fallback=Fallback(wp.submission, BandOutcome.TOO_EASY, 0),
        evidence=(_evidence((TrialResult(0, GradeResult(Outcome.GRADED, 1.0)),), controls_met=False),),
    )
    assert isinstance(evaluate_round(replace(stale, round=1), strict, Budget(1, 2)).decision, Abandon)
    assert isinstance(author_stopped(stale, "stopped", strict).decision, Abandon)
    with pytest.raises(ValueError, match=r"violates band\.accepted"):
        apply_decision(wp, Decided(Accept(BandOutcome.TOO_EASY, ("bad",))), band=strict, policy=no_confirm)

    permissive = BandRules(0.2, 0.8, frozenset({BandOutcome.IN_BAND, BandOutcome.TOO_EASY}))
    saved = apply_decision(
        wp,
        evaluate_round(replace(wp, evidence=(too_easy,)), permissive, Budget(2, 2)),
        band=permissive,
        policy=DEFAULT_POLICY,
    )
    assert saved.fallback == Fallback(wp.submission, BandOutcome.TOO_EASY, 0)
    reverted = apply_decision(
        replace(saved, evidence=(too_easy, too_hard)),
        evaluate_round(replace(saved, evidence=(too_easy, too_hard)), permissive, Budget(2, 2)),
        band=permissive,
        policy=no_confirm,
    )
    assert reverted.terminal is Terminal.ACCEPTED and reverted.accepted_with is BandOutcome.TOO_EASY
    assert isinstance(reverted.decisions[-1], Accept) and reverted.decisions[-1].restore == wp.submission.digest
    restored = apply_decision(saved, author_stopped(saved, "done", permissive), band=permissive, policy=no_confirm)
    assert restored.terminal is Terminal.ACCEPTED and restored.submission == wp.submission
