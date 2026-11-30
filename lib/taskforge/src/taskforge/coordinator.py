# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Run one workpiece through the single-arm stage pipeline using fingerprinted RunStage effects."""

import logging
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import replace
from functools import partial
from types import MappingProxyType

from taskforge.config import TaskforgeConfig, Transitions, transition
from taskforge.content_hash import digest
from taskforge.effects.cache import EffectCache, TraceSink
from taskforge.effects.context import Context
from taskforge.effects.events import Fingerprint, Note, ReplayPolicy, Resolved, RunStage
from taskforge.effects.issues import Hold, Restart, Transient, exception_reasons
from taskforge.harness.protocol import Stopped, Submitted
from taskforge.models import (
    Abandon,
    Accept,
    BandOutcome,
    Budget,
    Conversation,
    Decided,
    Exit,
    Incomplete,
    Message,
    Modify,
    Reject,
    Retry,
    Role,
    Stage,
    Terminal,
    Validated,
    Workpiece,
)
from taskforge.policy import Policy
from taskforge.proposal import TaskProposal
from taskforge.resources.runtime import Resources
from taskforge.stages.author import author
from taskforge.stages.classify import replayable_grade
from taskforge.stages.rules import review
from taskforge.stages.validate import validate

logger = logging.getLogger(__name__)

type StageFn = Callable[[Context, Workpiece, TaskforgeConfig, Resources], Awaitable[Exit]]
type StageHook = Callable[[Workpiece, Stage | None], Awaitable[None]]

STAGES: Mapping[Stage, StageFn] = MappingProxyType(
    {
        Stage.AUTHOR: author,
        Stage.VALIDATE: validate,
        Stage.REVIEW: review,
    }
)

STAGE_VERSION = "v2"
STAGE_REPLAY_ATTEMPTS = 3
"""Bound consecutive interrupted reconstructions of one stage visit; effect executors own retries."""


# ---------------------------------------------------------------------------
# Single-arm state transitions
# ---------------------------------------------------------------------------


def _submitted(wp: Workpiece, result: Submitted) -> Workpiece:
    return replace(wp, submission=result.submission, session=result.session)


def _validated(wp: Workpiece, result: Validated) -> Workpiece:
    return replace(wp, evidence=(*wp.evidence, result.result))


def _stopped(wp: Workpiece, result: Stopped) -> Workpiece:
    decision = Abandon((f"author stopped: {result.summary}",))
    return replace(wp, session=result.session, terminal=Terminal.ABANDONED, decisions=(*wp.decisions, decision))


def decided(wp: Workpiece, result: Decided, *, budget: Budget, policy: Policy) -> Workpiece:
    """Apply a review decision to ``wp``, enforcing modification budgets and revision prompts."""
    decision = result.decision
    if isinstance(decision, Modify) and wp.round >= budget.max_modify_rounds:
        decision = Abandon((f"budget.max_modify_rounds exhausted after {wp.round} modify rounds", *decision.findings))
    wp = replace(wp, decisions=(*wp.decisions, decision))
    match decision:
        case Accept():
            if decision.revert and wp.too_easy_baseline is None:
                raise ValueError("Cannot revert hardening without the too-easy baseline")
            return replace(
                wp,
                terminal=Terminal.ACCEPTED,
                submission=wp.too_easy_baseline if decision.revert else wp.submission,
                accepted_with=BandOutcome.TOO_EASY if decision.band is BandOutcome.TOO_EASY else None,
            )
        case Reject():
            return replace(wp, terminal=Terminal.REJECTED)
        case Abandon():
            return replace(wp, terminal=Terminal.ABANDONED)
        case Modify(findings):
            previous = wp.session
            if previous is None:
                raise ValueError("Cannot revise without an author session")
            system = tuple(message for message in previous.messages if message.role == Role.SYSTEM)
            prompt = policy.prompt("author.revision").render(kind="review", detail="\n".join(findings))
            return replace(
                wp,
                round=wp.round + 1,
                session=Conversation((*system, Message(Role.USER, prompt)), previous.tool_schemas),
                too_easy_baseline=(
                    wp.submission if decision.placement is BandOutcome.TOO_EASY else wp.too_easy_baseline
                ),
            )
        case Retry():
            return wp
        case Incomplete():
            return replace(wp, terminal=Terminal.HELD)


def _after_review(wp: Workpiece) -> Stage | None:
    if wp.terminal is not None:
        return None
    return Stage.VALIDATE if isinstance(wp.decisions[-1], Retry) else Stage.AUTHOR


def transitions(budget: Budget, policy: Policy) -> Transitions:
    """Build the default single-arm stage transition table."""
    return dict(
        (
            transition(Stage.AUTHOR, Submitted, Stage.VALIDATE, _submitted),
            transition(Stage.AUTHOR, Stopped, None, _stopped),
            transition(Stage.VALIDATE, Validated, Stage.REVIEW, _validated),
            transition(Stage.REVIEW, Decided, _after_review, partial(decided, budget=budget, policy=policy)),
        )
    )


def advance(wp: Workpiece, stage: Stage, result: Exit, config: TaskforgeConfig) -> tuple[Workpiece, Stage | None]:
    """Apply ``result`` from ``stage`` to ``wp`` and return ``(next_workpiece, next_stage)``."""
    edge = config.transitions.get((stage, type(result)))
    if edge is None:
        raise ValueError(f"No transition for {stage}/{type(result).__name__}")
    target, adapt = edge
    updated = adapt(wp, result)
    following = target(updated) if callable(target) else target
    if following is None and updated.terminal is None:
        raise ValueError("Transition stopped without a terminal workpiece")
    return updated, None if updated.terminal is not None else following


# ---------------------------------------------------------------------------
# Per-stage handler fingerprinting and coordinator loop
# ---------------------------------------------------------------------------


def _prompt_digests(policy: Policy, prefix: str) -> tuple[tuple[str, str], ...]:
    return tuple(sorted((key, prompt.sha256) for key, prompt in policy.prompts.items() if key.startswith(prefix)))


def stage_fingerprint(stage: Stage, config: TaskforgeConfig, resources: Resources) -> Fingerprint:
    """Fingerprint ``stage`` from its policy slice, prompt digests, and child resource fingerprints."""
    policy = config.policy
    cfg = policy.settings
    if stage is Stage.AUTHOR:
        policy_slice: object = (
            cfg.author,
            cfg.tools,
            cfg.sandbox,
            cfg.sampling,
            cfg.provider,
            cfg.solver.command_timeout,
            cfg.solver.tool_timeout,
            cfg.judge.model,
            cfg.decision_model.model,
            config.workspace.static,
        )
        prompts = _prompt_digests(policy, "author.")
        child_fps: tuple[Fingerprint, ...] = (
            resources.inference_for("author").fingerprint(),
            resources.web.fingerprint(),
            resources.grading.fingerprint(),
            resources.clock.fingerprint(),
        )
    elif stage is Stage.VALIDATE:
        policy_slice = (
            cfg.solver,
            cfg.adversary,
            cfg.sandbox,
            cfg.tools,
            cfg.sampling,
            cfg.provider,
            cfg.judge,
            cfg.decision_model,
            cfg.author.workdir,
        )
        prompts = _prompt_digests(policy, "adversary.")
        judge = resources.role_inference.get("judge")
        child_fps = (
            resources.rollouts.fingerprint(),
            resources.grading.fingerprint(),
            resources.inference_for("adversary").fingerprint(),
            *((judge.fingerprint(),) if judge is not None else ()),
            resources.web.fingerprint(),
            resources.clock.fingerprint(),
        )
    else:
        policy_slice = (config.band, config.budget, cfg.band, cfg.budget)
        prompts = ()
        child_fps = ()
    return Fingerprint(
        f"stage:{stage.value}", digest((STAGE_VERSION, policy_slice, prompts, child_fps)), ReplayPolicy.CACHE
    )


def _cacheable_effect(event: Resolved[object]) -> bool:
    """Keep transient/infra grade failures and Incomplete review exits out of EffectCache."""
    if isinstance(event.request, RunStage) and isinstance(event.value, Decided):
        if isinstance(event.value.decision, Incomplete):
            return False
    return replayable_grade(event)


async def run_workpiece(
    proposal: TaskProposal,
    config: TaskforgeConfig,
    resources: Resources,
    *,
    cache: EffectCache | None = None,
    trace: TraceSink | None = None,
    install: Callable[[Context, Resources], None],
    on_stage: StageHook | None = None,
    resume_held: bool = False,
) -> Workpiece:
    """Run ``proposal`` through ``config.transitions`` via fingerprinted ``RunStage`` effects."""
    ctx = Context(cache=cache, trace=trace, cacheable=_cacheable_effect)
    wp = Workpiece(proposal)
    stage: Stage | None = config.initial_stage

    async def execute_stage(event: RunStage) -> Exit:
        for attempt in range(1, STAGE_REPLAY_ATTEMPTS + 1):
            try:
                return await STAGES[event.stage](ctx, event.workpiece, config, resources)
            except* (Restart, Transient) as error:
                cause = (
                    f"Stage {event.stage} round {event.workpiece.round} attempt {attempt} of {STAGE_REPLAY_ATTEMPTS}: "
                    + "; ".join(exception_reasons(error))
                )
                logger.warning("%s", cause)
                ctx.notify(Note(cause))
                if attempt >= STAGE_REPLAY_ATTEMPTS:
                    raise
        raise AssertionError("unreachable")

    last_validate: RunStage | None = None
    try:
        async with ctx.scope("workpiece"):
            install(ctx, resources)
            ctx.handle(
                RunStage,
                execute_stage,
                fingerprint=lambda event: stage_fingerprint(event.stage, config, resources),
            )
            while stage is not None:
                request = RunStage(stage, wp)
                if stage is Stage.VALIDATE:
                    last_validate = request
                    if resume_held:
                        cached_exit = await ctx.cached_value(request)
                        if isinstance(cached_exit, Validated):
                            probe = replace(wp, evidence=(*wp.evidence, cached_exit.result))
                            outcome = config.review(probe, config.band, config.budget)
                            decision = outcome.decision if isinstance(outcome, Decided) else outcome
                            if isinstance(decision, Incomplete):
                                await ctx.invalidate(request)
                result = await ctx.emit(request)
                previous_round = wp.round
                wp, next_stage = advance(wp, stage, result, config)
                if isinstance(result, Decided) and isinstance(result.decision, Incomplete) and last_validate is not None:
                    await ctx.invalidate(last_validate)
                if wp.round != previous_round:
                    await resources.close_round()
                stage = next_stage
                if on_stage is not None:
                    await on_stage(wp, stage)
    except* (Hold, Restart, Transient) as error:
        wp = replace(wp, terminal=Terminal.HELD, decisions=(*wp.decisions, Incomplete(exception_reasons(error))))
    finally:
        try:
            await ctx.drain()
        finally:
            await resources.close_round()
    return wp
