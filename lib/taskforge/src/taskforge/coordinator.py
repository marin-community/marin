# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Run one workpiece through the single-arm stage pipeline; resume by replay."""

import logging
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import replace
from functools import partial

from taskforge.config import TaskforgeConfig, Transitions, transition
from taskforge.content_hash import digest
from taskforge.effects.context import Context
from taskforge.effects.events import Note, StageCompleted
from taskforge.effects.issues import Hold, Restart, Transient, exception_reasons
from taskforge.effects.log import EventLog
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
from taskforge.stages.rules import review
from taskforge.stages.validate import validate

logger = logging.getLogger(__name__)

type StageFn = Callable[[Context, Workpiece, TaskforgeConfig, Resources], Awaitable[Exit]]

STAGES: Mapping[Stage, StageFn] = {
    Stage.AUTHOR: author,
    Stage.VALIDATE: validate,
    Stage.REVIEW: review,
}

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


# ---------------------------------------------------------------------------
# Coordinator loop
# ---------------------------------------------------------------------------


async def run_workpiece(
    proposal: TaskProposal,
    config: TaskforgeConfig,
    resources: Resources,
    log: EventLog,
    *,
    install: Callable[[Context, Resources], None],
) -> Workpiece:
    """Run ``proposal`` through ``config.transitions`` until a terminal state or hold."""
    ctx = Context(log=log)
    wp = Workpiece(proposal)
    stage = config.initial_stage
    config_digest = digest(config.policy)
    interrupted = False
    stage_attempts: dict[tuple[Stage, int], int] = {}
    try:
        async with ctx.scope("workpiece"):
            install(ctx, resources)
            while wp.terminal is None:
                key = (stage, wp.round)
                attempt = stage_attempts.get(key, 1)
                replay = False
                result: Exit | None = None
                try:
                    result = await STAGES[stage](ctx, wp, config, resources)
                except* (Restart, Transient) as error:
                    cause = f"Stage {stage} round {wp.round} attempt {attempt} of {STAGE_REPLAY_ATTEMPTS}: " + (
                        "; ".join(exception_reasons(error))
                    )
                    logger.warning("%s", cause)
                    await ctx.emit(Note(cause))
                    if attempt >= STAGE_REPLAY_ATTEMPTS:
                        raise
                    stage_attempts[key] = attempt + 1
                    replay = True
                if replay:
                    continue
                assert result is not None
                stage_attempts.pop(key, None)
                edge = config.transitions.get((stage, type(result)))
                if edge is None:
                    raise ValueError(f"No transition for {stage}/{type(result).__name__}")
                target, adapt = edge
                previous_round = wp.round
                wp = adapt(wp, result)
                if wp.round != previous_round:
                    await resources.close_round()
                await ctx.emit(StageCompleted(stage, config_digest, type(result).__name__, wp.round, wp.terminal))
                following = target(wp) if callable(target) else target
                if following is None and wp.terminal is None:
                    raise ValueError("Transition stopped without a terminal workpiece")
                if following is not None:
                    stage = following
    except* (Hold, Restart, Transient) as error:
        interrupted = True
        wp = replace(wp, terminal=Terminal.HELD, decisions=(*wp.decisions, Incomplete(exception_reasons(error))))
    finally:
        try:
            await ctx.drain()
        finally:
            await resources.close_round()
    if interrupted:
        await log.record(StageCompleted(stage, config_digest, "Held", wp.round, Terminal.HELD))
    return wp
