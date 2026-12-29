# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Run one workpiece through its configured transition table; resume by replay."""

import logging
from collections.abc import Callable

from taskforge.config import TaskforgeConfig
from taskforge.effects.context import Context
from taskforge.effects.events import StageCompleted
from taskforge.effects.issues import Hold, Restart, Transient, describe_exception
from taskforge.effects.log import EventLog
from taskforge.model.content_hash import digest
from taskforge.model.review import Incomplete
from taskforge.model.stage import Exit, Stage
from taskforge.model.workpiece import Generated, Repaired, Terminal, Workpiece
from taskforge.resources.bundle import Resources
from taskforge.resources.ids import NewId
from taskforge.stages import STAGES


def reasons(error: BaseException) -> tuple[str, ...]:
    if isinstance(error, BaseExceptionGroup):
        return tuple(reason for child in error.exceptions for reason in reasons(child))
    details: list[str] = []
    seen: set[int] = set()
    cause: BaseException | None = error
    while cause is not None and id(cause) not in seen:
        seen.add(id(cause))
        details.append(describe_exception(cause))
        cause = cause.__cause__
    return (" <- ".join(details),)


STAGE_REPLAY_ATTEMPTS = 3
"""Bound consecutive interrupted reconstructions of one stage visit; effect executors alone own retries."""


async def run_workpiece(
    seed: Workpiece,
    config: TaskforgeConfig,
    resources: Resources,
    log: EventLog,
    *,
    install: Callable[[Context, Resources], None],
) -> Workpiece:
    """Run ``seed``, a new workpiece holding a proposal or an existing task.

    A proposal starts at the author. A task from another source starts at validation, so its first round
    measures the task as its source wrote it, before any author revises it.
    """
    ctx = Context(log=log)
    wp = seed
    match seed.origin:
        case Generated():
            stage = Stage.AUTHOR
        case Repaired():
            stage = Stage.VALIDATE
    config_digest = digest(config.policy)
    interrupted = False
    stage_attempts: dict[tuple[Stage, int], int] = {}
    try:
        async with ctx.scope("workpiece"):
            install(ctx, resources)
            wp = wp.with_(id=await ctx.emit(NewId("workpiece")))
            while wp.terminal is None:
                key = (stage, wp.round)
                attempt = stage_attempts.get(key, 1)
                replay = False
                result: Exit | None = None
                try:
                    result = await STAGES[stage](ctx, wp, config, resources)
                except* (Restart, Transient) as error:
                    logging.warning(
                        "Stage %s round %d attempt %d of %d: %s",
                        stage,
                        wp.round,
                        attempt,
                        STAGE_REPLAY_ATTEMPTS,
                        reasons(error),
                    )
                    if attempt >= STAGE_REPLAY_ATTEMPTS:
                        raise
                    stage_attempts[key] = attempt + 1
                    replay = True
                if replay:
                    continue
                assert result is not None
                # A completed visit resets the budget, so a same-round re-entry starts with a full one.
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
        details = reasons(error)
        if fallback := wp.hardening_fallback(details):
            wp = wp.with_(decisions=(*wp.decisions, fallback)).with_acceptance(fallback)
        else:
            wp = wp.with_(terminal=Terminal.HELD, decisions=(*wp.decisions, Incomplete(details)))
    finally:
        try:
            await ctx.drain()
        finally:
            await resources.close_round()
    if interrupted:
        outcome = "Held" if wp.terminal is Terminal.HELD else "AcceptedBaseline"
        await log.record(StageCompleted(stage, config_digest, outcome, wp.round, wp.terminal))
    return wp
