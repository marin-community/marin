# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from pathlib import PurePosixPath
from typing import override

import pytest
from rolloutengine.models import GradedRollout, Model, Rollout, RolloutInterrupted, RolloutOperation, TaskRolloutSpec
from rolloutengine.test_support import arithmetic_task, rollout_spec
from taskcompendium.grading_result import GradeResult, Outcome

from taskforge.effects import retry
from taskforge.effects.events import Event, Retrying
from taskforge.effects.issues import Restart, Transient
from taskforge.resources.env import CommandResult, RunCommand, run_command
from taskforge.resources.rollouts import Engine, GenerateRollout, RolloutResource, run_generate
from taskforge.test_support import FakeCommand, FakeEnv, VirtualClock, fixed_model


async def test_retry_backoff_is_exponential_capped_and_stops_after_budget() -> None:
    clock = VirtualClock()
    attempts = 0

    async def fail() -> None:
        nonlocal attempts
        attempts += 1
        raise Transient("controller not ready")

    with pytest.raises(Restart, match="controller not ready"):
        await retry.retry_effect(RunCommand("true", 1), fail, lambda _: None, max_attempts=9, sleep=clock.sleep)
    assert attempts == 9
    assert clock.waits == [1, 2, 4, 8, 16, 32, 60, 60]


async def test_command_executor_retries_busy_machine_and_bounds_failures() -> None:
    events: list[Event[None]] = []
    cmd = FakeCommand(CommandResult(0, "done", "", 0, False), {PurePosixPath("/output"): b"done"})
    env = FakeEnv("image", {"build": cmd}, events.append, on_run=lambda _c, n: Transient("busy") if n == 1 else None)
    event = RunCommand("build", 5)
    assert (await run_command(event, env, notify=events.append)).stdout == "done"
    assert await env.read(PurePosixPath("/output")) == b"done"
    assert events == [Retrying(event, 1, "busy")]

    events.clear()
    stuck = FakeEnv("image", {"build": Transient("busy")}, events.append)
    initial = stuck.fingerprint()
    with pytest.raises(Restart):
        await run_command(event, stuck, notify=events.append)
    assert stuck.fingerprint() == initial
    assert events == [Retrying(event, 1, "busy"), Retrying(event, 2, "busy")]


async def test_rollout_executor_retries_startup_and_returns_grade() -> None:
    class _StartingEngine(Engine):
        def __init__(self) -> None:
            self.starting = True

        @override
        async def run_task(self, spec: TaskRolloutSpec, model: Model, *, run_id: str | None = None) -> GradedRollout:
            if self.starting:
                self.starting = False
                raise RolloutInterrupted(Rollout("trial", (), "interrupted"), RolloutOperation.START)
            return GradedRollout(Rollout("trial", (), "stop"), GradeResult(Outcome.GRADED, 1))

    events: list[Event[None]] = []
    event = GenerateRollout(rollout_spec(arithmetic_task()), 1, 0)
    resource = RolloutResource(_StartingEngine(), fixed_model, "config")
    generated = await run_generate(event, resource, notify=events.append)
    assert generated.grade is not None and generated.grade.reward == 1
    assert len(events) == 1 and isinstance(events[0], Retrying) and events[0].request == event
