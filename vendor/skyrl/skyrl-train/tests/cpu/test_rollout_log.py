# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Training rollouts write Finelog events with the attempt's phase and policy step."""

import asyncio

from rolloutengine.models import GradedRollout, Rollout
from rolloutengine.finelog_observer import RolloutScope
from skyrl_train.rollouts import finelog_log
from skyrl_train.rollouts.finelog_log import RolloutLog, rollout_log
from skyrl_train.rollouts.task_worker import _run_task_attempt
from skyrl_gym.task_records import episode_prompt
from taskcompendium.grading_result import GradeResult, Outcome

from tests.cpu.task_specs import lowered_task, text_task


class _FakeLog:
    pass


def test_disabled_content_fraction_writes_nothing():
    async def run():
        async with rollout_log(None) as log:
            return log

    assert asyncio.run(run()) is None


def test_rollout_log_yields_none_outside_iris(monkeypatch):
    monkeypatch.delenv(finelog_log.RUN_ID_ENV, raising=False)
    monkeypatch.delenv(finelog_log.RUN_ATTEMPT_ID_ENV, raising=False)

    async def run():
        async with rollout_log(0.5) as log:
            return log

    assert asyncio.run(run()) is None


def test_attempt_scope_carries_the_policy_step():
    log = RolloutLog(_FakeLog(), "run-1", "attempt-9", content_fraction=0.5)
    scope = log.attempt_scope(phase="train", policy_step=17, group_id="task-3", repetition_index=2, retry_index=1)
    assert scope == RolloutScope(
        run_id="run-1",
        run_attempt_id="attempt-9",
        phase="train",
        policy_step=17,
        group_id="task-3",
        repetition_index=2,
        retry_index=1,
    )


def test_run_task_attempt_sends_the_attempt_observer_to_the_engine():
    """Every task attempt — retries included — carries its own observer into the engine."""

    class _RecordingEngine:
        def __init__(self):
            self.observers = []

        async def run_task(self, spec, model, *, rollout_id, observer=None):
            self.observers.append(observer)
            return GradedRollout(Rollout(rollout_id, (), "stop"), GradeResult(Outcome.GRADED, 1.0))

    engine = _RecordingEngine()
    observer = object()
    spec = lowered_task(text_task())
    result = asyncio.run(_run_task_attempt(engine, spec, None, "task-1", observer))
    assert engine.observers == [observer]
    assert result.grade.status is Outcome.GRADED


def test_run_task_attempt_without_a_log_omits_the_observer():
    class _RecordingEngine:
        def __init__(self):
            self.observers = []

        async def run_task(self, spec, model, *, rollout_id, observer=None):
            self.observers.append(observer)
            return GradedRollout(Rollout(rollout_id, (), "stop"), GradeResult(Outcome.GRADED, 1.0))

    engine = _RecordingEngine()
    asyncio.run(_run_task_attempt(engine, lowered_task(text_task()), None, "task-1"))
    assert engine.observers == [None]
