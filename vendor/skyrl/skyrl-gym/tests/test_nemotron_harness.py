# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import pytest
from rltypes.grading import GradeResult, Outcome
from rltypes.rollouts import ModelTurn, Transition
from rolloutengine.models import Prompt
from rolloutengine.test_support import ReplayModel, arithmetic_task, engine, rollout_spec
from skyrl_gym.task_factories import episode_harnesses


class _FakeNemotronEpisode:
    def __init__(self) -> None:
        self._turns = 0

    async def prepare(self) -> Prompt:
        return Prompt(({"role": "user", "content": "Solve."},), {})

    async def advance(self, turn: ModelTurn) -> Transition:
        self._turns += 1
        if self._turns == 1:
            return Transition(
                done=False,
                reset_conversation=({"role": "user", "content": "Try again."},),
                reward=0.25,
            )
        return Transition(done=True, reward=0.75, grade=GradeResult(Outcome.GRADED, 0.75, passed=True))

    async def grade(self, messages, *, stop_reason: str, outputs: dict[str, bytes]) -> GradeResult:
        return GradeResult(Outcome.GRADED, 1.0, passed=True)

    async def close(self) -> None:
        pass


@pytest.mark.asyncio
async def test_nemotron_harness_records_reset_conversation_reward_grade_and_task_grade() -> None:
    model = ReplayModel([{"role": "assistant", "content": "first"}, {"role": "assistant", "content": "42"}])
    spec = rollout_spec(arithmetic_task(), harness="nemotron_ultra")
    harnesses = episode_harnesses(spec, {"nemotron_ultra": lambda _spec, _machine: _FakeNemotronEpisode()})

    result = await engine(model, harnesses=harnesses).run_task(spec)

    assert len(result.rollout.conversations) == 2
    assert result.rollout.conversations[0].steps[0].transition.reward == 0.25
    [step] = result.rollout.conversations[1].steps
    assert step.transition.reward == 0.75
    assert step.transition.grade == GradeResult(Outcome.GRADED, 0.75, passed=True)
    assert step.transition.task_grade == GradeResult(Outcome.GRADED, 1.0, passed=True)
