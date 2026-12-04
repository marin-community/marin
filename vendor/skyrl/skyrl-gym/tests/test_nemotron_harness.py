# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import pytest
from rltypes.grading import GradeResult, Outcome
from rltypes.rollouts import ModelTurn, Transition
from rolloutengine.models import Prompt
from rolloutengine.test_support import ReplayModel, arithmetic_task, engine, rollout_spec
from skyrl_gym.task_factories import _NemotronHarness


class _FakeNemotronEpisode:
    async def prepare(self) -> Prompt:
        return Prompt(({"role": "user", "content": "Solve."},), {})

    async def advance(self, turn: ModelTurn) -> Transition:
        return Transition(done=True, reward=0.75, grade=GradeResult(Outcome.GRADED, 0.75, passed=True))

    async def grade(self, messages, *, stop_reason: str, outputs: dict[str, bytes]) -> GradeResult:
        return GradeResult(Outcome.GRADED, 1.0, passed=True)

    async def close(self) -> None:
        pass


@pytest.mark.asyncio
async def test_nemotron_harness_records_step_reward_grade_and_task_grade() -> None:
    model = ReplayModel([{"role": "assistant", "content": "42"}])
    harness = _NemotronHarness(lambda _context: _FakeNemotronEpisode())
    spec = rollout_spec(arithmetic_task(), harness="nemotron_ultra")

    result = await engine(model, harnesses={"nemotron_ultra": harness}).run_task(spec)
    [step] = result.rollout.conversations[-1].steps

    assert step.transition.reward == 0.75
    assert step.transition.grade == GradeResult(Outcome.GRADED, 0.75, passed=True)
    assert step.transition.task_grade == GradeResult(Outcome.GRADED, 1.0, passed=True)
