# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The math correction turn asks again only when the first reply is wrong."""

import pytest
from taskcompendium.convert.answers import math_answer_task, source_row
from taskcompendium.models import TaskSpec

from rolloutengine.harness.math_correction import ATTEMPT_PROMPT, FINAL_PROMPT, MathCorrectionEpisode
from rolloutengine.models import ModelTurn


def _task(answer: str = "12") -> TaskSpec:
    task = math_answer_task(
        source_row("fixture", "fixture-v1", 0, "test"), prompt="Compute 3 times 4.", answer=answer
    )
    assert isinstance(task, TaskSpec)
    return task


def _turn(text: str) -> ModelTurn:
    return ModelTurn({}, (), (), None, "stop", text=text)


@pytest.mark.parametrize("max_turns", [1, 2])
async def test_a_correct_first_reply_finishes_without_asking_again(max_turns):
    episode = MathCorrectionEpisode(_task(), max_turns)

    transition = await episode.advance(_turn("The answer is 12"))

    assert transition.done
    assert transition.observations == ()


@pytest.mark.parametrize(("max_turns", "observation"), [(2, FINAL_PROMPT), (3, ATTEMPT_PROMPT)])
async def test_a_wrong_reply_asks_for_the_final_answer_while_turns_remain(max_turns, observation):
    episode = MathCorrectionEpisode(_task(), max_turns)

    transition = await episode.advance(_turn("The answer is 11"))

    assert not transition.done
    assert transition.observations == ({"role": "user", "content": observation},)


async def test_the_last_turn_never_asks_again():
    episode = MathCorrectionEpisode(_task(), 2)
    await episode.advance(_turn("The answer is 11"))

    transition = await episode.advance(_turn("still 11"))

    assert transition.done
    assert transition.metrics == {"steps": 2}
