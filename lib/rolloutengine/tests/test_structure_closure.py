# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""A structure-closure replay sends the pinned prefix and reports the scorer's components."""

import json

import pytest
from taskcompendium.grader import GRADER_CONFIG_PATH
from taskcompendium.models import (
    AnswerType,
    ConversationInput,
    EnvironmentRequirements,
    NoGrader,
    PlainText,
    ResourceGroups,
    Source,
    TaskSpec,
    TextMessage,
)
from taskcompendium.runtime.resources import inline_resource

from rolloutengine.harness.structure_closure import ClosurePrompt, StructureClosureEpisode
from rolloutengine.models import ModelTurn

PREFIX = '{"task": "irrelevance_0"'
EXPECTED = '{"task": "irrelevance_0"}'
METRIC = "closure_region_v1/json_object/close_required/success"


def _extras(**overrides) -> dict:
    extras = {
        "prompt_token_ids": [128000, 9906],
        "format": "json",
        "family": "json_object",
        "control": "close_required",
        "prefix": PREFIX,
        "expected": EXPECTED,
    }
    return {**extras, **overrides}


def _task(**overrides) -> TaskSpec:
    contract = {"extras": _extras(**overrides), "config": {}}
    return TaskSpec(
        id="structure-closure:fixture",
        context=ConversationInput(events=(TextMessage(role="user", content="Finish the assistant prefix."),)),
        environment_requirements=EnvironmentRequirements(),
        answer_type=AnswerType.TEXT,
        answer_format=PlainText(),
        grader=NoGrader(reason="The task session replays a pinned prefix", contract=contract),
        resources=ResourceGroups(
            verifier=(inline_resource(GRADER_CONFIG_PATH, json.dumps(contract).encode()),)
        ),
        source=Source(dataset="structure-closure", revision="fixture-v1", row="0", importer_revision="test"),
    )


def _episode(**overrides) -> StructureClosureEpisode:
    return StructureClosureEpisode(_task(**overrides), ClosurePrompt.model_validate(_extras(**overrides)))


def _turn(text: str) -> ModelTurn:
    return ModelTurn({}, (), (), None, "stop", text=text)


async def test_the_replay_sends_the_pinned_prefix_tokens():
    prompt = await _episode().prepare()

    assert prompt.token_ids == (128000, 9906)
    assert prompt.options == {"skip_special_tokens": False}
    assert prompt.messages == ({"role": "user", "content": "Finish the assistant prefix."},)


async def test_a_clean_continuation_reports_a_successful_closure():
    transition = await _episode().advance(_turn("}"))

    assert transition.done
    assert transition.metrics[METRIC] == 1.0


async def test_a_turn_end_marker_is_not_part_of_the_continuation():
    clean = await _episode().advance(_turn("}"))
    marked = await _episode().advance(_turn("}<|eot_id|>"))

    assert marked.metrics == clean.metrics


def test_a_reference_that_does_not_extend_the_prefix_is_rejected():
    with pytest.raises(ValueError, match="extend the supplied structure prefix"):
        ClosurePrompt.model_validate(_extras(expected="[]"))


def test_a_prefix_that_is_already_closed_is_rejected():
    with pytest.raises(ValueError, match="unfinished, extendable prefix"):
        ClosurePrompt.model_validate(_extras(prefix=EXPECTED))
