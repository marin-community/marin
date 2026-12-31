# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The alea-web-svg read-back repair restores prompts and states the grader's answer contract."""

import json
from collections.abc import Mapping

import pytest
from taskcompendium.models import (
    AnswerType,
    ConversationInput,
    EnvironmentRequirements,
    PlainText,
    Source,
    TaskSpec,
    TextMessage,
    VerifyitGrader,
)

from experiments.post_training.task_curation.datasets import seed155_alea_web_svg, seed155_diagrams
from experiments.post_training.task_curation.prebuilt import import_canonical_prebuilt

FRAMED = (
    "<|start|><|system|>\nYou are a helpful assistant.<|eot|>\n"
    "<|user|>\nHow many elements are drawn?\n\n<svg><circle r='1'/></svg><|eot|>\n"
    "<|assistant|>\nNine.<|eot|>"
)
TASK_ID = "alea_institute_alea_web_svg:web_svg-0000000000000001"
JUDGE_TASK_ID = "alea_institute_alea_web_svg:web_svg-fa0978fb18c7b26d"


def _task(grader: VerifyitGrader, prompt: str = "How many elements are drawn?", *, task_id: str = TASK_ID) -> TaskSpec:
    return TaskSpec(
        id=task_id,
        context=ConversationInput(events=(TextMessage(role="user", content=prompt),)),
        environment_requirements=EnvironmentRequirements(),
        answer_type=AnswerType.TEXT,
        answer_format=PlainText(),
        grader=grader,
        source=Source(dataset="alea-institute/alea-web-svg", revision="f" * 40, row="0", importer_revision="1"),
    )


def _numeric() -> VerifyitGrader:
    return VerifyitGrader(mode="numeric", parameters={"expected": "9", "tolerance_abs": 0.0, "tolerance_rel": 0.0})


def _structured() -> VerifyitGrader:
    return VerifyitGrader(
        mode="structured_exact",
        parameters={"expected": {"items": [{"d": "M 33 59 Z", "type": "path"}]}},
    )


def test_chat_turns_read_framing_and_keep_unframed_text_as_one_user_turn():
    assert seed155_alea_web_svg.chat_turns(FRAMED) == (
        ("system", "You are a helpful assistant."),
        ("user", "How many elements are drawn?\n\n<svg><circle r='1'/></svg>"),
        ("assistant", "Nine."),
    )
    assert seed155_alea_web_svg.chat_turns("Count the circles.") == (("user", "Count the circles."),)


@pytest.mark.parametrize(
    "prompt,dropped",
    [
        ("<|start|><|system|>\nYou are a helpful assistant.", True),
        ("<|start|><|system|>\nYou are a helpful assistant.<|eot|>\n<|user|>\nCount them.", False),
        ("Count them.", False),
    ],
)
def test_dropped_prompt_recognizes_a_published_preamble_without_a_question(prompt, dropped):
    task = _task(_numeric(), prompt)
    assert seed155_alea_web_svg.dropped_prompt(task.context.events) is dropped


def test_prompt_events_drop_the_upstream_reply_and_require_a_question():
    assert seed155_alea_web_svg.prompt_events(seed155_alea_web_svg.chat_turns(FRAMED)) == (
        TextMessage(role="system", content="You are a helpful assistant."),
        TextMessage(role="user", content="How many elements are drawn?\n\n<svg><circle r='1'/></svg>"),
    )
    with pytest.raises(ValueError, match="without a user turn"):
        seed155_alea_web_svg.prompt_events((("system", "You are a helpful assistant."),))


def test_repair_restores_the_dropped_prompt_from_the_pinned_upstream_row():
    dropped = _task(_numeric(), "<|start|><|system|>\nYou are a helpful assistant.")
    repaired = seed155_alea_web_svg.repaired_task(dropped, seed155_alea_web_svg.chat_turns(FRAMED))
    assert repaired.context == ConversationInput(
        events=(
            TextMessage(role="system", content="You are a helpful assistant."),
            TextMessage(role="user", content="How many elements are drawn?\n\n<svg><circle r='1'/></svg>"),
        )
    )
    assert repaired.answer_format == PlainText(instruction=seed155_alea_web_svg.NUMERIC_ANSWER_INSTRUCTION)


def test_repair_refuses_a_dropped_prompt_whose_upstream_row_is_missing():
    dropped = _task(_numeric(), "<|start|><|system|>\nYou are a helpful assistant.")
    with pytest.raises(ValueError, match="pinned upstream row"):
        seed155_alea_web_svg.repaired_task(dropped, None)


def test_repair_leaves_an_intact_conversation_untouched():
    task = _task(_numeric())
    assert seed155_alea_web_svg.repaired_task(task, None).context == task.context


def test_repair_states_the_numeric_answer_form_and_keeps_the_reference():
    repaired = seed155_alea_web_svg.repaired_task(_task(_numeric()), None)
    assert repaired.answer_format == PlainText(instruction=seed155_alea_web_svg.NUMERIC_ANSWER_INSTRUCTION)
    assert repaired.grader == _numeric()


def test_repair_compares_svg_path_data_and_states_the_path_rule():
    task = _task(_structured())
    repaired = seed155_alea_web_svg.repaired_task(task, None)
    assert repaired.answer_format == task.answer_format
    assert repaired.grader == VerifyitGrader(
        mode="structured_exact",
        parameters={"expected": {"items": [{"d": "M 33 59 Z", "type": "path"}]}, "string_policy": "svg_path"},
    )
    instruction = seed155_alea_web_svg.PATH_ANSWER_INSTRUCTION
    assert repaired.context.events[-1].content.endswith(instruction)
    assert seed155_alea_web_svg.repaired_task(repaired, None).context.events[-1].content.count(instruction) == 1


def test_repair_corrects_the_one_judge_reference_that_contradicts_rounded_rect_geometry():
    judge = VerifyitGrader(
        mode="judge",
        parameters={"question": "Which closed shapes contain (97, 86)?", "references": ["The second <rect> element."]},
    )
    repaired = seed155_alea_web_svg.repaired_task(_task(judge, task_id=JUDGE_TASK_ID), None)
    assert repaired.grader.parameters["references"] == list(seed155_alea_web_svg.JUDGE_REFERENCE_REPAIRS[JUDGE_TASK_ID])
    with pytest.raises(ValueError, match="belongs to a judge task"):
        seed155_alea_web_svg.repaired_task(_task(_numeric(), task_id=JUDGE_TASK_ID), None)


def test_read_task_reads_a_published_row_through_the_pinned_upstream_prompts(monkeypatch):
    prompts: Mapping[str, tuple[tuple[str, str], ...]] = {
        "web_svg-0000000000000001": seed155_alea_web_svg.chat_turns(FRAMED)
    }
    monkeypatch.setattr(seed155_alea_web_svg, "upstream_turns", lambda: prompts)
    dropped = _task(_numeric(), "<|start|><|system|>\nYou are a helpful assistant.")
    repaired = seed155_alea_web_svg.read_task(dropped.model_dump_json())
    assert len(repaired.context.events) == 2
    assert repaired.context.events[-1].role == "user"


def test_the_declared_alea_source_reads_back_through_the_repair_reader():
    source = next(source for source in seed155_diagrams.sources() if source.info.id == "alea-institute:alea-web-svg")
    assert source.config.version == "2026.12.31.1"
    assert source.pipeline.func is import_canonical_prebuilt
    assert source.pipeline.keywords["read_task"] is seed155_alea_web_svg.read_task


def test_the_repair_reader_round_trips_a_repaired_task_as_a_published_spec():
    repaired = seed155_alea_web_svg.repaired_task(_task(_structured()), None)
    restored = seed155_alea_web_svg.read_task(repaired.model_dump_json())
    assert restored == repaired
    assert json.loads(restored.model_dump_json())["grader"]["parameters"]["string_policy"] == "svg_path"
