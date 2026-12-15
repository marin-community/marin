# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import pytest
from marin.datakit.cot_looping import (
    LOOPING_PROSE_SIGNALS,
    AnswerRestatement,
    CotLoopingRule,
    answer_restatement,
    detect_cot_looping,
    final_assistant_turn,
    last_boxed_answer,
    prose_signals,
)

USER = "<|start_header_id|>user<|end_header_id|>\n\nFind the number of lattice points.<|eot_id|>"
STEP = "We count the solutions of the equation by splitting it into cases on the parity of x. "


def _render(thought: str, visible: str, *, end: str = "") -> str:
    return (
        f"<|begin_of_text|>{USER}<|start_header_id|>assistant<|end_header_id|>\n\n"
        f"<|start_think|>{thought}<|end_think|>{visible}<|eot_id|>{end}"
    )


def _looping_thought(answer: str = "42") -> str:
    found = f"So the total = {answer}. "
    restarts = "".join(
        f"Wait, let me recheck case {index} because the parity split might double count the boundary. "
        f"Recomputing case {index} gives the same count, so the total = {answer}. "
        for index in range(8)
    )
    return STEP * 3 + found + restarts


def _clean_thought(answer: str = "42") -> str:
    steps = "".join(
        f"Case {index}: substituting x = {index} leaves a quadratic in y with {index + 2} integer roots. "
        for index in range(60)
    )
    return STEP + steps + f"Adding the cases, the total = {answer}."


def test_looping_math_trace_is_flagged_by_both_rules():
    text = _render(_looping_thought(), "The answer is $\\boxed{42}$.")

    prose = detect_cot_looping(text, CotLoopingRule.PROSE)
    both = detect_cot_looping(text, CotLoopingRule.PROSE_AND_ANSWER_RESTATED)

    assert prose.looping and prose.skipped_reason is None
    assert prose.prose_signals["recheck_density"] >= 7
    assert both.looping
    assert both.answer is not None and both.answer.answer == "42"
    assert both.answer.first_position is not None and both.answer.first_position <= 0.5
    assert both.answer.restatements >= 5


def test_long_clean_math_trace_is_not_flagged():
    thought = _clean_thought()
    assert len(thought) > 3000
    text = _render(thought, "Therefore $\\boxed{42}$.")

    for rule in CotLoopingRule:
        result = detect_cot_looping(text, rule)
        assert not result.looping
        assert result.skipped_reason is None
    assert LOOPING_PROSE_SIGNALS.isdisjoint(detect_cot_looping(text, CotLoopingRule.PROSE).prose_signals)


def test_rechecking_without_an_early_answer_is_kept_for_math():
    # Dense rechecking that only settles on the answer at the end is verification, not looping.
    restarts = "".join(
        f"Wait, let me recheck case {index} because the parity split might double count the boundary. "
        for index in range(8)
    )
    text = _render(STEP * 3 + restarts + "So the total = 42.", "$\\boxed{42}$")

    assert detect_cot_looping(text, CotLoopingRule.PROSE).looping
    result = detect_cot_looping(text, CotLoopingRule.PROSE_AND_ANSWER_RESTATED)
    assert not result.looping
    assert result.answer == AnswerRestatement("42", result.answer.first_position, 0)
    assert result.answer.first_position is not None and result.answer.first_position > 0.5


def test_early_restated_answer_without_prose_looping_is_kept():
    thought = STEP * 2 + "The total = 42. " + "Listing the cases, each one confirms the total = 42. " * 6 + STEP * 10
    text = _render(thought, "$\\boxed{42}$")

    result = detect_cot_looping(text, CotLoopingRule.PROSE_AND_ANSWER_RESTATED)
    assert result.answer is not None and result.answer.found_early_then_restated
    assert not result.looping


def test_reply_without_boxed_answer_is_not_flagged_for_math():
    text = _render(_looping_thought(), "The answer is 42.")

    result = detect_cot_looping(text, CotLoopingRule.PROSE_AND_ANSWER_RESTATED)
    assert result.answer is None
    assert not result.looping


def test_repeated_restart_opening_is_a_looping_signal():
    opening = "Wait, maybe I should go back and count the boundary points of the region once more."
    thought = STEP * 5 + (opening + " " + STEP) * 3

    signals = prose_signals(thought)
    assert signals["repeated_restart"] == 3
    assert "recheck_density" not in signals


def test_short_prose_reports_only_tail_signals():
    assert prose_signals("Wait, let me recheck. " * 10) == {}


def test_degenerate_tail_signals_are_reported_but_do_not_decide():
    thought = STEP * 10 + "the end " * 800
    signals = prose_signals(thought)

    assert {"periodic_tail", "compressed_tail"} <= signals.keys()
    assert not detect_cot_looping(_render(thought, "$\\boxed{1}$"), CotLoopingRule.PROSE).looping


@pytest.mark.parametrize(
    ("visible", "expected"),
    [
        ("$\\boxed{\\dfrac{1}{2}}$", "\\dfrac{1}{2}"),
        ("first \\boxed{1}, final \\boxed{x^{2}}", "x^{2}"),
        ("\\boxed{unbalanced", None),
        ("no answer", None),
    ],
)
def test_last_boxed_answer(visible, expected):
    assert last_boxed_answer(visible) == expected


def test_answer_matching_ignores_spacing_and_fraction_style_and_respects_boundaries():
    thought = "Here x = \\frac{1}{2}. Then y = \\dfrac { 1 } { 2 }, again. Neither 142 nor 42x counts."
    found = answer_restatement(thought, "\\boxed{\\tfrac{1}{2}}")
    assert found is not None and found.restatements == 1

    absent = answer_restatement(thought, "\\boxed{42}")
    assert absent == AnswerRestatement("42", None, 0)
    # Matching drops whitespace, so an answer right after a word does not count.
    assert answer_restatement("The total is 7.", "\\boxed{7}") == AnswerRestatement("7", None, 0)


@pytest.mark.parametrize(
    ("text", "reason"),
    [
        ("<|start_header_id|>assistant<|end_header_id|><|start_think|>x<|end_think|>y<|eot_id|>", "missing_chat_turn"),
        (
            _render("thinking", "reply") + "<|start_header_id|>user<|end_header_id|>more<|eot_id|>",
            "assistant_not_terminal",
        ),
        (_render("thinking", "reply").replace("<|start_think|>", ""), "missing_open_thought"),
        (_render("   ", "reply"), "unclosed_or_empty_thought"),
        (_render("thinking", "   "), "incomplete_final_turn"),
        (_render("thinking", "reply", end="trailing"), "incomplete_final_turn"),
        (_render("thinking <think> nested", "reply"), "nested_thought"),
        (_render("thinking", "reply <|python_tag|>"), "unexpected_final_control"),
    ],
)
def test_unscreenable_turns_are_skipped_not_flagged(text, reason):
    result = detect_cot_looping(text, CotLoopingRule.PROSE)

    assert result.skipped_reason == reason
    assert not result.looping


def test_final_turn_accepts_end_of_text_and_alternate_think_markers():
    rendered = _render("thinking", "reply", end="<|end_of_text|>")
    assert not isinstance(final_assistant_turn(rendered), str)
    alternate = rendered.replace("<|start_think|>", "<think>").replace("<|end_think|>", "</think>")

    turn = final_assistant_turn(alternate)
    assert not isinstance(turn, str)
    assert (turn.thought, turn.visible) == ("thinking", "reply")
