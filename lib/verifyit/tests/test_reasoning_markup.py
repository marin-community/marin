# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import pytest
from verifyit.reasoning_markup import ReasoningViolation, answer_text, reasoning_span_violation


@pytest.mark.parametrize(
    "text,stop_reason,violation",
    [
        ("The answer is 4.", "stop", None),
        ("<|start_think|>Add.<|end_think|>4", "stop", None),
        ("Add.<|end_think|>4", "stop", None),
        ("<|start_think|>Add.", "stop", ReasoningViolation.UNCLOSED),
        ("<|start_think|>A<|end_think|>B<|start_think|>C<|end_think|>4", "stop", ReasoningViolation.SECOND_SPAN),
        ("A<|end_think|>B<|start_think|>C<|end_think|>4", "stop", ReasoningViolation.SECOND_SPAN),
        ("<|start_think|>A<|end_think|>B<|end_think|>C", "stop", ReasoningViolation.STRAY_END),
        ("A<|end_think|>B<|end_think|>C", "stop", ReasoningViolation.STRAY_END),
        ("<think>A</think><|start_think|>B<|end_think|>4", "stop", ReasoningViolation.SECOND_SPAN),
        ("<think>A</thinking>B</think>4", "stop", ReasoningViolation.STRAY_END),
        # A length stop excuses only the trailing open span.
        ("<think>Add the", "length", None),
        ("<think>A</think>B</think>C", "length", ReasoningViolation.STRAY_END),
        ("<think>A</think>B<think>C", "length", ReasoningViolation.SECOND_SPAN),
        ("<think>A</thinking>B", "length", ReasoningViolation.STRAY_END),
    ],
)
def test_reasoning_span_violation_after_a_prompt_opened_span(text, stop_reason, violation):
    assert reasoning_span_violation(text, stop_reason, prompt_opens_span=True) == violation


@pytest.mark.parametrize(
    "text,violation",
    [
        ("The answer is 4.", None),
        ("<|start_think|>Add.<|end_think|>4", None),
        ("Add.<|end_think|>4", ReasoningViolation.STRAY_END),
        ("A<|end_think|>B<|start_think|>C<|end_think|>4", ReasoningViolation.STRAY_END),
    ],
)
def test_a_leading_closer_is_stray_when_the_prompt_opens_no_span(text, violation):
    assert reasoning_span_violation(text, "stop", prompt_opens_span=False) == violation


def test_repetition_cutoff_excuses_an_open_reasoning_span():
    assert reasoning_span_violation("<|start_think|>Consider the case.", "repetition", prompt_opens_span=False) is None


@pytest.mark.parametrize(
    "text,answer",
    [
        ("The answer is 4.", "The answer is 4."),
        ("<|start_think|>Add.<|end_think|>4", "4"),
        ("Add.<|end_think|>4", "4"),
        ("<think>Add.</think><thinking>Check.</thinking>4", "4"),
        ("x<thinking>y</thinking>z<|eot_id|>", "xz"),
        ("<|start_think|>Unfinished", ""),
        ("\n  padded  \n", "padded"),
        ("<|start_think|>A<|end_think|>", ""),
    ],
)
def test_answer_text_removes_reasoning_spans(text, answer):
    assert answer_text(text) == answer


def test_answer_text_preserves_whitespace_when_asked():
    assert answer_text("<|start_think|>Plan.<|end_think|>\n 4 \n", strip=False) == "\n 4 \n"


@pytest.mark.parametrize(
    "text,answer",
    [
        ("answer<|eot_id|>\n", "answer\n"),
        ("answer<|eot_id|>  \n", "answer  \n"),
        ("<|eot_id|>\n", "\n"),
    ],
)
def test_answer_text_removes_a_trailing_end_of_turn_marker_before_whitespace(text, answer):
    assert answer_text(text, strip=False) == answer


def test_answer_text_can_report_unfinished_reasoning():
    with pytest.raises(RuntimeError, match="unfinished"):
        answer_text("<|start_think|>Unfinished", unfinished_error="unfinished")
