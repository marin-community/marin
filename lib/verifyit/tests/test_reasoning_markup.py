# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import pytest
from verifyit.reasoning_markup import ReasoningViolation, reasoning_span_violation, text_after_reasoning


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
    ("text", "answer"),
    [
        ("<|start_think|>A<|end_think|>B<|end_think|>C", "C"),
        ("<think>A</think>B", "B"),
        ("<thinking>A</thinking>B", "B"),
        ("<|start_think|>Never closed", "<|start_think|>Never closed"),
    ],
)
def test_text_after_reasoning_follows_the_last_closing_marker(text, answer):
    assert text_after_reasoning(text) == answer
