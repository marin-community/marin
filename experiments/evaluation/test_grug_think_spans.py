# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import pytest

from experiments.evaluation.serve.vllm_plugins.think_spans import ThinkSpanScanner

START_THINK = "<|start_think|>"
END_THINK = "<|end_think|>"
TOOL_CALL = "<tool_call>"
REPLY = f"{START_THINK}plan{END_THINK}Answer: 4.{START_THINK}check{END_THINK} Done.{END_THINK}"


def scanner_for(*, unmarked_is_reasoning, tool_call_start):
    return ThinkSpanScanner(
        start=START_THINK, end=END_THINK, unmarked_is_reasoning=unmarked_is_reasoning, tool_call_start=tool_call_start
    )


def stream(text, *, unmarked_is_reasoning=False, tool_call_start=None, raw_after_end=False):
    """Feed ``text`` one character at a time, then finish; return the routed reasoning and content."""
    scanner = scanner_for(unmarked_is_reasoning=unmarked_is_reasoning, tool_call_start=tool_call_start)
    reasoning, content = "", ""
    for end in range(1, len(text) + 1):
        r, c = scanner.feed(text[:end], final=False, raw_after_end=raw_after_end)
        reasoning, content = reasoning + r, content + c
    r, c = scanner.feed(text, final=True, raw_after_end=raw_after_end)
    return reasoning + r, content + c, scanner


def test_every_think_span_is_reasoning_and_stray_end_markers_are_dropped():
    scanner = scanner_for(unmarked_is_reasoning=False, tool_call_start=None)

    assert scanner.feed(REPLY, final=True, raw_after_end=False) == ("plancheck", "Answer: 4. Done.")


def test_streaming_one_character_at_a_time_routes_like_the_whole_reply():
    reasoning, content, _ = stream(REPLY)

    assert (reasoning, content) == ("plancheck", "Answer: 4. Done.")


@pytest.mark.parametrize(("unmarked_is_reasoning", "expected"), [(True, ("plan", "4")), (False, ("", "plan4"))])
def test_text_before_a_lone_end_marker_is_reasoning_only_when_thinking_is_on(unmarked_is_reasoning, expected):
    reasoning, content, _ = stream(f"plan{END_THINK}4", unmarked_is_reasoning=unmarked_is_reasoning)

    assert (reasoning, content) == expected


def test_a_tool_call_hands_the_rest_of_the_reply_to_the_tool_parser():
    call = f'{TOOL_CALL}{{"name": "run"}}</tool_call>'
    text = f"{START_THINK}look{END_THINK}Running it.{call}"
    whole = scanner_for(unmarked_is_reasoning=False, tool_call_start=TOOL_CALL)

    assert whole.feed(text, final=True, raw_after_end=False) == ("look", "Running it.")
    assert whole.tool_call_text == call
    # Streaming hands off as soon as the tool-call marker arrives; later text is never routed.
    reasoning, content, streamed = stream(text, tool_call_start=TOOL_CALL)
    assert (reasoning, content) == ("look", "Running it.")
    assert streamed.tool_call_text == TOOL_CALL


def test_raw_after_end_leaves_later_spans_in_the_content():
    reasoning, content, _ = stream(REPLY, raw_after_end=True)

    assert reasoning == "plan"
    assert content == f"Answer: 4.{START_THINK}check{END_THINK} Done.{END_THINK}"
