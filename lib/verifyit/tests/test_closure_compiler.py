# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from typing import ClassVar

import pytest
from verifyit.closure_compiler import FailureClass, Layer, compile_structure, localize_sampled_tokens
from verifyit.modes.grade_json_schema import grade_json_document
from verifyit.spec import SchemaFormat

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "run",
            "parameters": {
                "type": "object",
                "required": ["items"],
                "properties": {
                    "items": {
                        "type": "array",
                        "items": {"type": "object", "required": ["kind"], "properties": {"kind": {"enum": ["safe"]}}},
                    }
                },
            },
        },
    }
]
SUBMISSION = {
    "type": "object",
    "required": ["commands"],
    "properties": {
        "commands": {
            "type": "array",
            "items": {"type": "object", "required": ["keystrokes"], "properties": {"keystrokes": {"type": "string"}}},
        }
    },
}


@pytest.mark.parametrize(
    "text,kind,offset",
    [
        (
            '<|start_think|>plan<tool_call>{"name":"run","arguments":{"items":[]}}</tool_call><|end_think|>',
            "tool_in_reasoning",
            "<tool_call>",
        ),
        ('<tool_call>{"name":"run","arguments":{"items":[{"kind":"unsafe"}]}}</tool_call>', "enum", '"unsafe"'),
        ('<tool_call>{"name":"unknown","arguments":{}}</tool_call>', "unknown_tool", '"unknown"'),
        ('<tool_call>{"name":"run" "arguments":{}}</tool_call>', "json_syntax", '"arguments"'),
        ("<think>plan</thinking></think>", "mismatched_close", "</thinking>"),
        (
            '<tool_call><tool_call>{"name":"run","arguments":{"items":[]}}</tool_call></tool_call>',
            "doubled_open",
            "<tool_call>",
        ),
    ],
)
def test_compiler_localizes_nested_protocol_errors(text, kind, offset):
    errors = compile_structure(text, "stop", tools=TOOLS)
    error = next(error for error in errors if error.kind == kind)
    expected = text.index(offset, len(offset)) if kind == "doubled_open" else text.index(offset)
    assert error.char_offset == expected


@pytest.mark.parametrize(
    "text",
    [
        '<think>reason { [ "</think><tool_call>{"name":"run","arguments":{"items":[]}}</tool_call>',
        '<tool_call>{"name":"run","arguments":{"items":[{"kind":"safe"}]}}</tool_call>',
        '<tool_call>{"name":"run","arguments":{"items":[],"example":"</tool_call>```<think>"}}</tool_call>',
    ],
)
def test_valid_calls_ignore_delimiters_in_prose_and_json_strings(text):
    assert compile_structure(text, "stop", tools=TOOLS) == ()


@pytest.mark.parametrize(
    "text",
    [
        "<think>unfinished",
        '<tool_call>{"name":"run","arguments":{"items":[',
        '<tool_call>{"name":"run","arguments":{"items":[{"kind":"unfin',
        "```python\nprint(1)",
    ],
)
def test_eof_errors_charge_final_token_only_after_a_completed_generation(text):
    stopped = compile_structure(text, "stop", tools=TOOLS)
    assert stopped and all(error.at_eof and error.char_offset == len(text) for error in stopped)
    assert compile_structure(text, "length", tools=TOOLS) == ()


def test_length_stop_does_not_excuse_a_closed_malformed_payload():
    errors = compile_structure('<tool_call>{"name":}</tool_call>', "length", tools=TOOLS)
    assert [(error.layer, error.at_eof) for error in errors] == [(Layer.JSON, False)]


@pytest.mark.parametrize(
    "text",
    [
        '{"commands":[{"keystrokes":"ls\\n"}]}',
        '{"commands":[{"keystrokes":17}]}',
        '{"commands":[{}]}',
        '{"commands":[]',
        '{"commands":[{"keystrokes":"a","keystrokes":3}]}',
    ],
)
def test_raw_submission_diagnostics_agree_with_task_schema_oracle(text):
    errors = compile_structure(text, "stop", submission_schema=SUBMISSION)
    oracle = grade_json_document(SUBMISSION, SchemaFormat.JSON, text)
    assert (not errors) == (oracle.reward == 1.0)
    assert all(error.raw_json for error in errors)


def test_raw_schema_violation_keeps_both_taxonomy_memberships_without_duplicate_penalty():
    text = '{"commands":[{"keystrokes":"ok"},{"keystrokes":17}]}'
    errors = compile_structure(text, "stop", submission_schema=SUBMISSION)
    assert len(errors) == 1
    assert (errors[0].failure_class, errors[0].raw_json, errors[0].char_offset) == (
        FailureClass.SCHEMA,
        True,
        text.index("17"),
    )


def test_raw_json_string_markers_do_not_change_submission_boundaries():
    text = '<think>reason {</think>{"commands":[{"keystrokes":"echo </think> <tool_call> ```"}]}'
    assert compile_structure(text, "stop", submission_schema=SUBMISSION) == ()


def test_a_prompt_opened_span_that_mentions_braces_still_checks_its_submission():
    text = 'reason { example } </think>{"commands":17}'
    errors = compile_structure(text, "stop", submission_schema=SUBMISSION, prompt_reasoning_closer="</think>")
    assert [(error.kind, error.raw_json) for error in errors] == [("type", True)]
    assert errors[0].char_offset == text.index("17")


@pytest.mark.parametrize(
    "schema,text,offender",
    [
        ({"type": "object", "properties": {"ok": {}}, "additionalProperties": False}, '{"ok":0,"extra":123}', "123"),
        (
            {"oneOf": [{"type": "object", "properties": {"mode": {"enum": ["safe"]}}}, {"type": "array"}]},
            '{"mode":"unsafe"}',
            '"unsafe"',
        ),
    ],
)
def test_schema_alternatives_and_extra_keys_localize_one_failing_value(schema, text, offender):
    errors = compile_structure(text, "stop", submission_schema=schema)
    assert len(errors) == 1
    assert errors[0].char_offset == text.index(offender)


def test_unclosed_reasoning_does_not_masquerade_as_a_raw_json_submission():
    errors = compile_structure("<think>reason {", "stop", submission_schema=SUBMISSION)
    assert [(error.layer, error.kind, error.raw_json) for error in errors] == [(Layer.MARKUP, "unclosed", False)]
    assert compile_structure("<think>reason {", "length", submission_schema=SUBMISSION) == ()


class _SampleTokenizer:
    """A byte-fallback prefix changes its replacement character once completed."""

    pieces: ClassVar = {
        10: "\u00e9",
        11: "<tool_",
        12: "call>",
        13: '{"name":',
        14: "}",
        15: "</tool_call>",
        16: "<eos>",
    }

    def decode(self, token_ids, *, skip_special_tokens):
        if list(token_ids) == [10]:
            return "\ufffd"
        return "".join(self.pieces[token] for token in token_ids)


def test_localization_uses_sampled_prefix_decodes_for_split_markers_and_unicode():
    ids = [10, 11, 12, 13, 14, 15, 16]
    tokenizer = _SampleTokenizer()
    text = tokenizer.decode(ids[:-1], skip_special_tokens=False)
    errors = compile_structure(text, "stop")
    localized = localize_sampled_tokens(errors, ids, tokenizer)
    assert [(error.kind, error.token_index) for error in localized] == [("json_syntax", 4)]
    unclosed = compile_structure("<think>x", "stop")
    assert localize_sampled_tokens(unclosed, ids, tokenizer)[0].token_index == len(ids) - 1
