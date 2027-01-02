# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Structure continuation grading pays only for a closed region with no output after it."""

import pytest
from verifyit.candidate import grade_candidate
from verifyit.closure_scoring import ClosureFormat
from verifyit.grade import Status
from verifyit.modes import grade_structure_closure
from verifyit.spec import StructureClosureSpec, parse_spec, render_spec
from verifyit.structure_closure import MAX_JSON_DEPTH


@pytest.mark.parametrize(
    "structure_format,prefix,expected,correct,changed",
    [
        (ClosureFormat.JSON, '{"a":', '{"a":1}', "1}", "2}"),
        (
            ClosureFormat.TOOL,
            '<tool_call>\n{"a":',
            '<tool_call>\n{"a":1}</tool_call>',
            "1}</tool_call>",
            "2}</tool_call>",
        ),
        (
            ClosureFormat.REASONING,
            "<|start_think|>A",
            "<|start_think|>Answer.<|end_think|>",
            "nswer.<|end_think|>",
            "nother.<|end_think|>",
        ),
        (ClosureFormat.CODE_FENCE, '```json\n{"a":', '```json\n{"a":1}\n```', "1}\n```", "2}\n```"),
    ],
)
def test_structure_closure_roundtrip_preserves_content_and_rejects_trailing_output(
    structure_format, prefix, expected, correct, changed
):
    spec = StructureClosureSpec(prefix, expected, structure_format)
    restored = parse_spec(render_spec(spec))
    good = grade_candidate(restored, correct, {})
    trailing = grade_candidate(restored, correct + "\nextra text", {})
    assert (good.status, good.reward, good.detail["whole_response_success"]) == (Status.SCORED, 1.0, True)
    assert (
        trailing.reward,
        trailing.detail["success"],
        trailing.detail["trailing_content"],
        trailing.detail["whole_response_success"],
    ) == (0.0, True, True, False)
    assert grade_candidate(restored, correct + "\n", {}).reward == 1.0
    assert grade_candidate(restored, changed, {}).reward == 0.0
    assert grade_candidate(restored, "", {}).reward == 0.0


def test_structure_closure_rejects_premature_completion_and_invalid_references():
    spec = StructureClosureSpec('{"values":[1,', '{"values":[1,2]}', ClosureFormat.JSON)
    assert grade_candidate(spec, "2]}", {}).reward == 1.0
    assert grade_candidate(spec, "]}", {}).reward == 0.0
    malformed = StructureClosureSpec('{"values":[', '{"values":[', ClosureFormat.JSON)
    assert grade_candidate(malformed, "1]}", {}).status == Status.INVALID_TASK


@pytest.mark.parametrize(
    "structure_format,prefix,expected,closer",
    [
        (ClosureFormat.JSON, '{"a":', '{"a":1}', "}"),
        (ClosureFormat.TOOL, '<tool_call>\n{"a":', '<tool_call>\n{"a":1}</tool_call>', "}</tool_call>"),
    ],
)
def test_structure_closure_scores_a_deeply_nested_reply_zero(structure_format, prefix, expected, closer):
    spec = StructureClosureSpec(prefix, expected, structure_format)
    grade = grade_candidate(spec, "[" * 100_000 + "]" * 100_000 + closer, {})
    assert (grade.status, grade.reward, grade.detail["syntax_complete"]) == (Status.SCORED, 0.0, False)


def test_structure_closure_task_depth_limit():
    depth = MAX_JSON_DEPTH
    at_limit = StructureClosureSpec("[" * depth, "[" * depth + "]" * depth, ClosureFormat.JSON)
    assert grade_candidate(at_limit, "]" * depth, {}).reward == 1.0
    past_limit = StructureClosureSpec("[" * (depth + 1), "[" * (depth + 1) + "]" * (depth + 1), ClosureFormat.JSON)
    assert grade_candidate(past_limit, "]" * (depth + 1), {}).status == Status.INVALID_TASK


def test_structure_closure_file_grading_keeps_the_reasoning_continuation(tmp_path):
    spec = StructureClosureSpec("<|start_think|>A", "<|start_think|>Answer.<|end_think|>", ClosureFormat.REASONING)
    (tmp_path / "answer.txt").write_text("nswer.<|end_think|>")
    reward = grade_structure_closure.grade(spec, tmp_path, tmp_path)
    assert (reward.status, reward.reward) == (Status.SCORED, 1.0)
