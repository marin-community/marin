# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The format_regex mode scores by matching format lines and fails closed on bad specifications."""

import pytest
from verifyit.candidate import grade_candidate
from verifyit.grade import InvalidTask, Status
from verifyit.grade import grade as dispatch
from verifyit.modes import grade_format_regex
from verifyit.spec import EmptyOutputPolicy, FormatRegexSpec


def verdict(answer: str, patterns: tuple[str, ...] = (r"^- .+",), min_matches: int = 1):
    return grade_format_regex.grade_format_regex_candidate(FormatRegexSpec(patterns, min_matches), answer)


def test_prompt_compliant_format_lines_pass():
    result = verdict("- apples\n- pears\n- plums")
    assert (result.reward, result.detail["reason"], result.detail["matching_lines"]) == (1.0, "format_match", 3)


def test_a_prompt_compliant_format_line_passes_when_one_match_is_required():
    result = verdict("Here is the answer:\n- apples")
    assert (result.reward, result.detail["reason"]) == (1.0, "format_match")


def test_a_plain_answer_without_the_format_scores_zero():
    result = verdict("The answer is apples, pears and plums.")
    assert (result.reward, result.detail["reason"], result.detail["matching_lines"]) == (
        0.0,
        "no_format_match",
        0,
    )


def test_each_declared_pattern_can_contribute_a_matching_line():
    patterns = (r"^#{1,4}\s+.+", r"^- .+")
    result = verdict("# Heading\n- item", patterns=patterns, min_matches=2)
    assert (result.reward, result.detail["matching_lines"]) == (1.0, 2)
    assert verdict("- item", patterns=patterns, min_matches=2).reward == 0.0
    assert verdict("# Heading", patterns=patterns, min_matches=2).reward == 0.0


def test_the_threshold_counts_distinct_lines_once():
    result = verdict("- item", patterns=(r"^- \*\*.+\*\*", r"^- .+"), min_matches=1)
    assert result.reward == 1.0
    result = verdict("- **bold** item", patterns=(r"^- \*\*.+\*\*", r"^- .+"), min_matches=2)
    assert (result.reward, result.detail["matching_lines"]) == (0.0, 1)


@pytest.mark.parametrize("answer", ("", "   \n\t"))
def test_blank_answers_score_zero(answer):
    result = verdict(answer)
    assert (result.reward, result.detail["reason"]) == (0.0, "no_answer")


@pytest.mark.parametrize(
    "spec, reason",
    [
        (FormatRegexSpec(()), "malformed_verifier_data"),
        (FormatRegexSpec(("",)), "malformed_verifier_data"),
        (FormatRegexSpec(("[",)), "malformed_verifier_data"),
        (FormatRegexSpec((".*",)), "malformed_verifier_data"),
        (FormatRegexSpec((r"^- .+",), 0), "malformed_verifier_data"),
        (FormatRegexSpec((r"^- .+",), True), "malformed_verifier_data"),
    ],
)
def test_a_declaration_the_mode_cannot_read_is_an_invalid_task(spec, reason):
    with pytest.raises(InvalidTask, match=reason):
        grade_format_regex.validate_format_regex(spec)
    assert grade_candidate(spec, "- item", {}).status is Status.INVALID_TASK


def test_the_mode_reads_the_answer_file_and_scores_a_missing_one_zero(tmp_path):
    spec = FormatRegexSpec((r"^- .+",))
    assert dispatch(spec, tmp_path, tmp_path).detail == {"reason": "no_output"}
    (tmp_path / "answer.txt").write_text("- item\n- another")
    assert dispatch(spec, tmp_path, tmp_path).reward == 1.0


def test_a_present_empty_answer_passes_to_the_contract_when_declared():
    grading = FormatRegexSpec((r"^- .+",), empty_output=EmptyOutputPolicy.GRADE)
    assert grade_candidate(grading, "", {}).detail["reason"] == "no_answer"
