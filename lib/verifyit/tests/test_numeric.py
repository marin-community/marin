# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

import pytest
from verifyit.candidate import grade_candidate
from verifyit.grade import Status, negative_candidate
from verifyit.grade import grade as dispatch
from verifyit.modes import grade_math
from verifyit.spec import NumericSpec, NumericWrapper, parse_spec, render_spec, spec_from_table


def _answer(workspace: Path, text: str) -> None:
    (workspace / "answer.txt").write_text(text)


@pytest.mark.parametrize(
    "expected,text,reward",
    [
        ("42", "42", 1),
        ("42", "The answer is 42.\n", 1),
        ("42", "My calculation gives 42.", 1),
        ("42", "43", 0),
        ("-1234.5", "Answer: -1,234.5", 1),
        ("6.02e23", "6.02e23", 1),
        ("0.5", ".5", 1),
        ("12", "First I guessed 7, then 9.\nThe answer is 12", 1),
        ("42", r"\boxed{42}" + "\nchecked against 999 samples", 1),
        ("999", r"\boxed{42}" + "\nchecked against 999 samples", 0),
        ("1/2", "1/2", 1),
        ("1/2", "The result is 1 / 2.", 1),
        ("1/2", "0.5", 1),
        ("1", ("1" + ",000" * 1365) + " / " + ("1" + ",000" * 1365), 1),
        ("2", "1/2", 0),
        ("1000", "1,000", 1),
        ("3/10", "0.3", 1),
        ("3/10", "Approximately 3e-1 units", 1),
        ("9007199254740993", "9007199254740993", 1),
        ("9007199254740993", "9007199254740992", 0),
        (str(10**400), str(10**400), 1),
        (str(10**400), str(10**400 + 1), 0),
    ],
)
def test_numeric_file_and_candidate_paths_grade_the_same_exact_value(tmp_path, expected, text, reward):
    spec = parse_spec(render_spec(NumericSpec(expected, tolerance_abs=0.0, tolerance_rel=0.0)))
    _answer(tmp_path, text)
    direct = grade_candidate(spec, text, {})
    file_result = grade_math.grade(spec, tmp_path, tmp_path)
    assert (direct.status, direct.reward) == (Status.SCORED, reward)
    assert file_result == direct
    json.dumps(direct.detail, allow_nan=False)


@pytest.mark.parametrize(
    "spec,text,reward",
    [
        (NumericSpec("3.14159", tolerance_abs=0.0, tolerance_rel=0.0), "3.1416", 0),
        (NumericSpec("3.14159", tolerance_abs=1e-3, tolerance_rel=0.0), "3.1416", 1),
        (NumericSpec("3.14159", tolerance_abs=1e-3, tolerance_rel=0.0), "3.2", 0),
        (NumericSpec("1e6", tolerance_abs=0.0, tolerance_rel=1e-5), "1000001", 1),
        (NumericSpec("1e6", tolerance_abs=0.0, tolerance_rel=1e-5), "1000100", 0),
        (NumericSpec("0.3", tolerance_abs=0.01, tolerance_rel=0.0), "0.31", 1),
        (NumericSpec("0.3", tolerance_abs=0.01, tolerance_rel=0.0), "0.31000000000000001", 0),
        (NumericSpec("1/3", tolerance_abs=0.0003333333333333334, tolerance_rel=0.0), "0.333", 1),
        (NumericSpec("1/3", tolerance_abs=0.0003333333333333333, tolerance_rel=0.0), "0.333", 0),
        (NumericSpec("1/3", tolerance_abs=0.0, tolerance_rel=0.0), "0.333", 0),
        (NumericSpec("1e3000", tolerance_abs=0.0, tolerance_rel=1.0), "0", 1),
    ],
)
def test_numeric_explicit_tolerances_bound_exact_differences(tmp_path, spec, text, reward):
    _answer(tmp_path, text)
    assert grade_math.grade(spec, tmp_path, tmp_path).reward == reward
    direct = grade_candidate(spec, text, {})
    assert direct.reward == reward
    json.dumps(direct.detail, allow_nan=False)


@pytest.mark.parametrize(
    "text",
    [
        "not a number",
        "",
        "  \n",
        "12 or 13",
        "2 + 2",
        "1,00",
        "Answer: 1,00 then 42",
        "Answer: 42 then 1,00",
        "Answer: 1efoo then 42",
        "Result: 1efoo",
        "Result: value42",
        "1/0",
        "nan",
        "inf",
        "0.2+0.1",
        "1e999999999",
        r"\boxed{42}" + "\n" + r"\boxed{",
        r"\boxed{42}" + "\n" + r"\boxed{}",
    ],
)
def test_malformed_numeric_submission_cannot_expose_a_partial_value(tmp_path, text):
    spec = NumericSpec("42", tolerance_abs=0.0, tolerance_rel=0.0)
    _answer(tmp_path, text)
    for result in (grade_math.grade(spec, tmp_path, tmp_path), grade_candidate(spec, text, {})):
        assert (result.status, result.reward) == (Status.SCORED, 0)
        assert "extracted" not in result.detail


def test_numeric_negative_candidate_exceeds_the_configured_tolerance(tmp_path):
    spec = NumericSpec("42", tolerance_abs=2.0, tolerance_rel=0.0)
    candidate = negative_candidate(spec)
    assert candidate is not None
    _answer(tmp_path, candidate)
    assert grade_math.grade(spec, tmp_path, tmp_path).reward == 0


@pytest.mark.parametrize(
    "expected,absolute,relative", [("nan", 0.0, 0.0), ("1/0", 0.0, 0.0), ("42", -1.0, 0.0), ("42", 0.0, float("inf"))]
)
def test_invalid_private_numeric_contract_is_checked_before_malformed_candidate(tmp_path, expected, absolute, relative):
    spec = NumericSpec(expected, tolerance_abs=absolute, tolerance_rel=relative)
    _answer(tmp_path, "not a number")
    assert dispatch(spec, tmp_path, tmp_path).status == Status.INVALID_TASK
    assert grade_candidate(spec, "not a number", {}).status == Status.INVALID_TASK


@pytest.mark.parametrize(
    "expected,candidate,tolerance,reward",
    [
        (0.3, 0.2 + 0.1, 0.0, 0),
        (0.3, 0.2 + 0.1, 1e-15, 1),
        (1.0, 1.01, 0.01, 0),
        (0.01, 0.02, 0.01, 1),
        (1e308, -1e308, 0.01, 0),
    ],
)
def test_float_numeric_grader_preserves_binary_subtraction(expected, candidate, tolerance, reward):
    result = grade_math.grade_numeric_candidate_float(expected, candidate, tolerance_abs=tolerance)
    assert (result.status, result.reward) == (Status.SCORED, reward)
    assert result.detail == {"extracted": candidate, "expected": expected}


@pytest.mark.parametrize(
    ("text", "reward"),
    [
        ("((42))", 1),
        ("\n ((42)) \n", 1),
        ("((43))", 0),
        ("((42)) and ((43))", 0),
    ],
)
def test_parenthesized_answer_is_read_as_the_value(text, reward, tmp_path):
    _answer(tmp_path, text)
    spec = NumericSpec("42", tolerance_abs=0, tolerance_rel=0)
    assert dispatch(spec, tmp_path, tmp_path).reward == reward


@pytest.mark.parametrize(
    ("expected", "text", "rounding", "reward"),
    [
        ("3", "2.6", 0, 1),
        ("3", "3.4", 0, 1),
        ("3", "2.4", 0, 0),
        ("1.24", "1.244", 2, 1),
        ("1.24", "1.246", 2, 0),
        # Midpoints round to even, like Python's round().
        ("2", "2.5", 0, 1),
        ("4", "3.5", 0, 1),
        ("1.24", "1.245", 2, 1),
        ("1.24", "1.235", 2, 1),
    ],
)
def test_rounding_is_applied_to_the_candidate_before_comparison(expected, text, rounding, reward, tmp_path):
    _answer(tmp_path, text)
    spec = NumericSpec(expected, tolerance_abs=0, tolerance_rel=0, rounding=rounding)
    assert dispatch(spec, tmp_path, tmp_path).reward == reward


def test_the_verdict_keeps_the_value_the_reply_stated(tmp_path):
    _answer(tmp_path, "2.6")
    spec = NumericSpec("3", tolerance_abs=0, tolerance_rel=0, rounding=0)
    verdict = dispatch(spec, tmp_path, tmp_path)
    assert verdict.detail["extracted"] == "13/5"
    assert verdict.detail["rounded"] == "3"


def test_a_reference_that_rounding_would_change_is_an_invalid_task(tmp_path):
    _answer(tmp_path, "3")
    spec = NumericSpec("2.5", tolerance_abs=0, tolerance_rel=0, rounding=0)
    verdict = dispatch(spec, tmp_path, tmp_path)
    assert (verdict.status, verdict.reward) == (Status.INVALID_TASK, 0.0)


@pytest.mark.parametrize("rounding", [True, "2", 1.5])
def test_a_rounding_value_that_is_not_an_integer_is_rejected_by_the_table(rounding):
    with pytest.raises(ValueError, match="rounding"):
        spec_from_table({"mode": "numeric", "expected": "3", "rounding": rounding})


@pytest.mark.parametrize("rounding", [True, -1, 16, 1.5])
def test_rounding_outside_the_supported_range_is_an_invalid_task(rounding, tmp_path):
    _answer(tmp_path, "42")
    spec = NumericSpec("42", tolerance_abs=0, tolerance_rel=0, rounding=rounding)
    assert dispatch(spec, tmp_path, tmp_path).status == Status.INVALID_TASK


@pytest.mark.parametrize(
    ("wrapper", "text", "reward"),
    [
        (NumericWrapper.BOX, r"\boxed{42}", 1),
        (NumericWrapper.BOX, "42", 0),
        (NumericWrapper.BOX, "((42))", 0),
        (NumericWrapper.DOUBLE_PAREN, "((42))", 1),
        (NumericWrapper.DOUBLE_PAREN, r"\boxed{42}", 0),
        (NumericWrapper.DOUBLE_PAREN, "42", 0),
        (NumericWrapper.ANY, "42", 1),
    ],
)
def test_a_required_wrapper_is_part_of_the_numeric_contract(tmp_path, wrapper, text, reward):
    workspace = tmp_path / "app"
    workspace.mkdir()
    _answer(workspace, text)
    spec = NumericSpec("42", tolerance_abs=0.0, tolerance_rel=0.0, wrapper=wrapper)
    assert dispatch(spec, tmp_path, workspace).reward == reward


def test_a_required_wrapper_round_trips():
    spec = NumericSpec("42", tolerance_abs=0.0, tolerance_rel=0.0, wrapper=NumericWrapper.DOUBLE_PAREN)
    assert parse_spec(render_spec(spec)) == spec


@pytest.mark.parametrize(
    "expected,candidate,scale,want",
    [
        ("-4.95861", "-5.95", 3.0, 0.8436),
        ("10.0", "10.0", 3.0, 1.0),
        ("10.0", "11.0", 3.0, 0.9566),
        ("10.0", "15.0", 3.0, 0.4251),
        ("10.0", "20.0", 3.0, 0.0993),
        ("0", "0.5", 3.0, 0.4251),
        ("1.0", "1e9", 3.0, 0.0),
        # A tiny but nonzero reference keeps the relative branch, and a huge literal keeps an exact error.
        ("1e-1000", "0", 3.0, 0.0993),
        ("1.0", "1e3000", 3.0, 0.0),
    ],
)
def test_numeric_sech_scale_matches_envcommons_adme(tmp_path, expected, candidate, scale, want):
    spec = NumericSpec(expected, tolerance_abs=0.0, tolerance_rel=0.0, sech_scale=scale)
    _answer(tmp_path, candidate)
    result = dispatch(spec, tmp_path, tmp_path)
    assert result.status == Status.SCORED
    assert result.reward == pytest.approx(want, abs=1e-6)


@pytest.mark.parametrize("expected", ["42", "0", "1e-1000", "1e3000"])
def test_numeric_sech_scale_negative_candidate_scores_zero(tmp_path, expected):
    spec = NumericSpec(expected, tolerance_abs=0.0, tolerance_rel=0.0, sech_scale=3.0)
    candidate = negative_candidate(spec)
    assert candidate is not None
    _answer(tmp_path, candidate)
    assert grade_math.grade(spec, tmp_path, tmp_path).reward == 0


@pytest.mark.parametrize("scale", [1e-308, 5e-324, 1e308])
def test_numeric_sech_scale_negative_candidate_survives_extreme_scales(scale):
    spec = NumericSpec("42", tolerance_abs=0.0, tolerance_rel=0.0, sech_scale=scale)
    candidate = negative_candidate(spec)

    assert candidate is not None


@pytest.mark.parametrize("bad_scale", [0.0, -3.0, float("inf"), float("nan")])
def test_numeric_sech_scale_rejects_nonpositive_or_nonfinite(tmp_path, bad_scale):
    spec = NumericSpec("1.0", tolerance_abs=0.0, tolerance_rel=0.0, sech_scale=bad_scale)
    _answer(tmp_path, "1.0")
    assert dispatch(spec, tmp_path, tmp_path).status == Status.INVALID_TASK
