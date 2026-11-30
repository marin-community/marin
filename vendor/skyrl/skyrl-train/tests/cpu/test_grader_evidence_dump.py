"""Grader evidence must survive into the verification record and eval dump (#12518)."""

import json

from skyrl_gym.verification import VerificationStatus
from skyrl_train.rollouts.task_projections import verification_result
from skyrl_train.utils.trainer_utils import dump_per_dataset_eval_results
from taskcompendium.grading_result import GradingFailure, GradeResult, Outcome


class _Tokenizer:
    """Minimal decode stub: dump rows only need deterministic text back."""

    def decode(self, token_ids):
        return " ".join(str(token) for token in token_ids)


def test_runtime_error_projects_typed_failure_and_captured_stderr():
    grade = GradeResult(
        Outcome.INFRA_ERROR,
        None,
        "Grader command failed: exited, exit=1",
        diagnostics={
            "stdout": "grading polaris row\n",
            "stderr": "Traceback (most recent call last):\n  ...\nValueError: bad reference\n",
            "exit_code": 1,
            "stdout_truncated": False,
            "stderr_truncated": False,
        },
        failure=GradingFailure.EXECUTION,
    )
    result = verification_result(grade)
    assert result.status is VerificationStatus.ERROR
    assert result.reason == "Grader command failed: exited, exit=1"
    assert result.diagnostics["grading_failure"] == "execution"
    assert result.diagnostics["exit_code"] == 1
    assert "ValueError: bad reference" in result.diagnostics["stderr"]
    assert "stdout" in result.diagnostics and "stdout_truncated" in result.diagnostics


def test_verified_row_carries_verifier_reason_and_populated_passed():
    grade = GradeResult(
        Outcome.GRADED,
        0.0,
        detail={"reason": "empty_candidate"},
        diagnostics={"agent": "ns_tools_simple_agent"},
    )
    result = verification_result(grade)
    assert result.status is VerificationStatus.VERIFIED
    assert result.passed is False
    assert result.diagnostics["verifier_detail"] == {"reason": "empty_candidate"}
    # Existing grader diagnostics survive the projection.
    assert result.diagnostics["agent"] == "ns_tools_simple_agent"


def test_full_score_verdict_without_explicit_passed_is_a_pass():
    grade = GradeResult(Outcome.GRADED, 1.0, detail={"reason": "exact_match"})
    result = verification_result(grade)
    assert result.status is VerificationStatus.VERIFIED
    assert result.passed is True


def test_explicit_partial_score_within_wider_bounds_is_not_a_pass():
    # GenRM-style bounded verdicts (1-5) must not count every score as a pass.
    grade = GradeResult(Outcome.GRADED, 3.0, score_min=1.0, score_max=5.0)
    result = verification_result(grade)
    assert result.passed is False


def test_explicit_grader_passed_is_preserved():
    grade = GradeResult(Outcome.GRADED, 0.0, passed=True)
    result = verification_result(grade)
    assert result.passed is True
    partial = GradeResult(Outcome.GRADED, 0.5, passed=False)
    assert verification_result(partial).passed is False


def test_dump_keeps_bounded_grader_evidence(tmp_path):
    grade = GradeResult(
        Outcome.INFRA_ERROR,
        None,
        "Grader command failed: exited, exit=1",
        diagnostics={
            "stdout": "partial output",
            "stderr": "Traceback ... ValueError: bad reference",
            "exit_code": 1,
            "stdout_truncated": False,
            "stderr_truncated": True,
            "provider_status_code": 429,
            # Unbounded keys stay out of the dump.
            "grader_reference": "s3://private/references/polaris.json",
        },
        failure=GradingFailure.EXECUTION,
    )
    verification = verification_result(grade)
    trajectory_batch = {
        "prompt_token_ids": [[1]],
        "response_ids": [[2]],
        "rewards": [0.0],
        "verification_results": [verification],
    }
    dump_per_dataset_eval_results(
        str(tmp_path),
        _Tokenizer(),
        trajectory_batch,
        ["POLARIS-Project/Polaris-Dataset-53K"],
        ["polaris"],
        {"eval/all/avg_score": 0.0},
        ["uid-151"],
        attempt_id="attempt",
        step=50,
        ordinals=[0],
    )
    dumped = [
        json.loads(line)
        for line in (tmp_path / "POLARIS-Project_Polaris-Dataset-53K.jsonl").read_text().splitlines()
    ]
    (row,) = dumped
    diagnostics = row["verification"]["diagnostics"]
    assert diagnostics["stderr"] == "Traceback ... ValueError: bad reference"
    assert diagnostics["exit_code"] == 1
    assert diagnostics["stderr_truncated"] is True
    assert diagnostics["grading_failure"] == "execution"
    assert "grader_reference" not in diagnostics
    assert "provider_status_code" in diagnostics
    assert (tmp_path / "aggregated_results.jsonl").exists()


def test_dump_keeps_verifier_reason_on_verified_rows(tmp_path):
    grade = GradeResult(Outcome.GRADED, 0.0, detail={"reason": "empty_candidate"})
    trajectory_batch = {
        "prompt_token_ids": [[1]],
        "response_ids": [[2]],
        "rewards": [0.0],
        "verification_results": [verification_result(grade)],
    }
    dump_per_dataset_eval_results(
        str(tmp_path),
        _Tokenizer(),
        trajectory_batch,
        ["source"],
        ["env"],
        {},
        ["uid-1"],
        attempt_id="attempt",
        step=50,
        ordinals=[0],
    )
    (row,) = [
        json.loads(line) for line in (tmp_path / "source.jsonl").read_text().splitlines()
    ]
    assert row["verification"]["passed"] is False
    assert row["verification"]["diagnostics"]["verifier_detail"] == {"reason": "empty_candidate"}
