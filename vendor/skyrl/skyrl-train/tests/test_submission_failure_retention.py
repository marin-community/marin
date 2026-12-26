# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Submission-failure evidence survives SkyRL projection and retention serialization."""

from copy import deepcopy

import pytest
from omegaconf import OmegaConf
from skyrl_gym.verification import VerificationStatus
from taskcompendium.grading_result import GradeResult, Outcome

from skyrl_train.json_serialization import to_jsonable
from skyrl_train.rollouts.task_projections import WholeTaskProjection, verification_result
from skyrl_train.rollouts.training_record import TrainingRollout
from skyrl_train.trajectory_runners.types import BatchMetadata, TaskRequestBatch, TrajectoryID
from tests.cpu.task_specs import lowered_task, task_input, text_task


class _Tokenizer:
    eos_token_id = 9

    def decode(self, token_ids, skip_special_tokens):
        return "answer"


@pytest.mark.parametrize(
    ("error", "extra_diagnostics", "expected_diagnostics"),
    [
        ("Empty text submission", {}, {"grade_status": "submission_failure", "grade_error": "Empty text submission"}),
        (None, {}, {"grade_status": "submission_failure"}),
        (
            "Duplicate finish call",
            {"exit_code": 1},
            {"exit_code": 1, "grade_status": "submission_failure", "grade_error": "Duplicate finish call"},
        ),
        (
            "ignored when preset",
            {"grade_error": "caller explanation", "grade_status": "graded"},
            {"grade_error": "caller explanation", "grade_status": "graded"},
        ),
    ],
)
def test_verification_result_preserves_submission_failure_explanation(error, extra_diagnostics, expected_diagnostics):
    diagnostics = deepcopy(extra_diagnostics)
    grade = GradeResult(Outcome.SUBMISSION_FAILURE, 0.0, error, diagnostics=diagnostics)
    original = deepcopy(diagnostics)
    result = verification_result(grade)

    assert result.status is VerificationStatus.VERIFIED
    assert result.score == 0.0
    assert result.reason is None
    assert dict(result.diagnostics) == expected_diagnostics
    assert grade.diagnostics == original


def _project_submission_failure_batch():
    request = TaskRequestBatch(
        rows=(task_input(lowered_task(text_task())),),
        trajectory_ids=(TrajectoryID("task", 0),),
        batch_metadata=BatchMetadata(global_step=5, training_phase="train"),
    )
    rollout = TrainingRollout(
        task_id="task",
        messages=(),
        prompt_token_ids=(3,),
        response_token_ids=(4,),
        loss_mask=(1,),
        logprobs=None,
        grade=GradeResult(Outcome.SUBMISSION_FAILURE, 0.0, "Empty text submission"),
        stop_reason="length",
    )
    projection = WholeTaskProjection(
        runner_config=OmegaConf.create({"apply_overlong_filtering": False, "sampling_params": {"logprobs": None}}),
        tokenizer=_Tokenizer(),
    )
    return projection.project((rollout,), request)


def test_submission_failure_explanation_survives_retained_trajectory():
    batch = _project_submission_failure_batch()
    verification = to_jsonable(batch["verification_results"][0])

    assert verification["status"] == "verified"
    assert verification["score"] == 0.0
    assert verification["reason"] is None
    assert verification["diagnostics"] == {
        "grade_status": "submission_failure",
        "grade_error": "Empty text submission",
    }
    assert batch["rewards"] == [0.0]
    assert batch["exclude_from_baseline"] == [False]
    assert batch["loss_masks"] == [[1]]