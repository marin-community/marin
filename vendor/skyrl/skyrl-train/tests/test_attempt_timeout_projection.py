# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import numpy as np
import pytest
from omegaconf import OmegaConf
from rigging.task_errors import ErrorCategory, ErrorIdentity, TRIAL_TIMEOUT_ERROR
from rolloutengine.models import ModelTurn, RolloutOperation
from skyrl_train.rollouts.task_projections import WholeTaskProjection
from skyrl_train.rollouts.training_record import TrainingRollout, TrainingStep, TrainingTransition
from skyrl_train.task_error_handling import ErrorHandlingConfig
from skyrl_train.task_errors import TIMED_OUT_DIAGNOSTIC
from skyrl_train.trajectory_runners.types import JUDGE_TIMEOUT_LOSS_MASKS_KEY, ROUTED_EXPERTS_KEY, TaskRequestBatch
from taskcompendium.grading_result import GradeResult, Outcome

from tests.cpu.task_specs import lowered_task, task_input, text_task


@pytest.mark.parametrize("evidence", ["aligned", "router_aligned", "no_logprobs", "no_trainable_tokens", "router_missing"])
def test_attempt_timeout_only_offers_safe_tokens_to_loop_judge(evidence):
    handling = ErrorHandlingConfig(
        enable_error_classification=True,
        mask_exceptions=frozenset({TRIAL_TIMEOUT_ERROR}),
    )
    config = OmegaConf.merge(
        {"apply_overlong_filtering": False},
        {
            "sampling_params": {"logprobs": 0},
            "loop_judge": {"enabled": True, "judge_masked_timeouts": True},
            "engine_init_kwargs": {"enable_return_routed_experts": evidence in {"router_aligned", "router_missing"}},
        },
    )
    steps = ()
    if evidence == "router_aligned":
        turn = ModelTurn(
            message={"role": "assistant", "content": "Partial response"},
            prompt_token_ids=(1,),
            response_token_ids=(2, 3),
            logprobs=(-0.1, -0.2),
            stop_reason="stop",
            metadata={ROUTED_EXPERTS_KEY: np.ones((2, 1, 1), dtype=np.int32)},
        )
        steps = (TrainingStep(turn, TrainingTransition(done=False), response_end=1, message_index=0),)
    rollout = TrainingRollout(
        task_id="fixture",
        messages=({"role": "assistant", "content": "Partial response"},),
        prompt_token_ids=(1,),
        response_token_ids=(2, 3),
        stop_reason="error",
        steps=steps,
        grade=GradeResult(Outcome.UNAVAILABLE, None),
        logprobs=None if evidence == "no_logprobs" else (-0.1, -0.2),
        loss_mask=(0, 0) if evidence == "no_trainable_tokens" else (1, 1),
        failure=ErrorIdentity(
            exception_type=TRIAL_TIMEOUT_ERROR,
            category=ErrorCategory.INFRASTRUCTURE,
            operation=RolloutOperation.ATTEMPT.value,
            diagnostics={TIMED_OUT_DIAGNOSTIC: True},
        ),
    )
    projection = WholeTaskProjection(config, SimpleNamespace(eos_token_id=99), error_handling=handling)
    request = TaskRequestBatch(rows=(task_input(lowered_task(text_task())),))
    batch = projection.project([rollout], request)

    assert batch[JUDGE_TIMEOUT_LOSS_MASKS_KEY] == [[1, 1] if evidence in {"aligned", "router_aligned"} else None]
    assert batch["loss_masks"] == [[0, 0]]
    assert batch["exclude_from_baseline"] == [True]
    assert batch["verification_results"][0].score is None
