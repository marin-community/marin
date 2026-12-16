# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Structural diagnostics survive projection and charge only failed sampled tokens."""

from dataclasses import asdict

import pytest
from rolloutengine.models import ModelTurn
from skyrl_gym.verification import VerificationResult
from verifyit.closure_compiler import FailureClass, Layer, StructuralViolation

from skyrl_train.rollouts.task_projections import _attach_structural_violations
from skyrl_train.rollouts.training_record import (
    TrainingRollout,
    TrainingStep,
    TrainingTransition,
)
from skyrl_train.trajectory_runners.trajectory_processing import (
    concatenate_trajectory_batches,
)
from skyrl_train.trajectory_runners.trajectory_reward_shaping import (
    refresh_trajectory_reward_shaping_metrics,
    shape_trajectory_rewards,
)
from skyrl_train.config.closure_compiler import ClosureCompilerConfig


def test_failed_multiturn_trajectory_shares_one_cap_and_preserves_task_rewards():
    error = StructuralViolation(
        FailureClass.SCHEMA, Layer.SCHEMA, "type", 0, raw_json=True, token_index=1
    )
    batch = {
        "response_ids": [[7, 8], [9, 10], [11, 12]],
        "loss_masks": [[1, 1], [1, 1], [1, 1]],
        "rewards": [0.0, 0.3, 1.0],
        "verification_results": [
            None,
            VerificationResult.verified(0.3, passed=False),
            VerificationResult.verified(1.0, passed=True),
        ],
        "is_last_step": [False, True, True],
        "closure_violations": [[error] * 4, [error] * 4, [error] * 4],
    }
    shape_trajectory_rewards(
        batch,
        {"enabled": True, "closure_compiler": {"enabled": True, "max_penalty": 0.6}},
    )
    assert batch["loop_advantages"] == [
        [0, pytest.approx(-0.3)],
        [0, pytest.approx(-0.3)],
        [0, 0],
    ]
    assert batch["rewards"] == batch["unshaped_rewards"] == [0.0, 0.3, 1.0]
    assert batch["closure_advantages"] == batch["loop_advantages"]
    assert (
        batch["rollout_metrics"]["generate/reward_shaping/closure_compiler/class_3"]
        == 12
    )
    assert (
        batch["rollout_metrics"]["generate/reward_shaping/closure_compiler/class_4"]
        == 12
    )


    refresh_trajectory_reward_shaping_metrics(batch)
    assert batch["loop_advantages"] == [[0, pytest.approx(-0.3)], [0, pytest.approx(-0.3)], [0, 0]]
    assert batch["rollout_metrics"]["generate/reward_shaping/loop_advantage_mean"] == 0.0


def test_projection_offsets_each_turn_and_batch_concatenation_preserves_evidence():
    error = StructuralViolation(
        FailureClass.STRAY, Layer.MARKUP, "stray_close", 0, token_index=0
    )
    turn = ModelTurn(
        message={"role": "assistant", "content": "</think>"},
        prompt_token_ids=(1,),
        response_token_ids=(2,),
        logprobs=None,
        stop_reason="stop",
        metadata={"closure_violations": [asdict(error)]},
    )
    row = TrainingRollout(
        task_id="fixture",
        messages=(),
        prompt_token_ids=(1,),
        response_token_ids=(2, 3, 2),
        loss_mask=(1, 0, 1),
        logprobs=None,
        grade=None,
        stop_reason="stop",
        steps=(
            TrainingStep(turn, TrainingTransition(done=False), 0, ()),
            TrainingStep(turn, TrainingTransition(done=True), 2, ()),
        ),
    )
    batch = {
        "prompt_token_ids": [[1]],
        "response_ids": [[2, 3, 2]],
        "loss_masks": [[1, 0, 1]],
        "rewards": [0.0],
    }
    _attach_structural_violations(batch, [row], [True])
    assert [item.token_index for item in batch["closure_violations"][0]] == [0, 2]
    merged = concatenate_trajectory_batches(
        [
            batch,
            {
                "prompt_token_ids": [[1]],
                "response_ids": [[2]],
                "loss_masks": [[1]],
                "rewards": [1.0],
            },
        ]
    )
    shape_trajectory_rewards(
        merged, {"enabled": True, "closure_compiler": {"enabled": True}}
    )
    assert merged["loop_advantages"] == [[-0.1, 0, -0.1], [0]]


def test_compiler_charge_rejects_an_observation_token_instead_of_shifting_credit():
    error = StructuralViolation(
        FailureClass.UNCLOSED, Layer.JSON, "json_syntax", 0, token_index=1
    )
    batch = {
        "response_ids": [[2, 3, 4]],
        "loss_masks": [[1, 0, 1]],
        "rewards": [0.0],
        "closure_violations": [[error]],
    }
    with pytest.raises(ValueError, match="sampled, unmasked"):
        shape_trajectory_rewards(
            batch, {"enabled": True, "closure_compiler": {"enabled": True}}
        )


class _ReplayTokenizer:
    def decode(self, token_ids, *, skip_special_tokens):
        return "".join(chr(token) for token in token_ids)


def test_replay_separates_passed_false_positives_and_unlocalizable_historical_mass():
    # The replay helpers live in the Marin experiments tree; the packaging leg installs only
    # the SkyRL wheel, so this check skips there rather than failing collection.
    replay_module = pytest.importorskip("experiments.post_training.closure_replay")
    ReplayTrajectory, ReplayTurn, replay = (
        replay_module.ReplayTrajectory,
        replay_module.ReplayTurn,
        replay_module.replay,
    )
    text = '{"keystrokes":17}'
    schema = {"type": "object", "properties": {"keystrokes": {"type": "string"}}}
    sampled = tuple(map(ord, text))
    turn = ReplayTurn(text, sampled, "stop", (), schema)
    historical = ReplayTurn(text, (), "stop", (), schema)
    report = replay(iter((ReplayTrajectory("fail", False, (turn,)), ReplayTrajectory("pass", True, (turn,)), ReplayTrajectory("historical", False, (historical,)))), _ReplayTokenizer(), ClosureCompilerConfig(enabled=True))
    assert report["counts"] == {"failed": {"3": 2, "4": 2}, "passed": {"3": 1, "4": 1}, "unknown": {}}
    assert [row["realized_penalty"] for row in report["trajectories"]] == [0.15, 0.0, 0.0]
    assert [row["localized_violations"] for row in report["trajectories"]] == [1, 1, 0]
