import json
from dataclasses import replace

import pytest
from rolloutengine.models import ConversationRecord, ModelTurn, RolloutStep, Transition
from skyrl_gym.verification import VerificationResult
from taskcompendium.grading_result import GradeResult, Outcome

from skyrl_train.evaluate import _calculate_eval_metrics, prompt_exposure_metrics
from skyrl_train.batch_sampling import filter_trajectory_batch
from skyrl_train.task_inputs import TrajectoryMetadata
from skyrl_train.rollouts.task_projections import episode_statistics
from skyrl_train.rollouts.training_record import TrainingRollout
from skyrl_train.trajectory_runners.trajectory_processing import concatenate_trajectory_batches
from skyrl_train.checkpoint_listing import cleanup_old_checkpoints
from skyrl_train.utils.trainer_utils import calculate_per_dataset_metrics


def test_checkpoint_retention_keeps_latest_three_and_selected_best(tmp_path):
    for step in range(1, 7):
        checkpoint = tmp_path / f"global_step_{step}"
        checkpoint.mkdir()
        (checkpoint / "weights").write_text(str(step))
    cleanup_old_checkpoints(str(tmp_path), 3, protected_steps={2})
    assert {path.name for path in tmp_path.iterdir()} == {
        "global_step_2", "global_step_4", "global_step_5", "global_step_6"
    }


def test_masked_verifier_pass_is_raw_only_and_episode_tokens_survive_concatenation():
    def batch(excluded, tokens):
        return {
            "prompt_token_ids": [[1]],
            "response_ids": [[7] * 24],
            "loss_masks": [[0] * 24],
            "rewards": [0.0 if excluded else 1.0],
            "unshaped_rewards": [1.0],
            "exclude_from_baseline": [excluded],
            "verification_results": [VerificationResult.verified(1.0, passed=True)],
            "stop_reasons": ["max_turns" if excluded else "stop"],
            "episode_statistics": [
                {"generated_tokens": tokens, "assistant_turns": 128, "tool_calls": 128, "conversations": 128}
            ],
        }

    joined = concatenate_trajectory_batches([batch(True, 3138), batch(False, 4000)])
    assert joined["rollout_metrics"]["generate/avg_num_tokens"] == 3569
    assert joined["rollout_metrics"]["generate/optimized_avg_num_tokens"] == 24
    metrics = _calculate_eval_metrics(joined, ["failed", "healthy"], ["SWE", "SWE"], 1)
    assert metrics["eval/all/pass_at_1"] == 1.0
    assert metrics["eval/all/raw_verifier_pass_at_1"] == 1.0
    assert metrics["eval/all/num_scored"] == 1
    assert metrics["eval/all/verifier_score_coverage"] == 0.5
    assert metrics["eval/all/response_tokens"] == 7138
    assert metrics["eval/all/optimized_response_tokens"] == 48
    assert metrics["eval/all/assistant_turns"] == 256
    assert metrics["eval/SWE/pass_at_1"] == 1.0
    assert metrics["eval/SWE/avg_score"] == 1.0
    assert metrics["eval/SWE/avg_verifier_score"] == 1.0
    assert metrics["eval/SWE/num_scored"] == 1
    assert metrics["eval/SWE/raw_verifier_pass_at_1"] == 1.0

    failed = calculate_per_dataset_metrics(batch(True, 3138), ["failed"], ["SWE"], 1)
    assert "eval/SWE/pass_at_1" not in failed
    assert "eval/SWE/avg_score" not in failed
    assert "eval/SWE/avg_verifier_score" not in failed
    assert failed["eval/SWE/num_scored"] == 0
    assert failed["eval/SWE/raw_verifier_pass_at_1"] == 1.0


def test_episode_counters_include_earlier_conversations_and_masked_model_turns():
    turn = ModelTurn(
        message={"role": "assistant", "tool_calls": [{"id": "bash-1"}]},
        prompt_token_ids=(1,),
        response_token_ids=(2, 3),
        logprobs=None,
        stop_reason="tool_calls",
    )
    step = RolloutStep(turn, Transition(done=True), 1, ())
    earlier = ConversationRecord((), (1,), (2, 3), (0, 0), None, (step,))
    last = replace(earlier, steps=(step, step))
    rollout = TrainingRollout(
        task_id="swe",
        messages=(),
        prompt_token_ids=(1,),
        response_token_ids=(2, 3),
        loss_mask=(0, 0),
        logprobs=None,
        grade=GradeResult(Outcome.GRADED, 0.0, passed=False),
        stop_reason="max_turns",
        conversations=(earlier, last),
    )
    assert episode_statistics(rollout) == {
        "generated_tokens": 6,
        "assistant_turns": 3,
        "tool_calls": 3,
        "conversations": 2,
    }


@pytest.mark.parametrize("order", [(0, 1, 2, 3), (3, 2, 1, 0)])
def test_validation_exposure_uses_stable_source_task_ids_and_completed_steps(order):
    batch = {
        "response_ids": [[1], [1], [1], []],
        "rewards": [0.2, 0.6, 1.0, 0.0],
        "task_ids": ["shared", "future", "shared", "unavailable"],
        "exclude_from_baseline": [False, False, False, True],
        "verification_results": [
            VerificationResult.verified(0.2), VerificationResult.verified(0.6),
            VerificationResult.verified(1.0), None,
        ],
    }
    metadata = [TrajectoryMetadata(str(index), "test", source) for index, source in enumerate(("a", "a", "b", "a"))]
    # Simulate checkpoint serialization. A later async update must not make a
    # prompt already-trained for evaluation of the earlier step-50 policy.
    history = json.loads(json.dumps({json.dumps(["a", "shared"]): 10, json.dumps(["a", "future"]): 75}))
    selected = filter_trajectory_batch(batch, list(order))
    rows = [metadata[index] for index in order]
    metrics = prompt_exposure_metrics(selected, rows, history, 50)
    assert metrics["eval/exposure/already_trained/num_prompts"] == 1
    assert metrics["eval/exposure/already_trained/avg_score"] == pytest.approx(0.2)
    assert metrics["eval/exposure/unseen_so_far/num_attempted"] == 3
    assert metrics["eval/exposure/unseen_so_far/num_scored"] == 2
    assert metrics["eval/exposure/unseen_so_far/avg_score"] == pytest.approx(0.8)
    initial = prompt_exposure_metrics(selected, rows, history, 0)
    assert initial["eval/exposure/already_trained/num_attempted"] == 0
    assert initial["eval/exposure/unseen_so_far/num_attempted"] == 4
    assert initial["eval/exposure/unseen_so_far/num_prompts"] == 4
    assert initial["eval/exposure/unseen_so_far/avg_score"] == pytest.approx(0.6)
