"""Single-pass policy scoring must preserve the fixed-weight PPO gradient."""

import math
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from omegaconf import OmegaConf

from skyrl_train import trainer
from skyrl_train.distributed.dispatch import MeshRank
from skyrl_train.group_admission import resolve_group_advantage_invariant
from skyrl_train.training_batch import TrainingInputBatch, TrainingOutputBatch
from skyrl_train.config.driver_validation import validate_batch_sizes
from skyrl_train.config.utils import get_default_config
from skyrl_train.objective.losses import ppo_policy_loss
from skyrl_train.objective.objective import build_objective_micro_batch, compute_policy_objective, megatron_loss_scale
from skyrl_train.objective.reduction import step_counts
from skyrl_train.objective.single_pass import SinglePassScores


@pytest.fixture
def config():
    cfg = get_default_config()
    trainer = cfg.trainer
    trainer.single_pass_ppo = True
    trainer.placement.policy_num_gpus_per_node = 1
    trainer.placement.colocate_all = False
    trainer.policy_mini_batch_size = trainer.train_batch_size
    trainer.algorithm.use_kl_loss = False
    trainer.algorithm.off_policy_correction = "tis"
    trainer.policy.megatron_config.moe_router_replay = True
    validate_batch_sizes(cfg)
    return cfg


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("update_epochs_per_batch", 2),
        ("policy_mini_batch_size", 1),
        ("placement.policy_num_gpus_per_node", 2),
        ("algorithm.use_kl_loss", True),
        ("algorithm.use_kl_in_reward", True),
        ("algorithm.off_policy_correction", None),
        ("policy.megatron_config.moe_router_replay", False),
        ("policy.megatron_config.check_train_eval_parity", True),
        ("dump_data_batch", True),
        ("mismatch_probe.enabled", True),
        ("policy.grug_query_bias_update_mode", "ema"),
        ("batch_builder", "worker"),
        ("micro_forward_batch_size_per_gpu", 2),
    ],
)
def test_single_pass_rejects_incompatible_updates(config, field, value):
    OmegaConf.update(config.trainer, field, value)
    with pytest.raises(ValueError, match="single_pass_ppo"):
        validate_batch_sizes(config)


def test_single_pass_scores_detach_only_the_targets_and_preserve_row_order(config):
    algorithm = config.trainer.algorithm
    algorithm.loss_reduction = "token_mean"
    scores = SinglePassScores(algorithm)
    current = torch.tensor([[-1.0, -1.0, -2.0], [-1.0, -1.0, -1.0]], requires_grad=True)
    rollout = torch.tensor([[-1.0, -4.0, -1.0], [-1.0, 0.0, 0.0]])
    mask = torch.tensor([[1, 1, 1], [1, 0, 0]], dtype=torch.float32)
    credit = torch.tensor([[-1.0, 1.0, -1.0], [1.0, 0.0, 0.0]])
    expected = torch.tensor([[1.0, 2.0, math.exp(-1)], [1.0, 0.0, 0.0]])
    masks = list(mask.split(1))
    counts = step_counts(masks, masks, [], list(credit.split(1)), 3, lambda x: x)
    scale = megatron_loss_scale(len(masks), 1)
    for i, token_mask in enumerate(masks):
        row = slice(i, i + 1)
        old, weights = scores.add(current[row], rollout[row], token_mask)
        assert not old.requires_grad and not weights.requires_grad
        batch = build_objective_micro_batch(
            action_log_probs=current[row],
            old_action_log_probs=old,
            base_action_log_probs=None,
            advantages=credit[row],
            loss_mask=token_mask,
            rollout_logprobs=rollout[row],
            correction_weights=weights,
            response_span_tags=None,
            token_entropy=torch.zeros_like(token_mask),
            think_token_weight=1.0,
            teacher=None,
        )
        result = compute_policy_objective(
            batch, loss=ppo_policy_loss, counts=counts, config=algorithm, loss_scale=scale, report_scale=scale
        )
        (result.optimization_loss / len(masks)).backward()
    actual = scores.collect()
    torch.testing.assert_close(actual["action_log_probs"], current)
    torch.testing.assert_close(actual["correction_weights"], expected)
    torch.testing.assert_close(current.grad, -credit * expected / mask.sum())


@pytest.mark.asyncio
async def test_driver_collects_pre_update_scores_from_last_stage(config, monkeypatch):
    config.trainer.offload_optimizer_during_rollouts = False
    config.generator.sampling_params.logprobs = 1
    config.trainer.algorithm.advantage_estimator = "rloo_n"
    config.trainer.algorithm.advantage_batch_normalize = False
    data = TrainingInputBatch(
        {
            "loss_mask": torch.ones(2, 1),
            "rollout_logprobs": torch.tensor([[-5.0], [-1.0]]),
            "rollout_staleness": torch.ones(2, 1, dtype=torch.int),
            "rewards": torch.tensor([[1.0], [0.0]]),
            "response_mask": torch.ones(2, 1),
            "rollout_routed_experts": torch.tensor([[[[1, 2]]], [[[2, 3]]]]),
        }
    )
    data.metadata = {"uids": ["a", "a"], "avg_response_length": 1.0}
    scores = torch.tensor([[-1.0], [-1.0]])
    weights = torch.tensor([[2.0], [1.0]])
    first = TrainingOutputBatch()
    last = TrainingOutputBatch({"action_log_probs": scores, "correction_weights": weights})
    first.metadata = last.metadata = {"train_status": {"policy_update_steps": 1.0}}
    actors = [
        SimpleNamespace(rank=MeshRank(dp=0, sp=0, tp=0, pp=pp, world_size=2, dp_size=1, pp_size=2)) for pp in range(2)
    ]
    dispatch = Mock(return_value=[])
    learner = trainer.RayPPOTrainer.__new__(trainer.RayPPOTrainer)
    learner.cfg = config
    learner.global_step = 4
    learner.ref_model = None
    learner.distillation_plan = None
    learner.group_advantage_invariant = resolve_group_advantage_invariant(
        advantage_estimator="rloo_n", physical_group_size=2, minimum_group_size=2
    )
    learner.colocate_all = False
    learner.all_timings = {}
    learner.all_metrics = {}
    learner._training_metrics_enabled = False
    learner.policy_model = SimpleNamespace(actor_infos=actors, async_run_ray_method=dispatch)
    monkeypatch.setattr(trainer, "collect_actor_results", Mock(return_value=[first, last]))
    monkeypatch.setattr(trainer.ray, "get", Mock())
    await learner._run_training(data)
    calls = [invocation.args[1] for invocation in dispatch.call_args_list]
    assert calls.count("ppo_train") == 1
    assert "forward" not in calls
    torch.testing.assert_close(data["advantages"], torch.tensor([[1.0], [-1.0]]))
    assert learner.all_timings["fwd_logprobs_values_reward"] == 0
    torch.testing.assert_close(data["action_log_probs"], scores)
    torch.testing.assert_close(data["correction_weights"], weights)
    assert learner.all_metrics["policy/single_pass_tis_max_error"] == 0
    assert learner.all_metrics["policy/correction/truncated_fraction"] == 0.5
    assert learner.all_metrics["policy/policy_update_steps"] == 1
    assert "policy/rollout_train_prob_diff_mean" in learner.all_metrics


def test_deterministic_kernel_request_is_local_to_the_policy_actor(monkeypatch):
    cfg = get_default_config()
    cfg.trainer.strategy = "megatron"
    cfg.trainer.algorithm.use_kl_loss = True
    cfg.trainer.placement.colocate_all = False
    cfg.trainer.placement.colocate_policy_ref = False
    cfg.trainer.policy.nccl_buffer_size_bytes = 4194304
    cfg.trainer.ref.nccl_buffer_size_bytes = 8388608
    cfg.trainer.policy.request_deterministic_kernels = True
    learner = trainer.RayPPOTrainer.__new__(trainer.RayPPOTrainer)
    learner.cfg = cfg
    monkeypatch.setattr(trainer, "PPORayActorGroup", lambda *args, **kwargs: kwargs["actor_env_vars"])
    monkeypatch.setattr(learner, "_initialize_model_actors", lambda *_args: None)

    learner.build_models("policy", "ref", policy_pg=object())

    assert learner.policy_model == {
        "NCCL_BUFFSIZE": "4194304",
        "NVTE_ALLOW_NONDETERMINISTIC_ALGO": "0",
        "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
    }
    assert learner.ref_model == {"NCCL_BUFFSIZE": "8388608"}
