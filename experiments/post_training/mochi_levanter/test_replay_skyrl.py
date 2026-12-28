# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Run with the vendor SkyRL CPU environment."""

import asyncio
import importlib.util
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from experiments.post_training.mochi_levanter.replay_online import (
    OnlineBatch,
    ReplayRow,
    skyrl_replay,
    split_online,
)

if importlib.util.find_spec("skyrl_train") is not None:
    import torch
    from marinskyrl.checkpoint_paths import BEST_CHECKPOINT_FILENAME, mix_transition_digest, score_export_lease_path
    from omegaconf import open_dict
    from rigging.filesystem.distributed_lock import create_lock
    from rolloutengine.models import ModelTurn
    from skyrl_train.config.utils import get_default_config
    from skyrl_train.config.worker_environment import configured_ray_worker_environment
    from skyrl_train.dataset.preprocess import convert_prompts_responses_to_batch_tensors
    from skyrl_train.dataset.routed_expert_batch import RoutedExpertRows
    from skyrl_train.group_admission import GroupAdvantageInvariant
    from skyrl_train.inference_engines.base import UNSTAMPED_POLICY_STEP
    from skyrl_train.inference_engines.vllm.route_capture import response_routes
    from skyrl_train.rollouts.context import TrainingContextState
    from skyrl_train.rollouts.loader import PromptLoaderState
    from skyrl_train.rollouts.task_projections import WholeTaskProjection
    from skyrl_train.rollouts.training_record import TrainingRollout, TrainingStep, TrainingTransition
    from skyrl_train.training_batch import TrainingInputBatch
    from skyrl_train.trajectory_runners.trajectory_processing import concatenate_trajectory_batches, token_reward_rows
    from skyrl_train.trajectory_runners.types import TaskRequestBatch
    from taskcompendium.grading_result import GradeResult, Outcome
    from tests.cpu.task_specs import lowered_task, task_input, text_task

    from experiments.post_training.mochi_assets import MOCHI_STEP_400407_EXPORT
    from experiments.post_training.mochi_levanter.learner_process import native_environment
    from experiments.post_training.mochi_levanter.monitoring import policy_metrics
    from experiments.post_training.mochi_levanter.optimizer import learner_optimizer
    from experiments.post_training.mochi_levanter.training_driver import MochiExperiment, MochiTrainer, _identity
    from experiments.post_training.mochi_levanter.training_group import LevanterPolicyGroup, ordered_actions
    from experiments.post_training.mochi_levanter.validation import validate_learner
else:
    pytest.skip("Requires the SkyRL CPU environment", allow_module_level=True)


@pytest.fixture
def optimizer_config():
    config = get_default_config().trainer.policy.optimizer_config
    with open_dict(config):
        config.optimizer = "MuonH"
        config.weight_decay = config.max_grad_norm = 0.0
        config.adam_betas = [0.8, 0.97]
        config.optimizer_kwargs = dict(
            momentum=0.92,
            nesterov=False,
            backend_steps=3,
            epsilon=1e-7,
            muon_epsilon=2e-7,
            adam_lr=3e-6,
            expert_normalization="all_experts",
            offload_momentum=True,
        )
    return config


def test_native_optimizer_preserves_nondefault_recipe_and_rejects_schedule_drift(optimizer_config):
    config = optimizer_config
    settings = learner_optimizer(config)
    assert (settings.beta1, settings.beta2, settings.adam_lr) == (0.8, 0.97, 3e-6)
    assert (settings.momentum, settings.nesterov, settings.backend_steps) == (0.92, False, 3)
    assert (settings.epsilon, settings.muon_epsilon) == (1e-7, 2e-7)
    config.num_warmup_steps = 5
    with pytest.raises(ValueError, match="warmup"):
        learner_optimizer(config)
    config.num_warmup_steps = 0
    config.scheduler = "cosine"
    with pytest.raises(ValueError, match="constant"):
        learner_optimizer(config)


def test_learner_scores_follow_admission_order_across_expert_and_context_shards():
    # Two short documents fit together and two more packs cross CP boundaries.
    # The middle action is a tool observation.
    rows = tuple(
        ReplayRow(np.arange(length), np.array([1, 0, 1]), rollout_logprobs=np.arange(3 * index, 3 * index + 3))
        for index, length in enumerate((4, 4, 6, 8))
    )
    batch = OnlineBatch(rows, tuple(np.zeros(3) for _ in rows), captured_tokens=0)
    hosts = split_online(batch, host_count=2, gpus_per_host=2, context_size=2, sequence_length=8)

    def active_scores(pack):
        scores = []
        for part in pack:
            row = part.row
            assert row.rollout_logprobs is not None
            scores.extend(row.rollout_logprobs[row.loss_mask > 0])
        return np.asarray(scores)

    ranks = [tuple(active_scores(pack) for pack in rank.packs) for host in hosts for rank in host]
    np.testing.assert_array_equal(ordered_actions(ranks), [0, 2, 3, 5, 6, 8, 9, 11])


def test_nccl_memory_mode_agrees_across_publication_workers(monkeypatch):
    cfg = get_default_config()
    with open_dict(cfg):
        cfg.generator.weight_sync_backend = "nccl"
        cfg.trainer.strategy = "megatron"
        assert configured_ray_worker_environment(cfg)["NCCL_CUMEM_ENABLE"] == "0"
        cfg.trainer.strategy = "levanter"
    workers = configured_ray_worker_environment(cfg)
    monkeypatch.setenv("NCCL_CUMEM_ENABLE", workers["NCCL_CUMEM_ENABLE"])
    assert native_environment("python", "0")["NCCL_CUMEM_ENABLE"] == workers["NCCL_CUMEM_ENABLE"] == "1"


def test_separate_old_scores_keep_learner_drift_distinct_from_rollout_mismatch():
    data = TrainingInputBatch(
        {
            "loss_mask": torch.tensor([[1, 0, 1]]),
            "response_mask": torch.tensor([[1, 1, 1]]),
            "action_log_probs": torch.tensor([[-2.0, torch.nan, -3.0]]),
            "rollout_logprobs": torch.tensor([[-2.0, torch.nan, -2.0]]),
            "rollout_staleness": torch.tensor([[0, 0, 1]]),
            "advantages": torch.tensor([[1.0, 0.0, -1.0]]),
            "correction_weights": torch.tensor([[0.25, torch.nan, 1.0]]),
        }
    )
    metrics = policy_metrics(
        data,
        np.array([-1, -3], np.float32),
        algorithm=get_default_config().trainer.algorithm,
        training_metrics_enabled=True,
        rollout_logprobs_enabled=True,
    )
    assert metrics["policy/log_ratio_mean"] == pytest.approx(0.5)
    assert metrics["policy/mismatch/pooled/log_ratio_mean"] == pytest.approx(-0.5)
    assert metrics["policy/ppo_clip_ratio"] == pytest.approx(0.5)
    assert metrics["policy/correction/weight_mean"] == pytest.approx(0.625)


def test_finalized_skyrl_batch_keeps_routes_and_scores_without_dp_clones():
    sequences, attention, response, _, loss, scores, _, _ = convert_prompts_responses_to_batch_tensors(
        0,
        [[3, 4], [5], [3, 4]],
        [[6, 7], [8], [6, 7]],
        [[0, 1], [0], [0, 1]],
        [[1, 1], [1], [0, 0]],
        [np.array([-2, -3]), np.array([-4]), np.array([-2, -3])],
    )
    captured = np.asarray([[[12, 13]], [[1, 2]], [[3, 4]]])
    routes = response_routes(captured, 2)
    assert routes is not None and scores is not None
    batch = TrainingInputBatch(
        {
            "sequences": sequences,
            "attention_mask": attention,
            "response_mask": response,
            "loss_mask": loss,
            "rollout_logprobs": scores,
            "advantages": torch.tensor([[1, 2], [-1, 0], [1, 2]]),
            "rollout_staleness": torch.tensor([[1, 0], [2, 0], [1, 0]]),
            "action_log_probs": scores + 0.5,
            "correction_weights": loss * 1.5,
        },
        routed_expert_rows=RoutedExpertRows((routes, routes[:1], routes), response_len=2, num_experts=384),
    )
    batch.metadata = {"response_length": 2, "pad_size": 1}
    frozen = skyrl_replay(batch, max_staleness_steps=2)
    first, second = frozen.rows
    routes.fill(0)
    scores.zero_()
    np.testing.assert_array_equal(first.tokens, [3, 4, 6, 7])
    np.testing.assert_array_equal(second.tokens, [5, 8])
    np.testing.assert_array_equal(first.replay_experts, [[[1, 2]], [[3, 4]]])
    np.testing.assert_array_equal(second.replay_experts, [[[1, 2]]])
    np.testing.assert_array_equal(first.rollout_logprobs, [-2, -3])
    np.testing.assert_array_equal(second.old_logprobs, [-3.5])
    np.testing.assert_array_equal(first.correction_weights, [1.5, 1.5])
    np.testing.assert_array_equal(second.advantages, [-1])
    np.testing.assert_array_equal(frozen.staleness[1], [2])


@pytest.fixture
def driver(tmp_path):
    (tmp_path / "config.json").write_text('{"model_type": "qwen2_moe", "num_experts": 384}')
    cfg = get_default_config()
    with open_dict(cfg):
        cfg.trainer.strategy = "levanter"
        cfg.trainer.batch_builder = "driver"
        cfg.trainer.training_metrics = False
        cfg.trainer.rollout_buffer.max_staleness_steps = 2
        cfg.trainer.algorithm.advantage_batch_normalize = False
        cfg.trainer.train_batch_size = cfg.trainer.policy_mini_batch_size = 1
        cfg.generator.n_samples_per_prompt = 2
        cfg.generator.sampling_params.logprobs = 2
        cfg.generator.run_engines_locally = True
        cfg.generator.r3_transport = "by_value"
        cfg.trainer.policy.megatron_config.moe_router_replay = True
        cfg.trainer.policy.model.path = str(tmp_path)
        cfg.trainer.algorithm.policy_loss_type = "regular"
        cfg.trainer.algorithm.off_policy_correction = "tis"
        cfg.trainer.algorithm.advantage_estimator = "rloo_n"
        cfg.trainer.algorithm.resolved_group_advantage = GroupAdvantageInvariant.minimum_baseline_eligible(
            physical_group_size=2, minimum_group_size=2
        ).to_config()
    trainer = MochiTrainer(
        cfg=cfg,
        tracker=None,
        tokenizer=SimpleNamespace(pad_token_id=0),
        train_dataset=range(2),
        inference_engine_client=None,
        trajectory_runner=None,
        context=None,
        callbacks=[],
    )
    trainer.global_step = 3
    return trainer


def test_mochi_preflight_requires_a_dedicated_group_before_inference(driver, optimizer_config):
    cfg = driver.cfg
    placement = cfg.trainer.placement
    with open_dict(cfg):
        cfg.trainer.policy.model.source_uri = MOCHI_STEP_400407_EXPORT
        cfg.trainer.policy.optimizer_config = optimizer_config
        cfg.trainer.algorithm.use_kl_loss = False
        placement.colocate_all = False
        placement.policy_num_nodes = 12
        placement.policy_num_gpus_per_node = 4
        cfg.generator.num_inference_engines = 1
        cfg.generator.inference_engine_tensor_parallel_size = 1
        cfg.generator.inference_engine_data_parallel_size = cfg.generator.inference_engine_expert_parallel_size = 16
        cfg.generator.engine_init_kwargs.max_model_len = 262144
        cfg.generator.engine_init_kwargs.enable_return_routed_experts = True
        cfg.generator.weight_sync_transport = "expert_block"
        cfg.generator.expert_block_sync.verify = True
        cfg.runtime = {"placement": {"policy": {}}}

    with pytest.raises(ValueError, match="whole-host policy bundles"):
        validate_learner(cfg)
    placement.policy_strict_spread_pg = True
    validate_learner(cfg)
    placement.policy_strict_spread_pg = False
    cfg.runtime.placement.policy = {"pool": "training"}
    validate_learner(cfg)
    cfg.trainer.algorithm.use_entropy_loss = True
    with pytest.raises(ValueError, match="entropy penalty"):
        validate_learner(cfg)
    cfg.trainer.algorithm.use_entropy_loss = False
    placement.policy_per_gpu_bundles = True
    with pytest.raises(ValueError, match="whole-host policy bundles"):
        validate_learner(cfg)


@pytest.mark.parametrize("max_steps,expected", [(None, 4), (0, 4), (3, 3), (10, 4)])
def test_native_policy_uses_resolved_training_schedule(driver, optimizer_config, monkeypatch, max_steps, expected):
    cfg = driver.cfg
    with open_dict(cfg):
        cfg.trainer.epochs = 2
        cfg.trainer.max_steps = max_steps
        cfg.trainer.policy.optimizer_config = optimizer_config
        cfg.trainer.placement.policy_num_nodes = 1
        cfg.generator.engine_init_kwargs.max_model_len = 262144
    driver._configure_training_schedule()
    experiment = SimpleNamespace(cfg=cfg, policy_pg=SimpleNamespace(bundle_specs=[{"GPU": 4, "CPU": 4}]))
    monkeypatch.setattr(LevanterPolicyGroup, "initialize", lambda self: None)
    MochiExperiment.start_policy(experiment, driver)
    assert driver.policy_model.options.total_steps == expected


@pytest.mark.parametrize("training_metrics", [False, True])
def test_levanter_driver_preserves_behavior_heads_through_rloo_and_replay(driver, training_metrics):
    trainer = driver
    cfg = trainer.cfg
    trainer._training_metrics_enabled = training_metrics
    cfg.trainer.training_metrics = training_metrics
    admitted = []

    def train_batch(batch, step):
        admitted.extend(batch.rows)
        return {
            "step": step,
            "nonpadding": 8,
            "replayed_tokens": 3,
            "trained_tokens": 3,
            "grad_norm": 0.7,
            "loss": -0.125,
            "policy_entropy": 2.3,
        }, np.array([-1, -1, -4], np.float32)

    trainer.policy_model = SimpleNamespace(train_batch=train_batch)
    trajectory = dict(
        prompt_token_ids=[[2, 3], [2, 3]],
        response_ids=[[4, 5, 6], [7]],
        loss_masks=[[1, 0, 1], [1]],
        rewards=[[0.0, 0.0, 1.0], [0.0]],
        rollout_logprobs=[np.array([-1.0, 0.0, -2.0]), np.array([-4.0])],
        rollout_routed_experts=[np.tile(np.array([[1, 2]], dtype=np.uint16), (n, 1, 1)) for n in [3, 1]],
        student_topk_indices=[np.array([[4, 8], [0, 0], [9, 6]]), np.array([[4, 8]])],
        behavior_topk_logprobs=[np.array([[-1.0, -2.0], [0.0, 0.0], [-1.0, -2.0]]), np.array([[-1.0, -2.0]])],
    )
    trajectory["rollout_routed_experts"][0][1] = 0
    # Turn one was sampled by policy 2, then a tool returned token 5.
    # Generation resumed under policy 3. The lease itself dates to step 1.
    trajectory["rollout_policy_steps"] = [np.array([2, UNSTAMPED_POLICY_STEP, 3]), np.array([3])]
    data = trainer.convert_to_training_input(trajectory, ["a", "a"], rollout_staleness=[2, 0])
    asyncio.run(trainer._run_training(data))
    assert trainer.all_metrics["rollout/current_token_fraction"] == pytest.approx(2 / 3)
    assert trainer.all_metrics["rollout/trained_tokens"] == 3
    assert "rollout/masked_observation_tokens" not in trainer.all_metrics
    assert trainer.all_metrics["rollout/token_age_max"] == 1
    metrics = trainer.all_metrics
    assert metrics["policy/policy_loss"] == metrics["policy/final_loss"] == -0.125
    assert metrics["policy/raw_grad_norm"] == 0.7
    assert metrics["policy/policy_entropy"] == 2.3
    assert metrics["policy/router_replay/hit_fraction"] == 1.0
    assert metrics["policy/router_replay/sentinel_fraction"] == 0.25
    assert "policy/policy_kl" not in metrics
    assert np.isfinite(metrics["loss/avg_final_rewards"])
    assert metrics["policy/log_ratio_mean"] == 0
    assert metrics["policy/ppo_clip_ratio"] == 0
    assert metrics["policy/ppo_ratio_exact_unit_fraction"] == 1
    # The second sampled action on row one gets exp(1) truncated to 2.
    assert metrics["policy/correction/weight_mean"] == pytest.approx(4 / 3)
    assert metrics["policy/correction/truncated_fraction"] == pytest.approx(1 / 3)
    if training_metrics:
        assert metrics["async/staleness_tokens_mean"] == pytest.approx(1 / 3)
        assert metrics["policy/mismatch/pooled/log_ratio_mean"] == pytest.approx(1 / 3)
        assert metrics["policy/mismatch/staleness0/log_ratio_mean"] == pytest.approx(0.5)
        assert metrics["policy/mismatch/staleness1/log_ratio_mean"] == 0
    else:
        assert not any(key.startswith("policy/mismatch/") for key in metrics)
    first, second = admitted
    np.testing.assert_array_equal(first.tokens, [2, 3, 4, 5, 6])
    np.testing.assert_array_equal(first.loss_mask, [1, 0, 1])
    np.testing.assert_array_equal(first.score_topk_indices, [[4, 8], [-1, -1], [9, 6]])
    np.testing.assert_array_equal(first.score_behavior_logprobs, [[-1, -2], [np.nan, np.nan], [-1, -2]])
    np.testing.assert_array_equal(second.score_topk_indices, [[4, 8]])
    np.testing.assert_array_equal(second.advantages, [-1])
    assert first.score_old_logprobs is None and first.old_logprobs is None

    trajectory["rollout_logprobs"][0][2] = -0.5
    with pytest.raises(ValueError, match="sampled scores disagree"):
        trainer.convert_to_training_input(trajectory, ["a", "a"])
    cfg.generator.sampling_params.logprobs = 0
    uncentered = trainer.convert_to_training_input(trajectory, ["a", "a"])
    assert "score_topk_indices" not in uncentered


@pytest.mark.parametrize("replayed_tokens", [16, 15])
def test_turn_metrics_distinguish_masked_actions_from_observations_and_zero_credit(driver, replayed_tokens):
    driver.cfg.generator.sampling_params.logprobs = 0
    # The first group has different rewards but one row trains only one turn.
    # In the second group equal rewards give both trajectories zero RLOO credit.
    trajectory = dict(
        prompt_token_ids=[[2, 3]] * 4,
        response_ids=[[4, 5, 6, 7]] * 4,
        response_turn_spans=[[(0, 2), (3, 4)]] * 3 + [[(0, 4)]],
        loss_masks=[[1, 0, 0, 1], [1, 1, 0, 0], [1, 1, 0, 1], [1, 1, 1, 1]],
        rewards=[[0.0, 0.0, 0.0, reward] for reward in (1.0, 0.0, 1.0, 1.0)],
        rollout_logprobs=[np.full(4, -1.0)] * 4,
        rollout_routed_experts=[np.tile(np.array([[1, 2]], dtype=np.uint16), (4, 1, 1))] * 4,
    )

    def train_batch(batch, step):
        np.testing.assert_allclose(batch.rows[2].advantages, [-0.1, 0.0, 0.0, 0.0])
        return {
            "step": step,
            "nonpadding": 24,
            "replayed_tokens": replayed_tokens,
            "trained_tokens": 11,
            "grad_norm": 0.7,
            "loss": 0.0,
        }, np.full(11, -1.0, np.float32)

    driver.policy_model = SimpleNamespace(train_batch=train_batch)
    uids = ["a", "a", "b", "b"]
    data = driver.convert_to_training_input(trajectory, uids, rollout_staleness=[0] * 4)
    # A marker penalty on one action changes a row without assigning credit across turns.
    data["loop_advantages"] = torch.zeros_like(data["response_mask"], dtype=torch.float32)
    data["loop_advantages"][2, 0] = -0.1
    if replayed_tokens == 15:
        driver._policy_version_step = driver.global_step - 1
        with pytest.raises(RuntimeError, match="15 replayed vs 16 captured"):
            asyncio.run(driver._run_training(data))
        assert driver.policy_version_step == driver.global_step - 1
        return
    asyncio.run(driver._run_training(data))
    metrics = driver.all_metrics
    assert metrics["rollout/multi_turn_rows"] == 3
    assert metrics["rollout/trained_multi_turn_rows"] == 2
    assert metrics["rollout/nonzero_advantage_multi_turn_rows"] == 2
    assert metrics["rollout/positive_advantage_multi_turn_rows"] == 1
    assert metrics["rollout/negative_advantage_multi_turn_rows"] == 0
    assert metrics["rollout/masked_observation_tokens"] == 3

    # Even valid-looking scores and routes must not turn a prompt suffix into an action.
    data = driver.convert_to_training_input(trajectory, uids, rollout_staleness=[0] * 4)
    data["loss_mask"][0, 2] = 1
    with pytest.raises(ValueError, match="Observation tokens"):
        asyncio.run(driver._run_training(data))


def test_full_context_multi_turn_projection_and_training(driver):
    generator = driver.cfg.generator
    generator.max_turns = 128
    generator.max_input_length = 245_760
    generator.sampling_params.max_generate_length = 16_384
    generator.apply_overlong_filtering = False
    prompt = (2,) * 32_768
    response = ()
    mask = ()
    steps = []
    for policy, length in enumerate((8192, 8192, 16_384), start=1):
        if steps:
            response += (7,) * 98_304
            mask += (0,) * 98_304
        turn = ModelTurn(
            message={"role": "assistant", "content": "reply"},
            prompt_token_ids=prompt + response,
            response_token_ids=(5,) * length,
            logprobs=(-1.0,) * length,
            stop_reason="stop",
            metadata={
                "response_policy_steps": np.full(length, policy, np.int32),
                "routed_experts": np.tile(np.array([[policy, 257]], dtype=np.uint16), (length, 1, 1)),
                "student_topk_indices": np.tile([5, 8], (length, 1)),
                "behavior_topk_logprobs": np.tile([-1.0, -2.0], (length, 1)),
            },
        )
        response += turn.response_token_ids
        mask += (1,) * length
        steps.append(TrainingStep(turn, TrainingTransition(done=policy == 3), len(response) - 1, len(steps)))
    task = text_task("multi-turn")
    sample = TrainingRollout(
        task_id=task.id,
        messages=tuple(step.turn.message for step in steps),
        prompt_token_ids=prompt,
        response_token_ids=response,
        loss_mask=mask,
        logprobs=tuple(-float(active) for active in mask),
        grade=GradeResult(Outcome.GRADED, 1.0),
        stop_reason="stop",
        steps=tuple(steps),
    )
    request = TaskRequestBatch(rows=(task_input(lowered_task(task)),) * 2)
    trajectory = WholeTaskProjection(generator, driver.tokenizer).project(
        [sample, replace(sample, grade=GradeResult(Outcome.GRADED, 0.0))], request
    )
    trajectory = concatenate_trajectory_batches([trajectory], require_rollout_logprobs=True)
    trajectory["rewards"] = token_reward_rows(trajectory["rewards"], trajectory["response_ids"])
    data = driver.convert_to_training_input(trajectory, ["a", "a"], rollout_staleness=[2, 2])
    admitted = []

    def train_batch(batch, step):
        admitted.extend(batch.rows)
        return {
            "step": step,
            "nonpadding": 2 * 262_144,
            "replayed_tokens": 2 * 32_768,
            "trained_tokens": 2 * 32_768,
            "grad_norm": 0.7,
            "loss": 0.0,
        }, np.full(2 * 32_768, -1, np.float32)

    driver.policy_model = SimpleNamespace(train_batch=train_batch)
    asyncio.run(driver._run_training(data))
    assert driver.all_metrics["rollout/full_context_rows"] == 2
    assert driver.all_metrics["rollout/full_context_multi_turn_rows"] == 2
    assert driver.all_metrics["policy/router_replay/sentinel_fraction"] == pytest.approx(6 / 7)
    assert driver.all_metrics["rollout/trained_multi_turn_rows"] == 2
    assert driver.all_metrics["rollout/nonzero_advantage_multi_turn_rows"] == 2
    assert driver.all_metrics["rollout/positive_advantage_multi_turn_rows"] == 1
    assert driver.all_metrics["rollout/negative_advantage_multi_turn_rows"] == 1
    assert driver.all_metrics["rollout/masked_observation_tokens"] == 2 * 2 * 98_304
    assert driver.all_metrics["rollout/turns_p50"] == 3
    assert driver.all_metrics["rollout/trained_tokens"] == 2 * 32_768
    assert driver.all_metrics["rollout/current_token_fraction"] == 0.5
    assert driver.all_metrics["rollout/token_age_max"] == 2
    first = admitted[0]
    np.testing.assert_array_equal(first.tokens, prompt + response)
    np.testing.assert_array_equal(first.loss_mask, mask)
    np.testing.assert_array_equal(first.replay_experts[[0, 8192, 106_496, 114_688, 212_992], 0, 0], [1, 0, 2, 0, 3])
    assert (first.score_topk_indices[first.loss_mask == 0] == -1).all()
    assert (first.score_topk_indices[first.loss_mask > 0, 0] == 5).all()


def test_incomplete_upload_does_not_displace_a_recoverable_checkpoint(driver, tmp_path):
    driver.cfg.trainer.ckpt_path = str(tmp_path)
    driver.cfg.trainer.max_ckpts_to_keep = 2
    with open_dict(driver.cfg.trainer):
        driver.cfg.trainer.checkpoint_keep_every = 6
    for step in (3, 4, 6, 10, 15, 20):
        path = tmp_path / f"global_step_{step}"
        path.mkdir()
        (path / "trainer_state.pt").touch()
        if step != 15:
            (path / "data.pt").touch()
    (tmp_path / BEST_CHECKPOINT_FILENAME).write_text(json.dumps({"step": 3}))
    lease = create_lock(score_export_lease_path(str(tmp_path / "global_step_4")))
    assert lease.try_acquire()
    try:
        driver._cleanup_old_checkpoints(20)
    finally:
        lease.release()
    assert {path.name for path in tmp_path.glob("global_step_*")} == {
        "global_step_3",
        "global_step_4",
        "global_step_6",
        "global_step_10",
        "global_step_20",
    }


@pytest.fixture
def checkpoint_driver(tmp_path, monkeypatch):
    cfg = get_default_config()
    with open_dict(cfg):
        cfg.trainer.strategy = "levanter"
        cfg.runtime = {"run_id": "rl/mochi-levanter/checkpoint", "attempt_id": "writer"}
        cfg.trainer.export_path = str(tmp_path / "exports")
        cfg.trainer.ckpt_path = str(tmp_path)
        cfg.trainer.train_batch_size = cfg.trainer.policy_mini_batch_size = 1
        cfg.trainer.resume_mode = "latest"
        cfg.trainer.offload_optimizer_during_rollouts = False
        cfg.trainer.max_ckpts_to_keep = -1

    def fresh(attempt="reader"):
        config = cfg.copy()
        config.runtime.attempt_id = attempt

        def save(checkpoint):
            path = Path(checkpoint)
            path.mkdir(parents=True)
            (path / "version").write_text(str(trainer.global_step))
            (path / "data").write_text(_identity(config.data.train_data))
            (path / "buffer").write_text(_identity(config.trainer.rollout_buffer))
            return str(path)

        def restore(path, *, buffer_identity, data_identity):
            if (Path(path) / "buffer").read_text() != buffer_identity:
                raise ValueError("Learner buffer provenance mismatch")
            if (Path(path) / "data").read_text() != data_identity:
                raise ValueError("Learner data provenance mismatch")
            return int((Path(path) / "version").read_text())

        trainer = MochiTrainer(
            cfg=config,
            tracker=None,
            tokenizer=SimpleNamespace(pad_token_id=0),
            train_dataset=range(2),
            inference_engine_client=None,
            trajectory_runner=None,
            context=None,
            callbacks=[],
        )
        monkeypatch.setattr(trainer, "policy_model", SimpleNamespace(save=save, restore=restore))
        return trainer

    return fresh


@pytest.mark.parametrize("dispatch,age", [(8, 8), (4, 16)])
def test_explicit_resume_can_expand_dispatch_or_age_with_writer_provenance(tmp_path, checkpoint_driver, dispatch, age):
    writer, reader = checkpoint_driver("writer"), checkpoint_driver()
    for trainer in (writer, reader):
        with open_dict(trainer.cfg):
            trainer.cfg.data.train_data = ["training"]
            trainer.cfg.runtime.input_artifacts = {"training": ["tasks", "fixture-v1"]}
            trainer.cfg.runtime.tokenizer_source = "fixture"
        buffer = trainer.cfg.trainer.rollout_buffer
        buffer.batch_policy = "rolling"
        buffer.refill = "completion"
        buffer.max_staleness_steps = 8
        buffer.max_in_flight = 3
        buffer.dispatch_batches = 4
        with open_dict(buffer):
            buffer.groups_per_family = {"math": 1}
        buffer.object_store_root = "s3://bucket/first"
    writer.global_step = 200
    rollout = TrainingContextState(PromptLoaderState({"offset": 27}, [{"uid": "retry"}]), [], "s3://bucket/first")
    writer._finish_checkpoint_upload_blocking(writer._snapshot_checkpoint(rollout))

    current = reader.cfg.trainer.rollout_buffer
    current.max_in_flight = 6
    current.dispatch_batches = dispatch
    current.max_staleness_steps = age
    current.object_store_root = "s3://bucket/second"
    implicit = checkpoint_driver()
    implicit.cfg.data.train_data = reader.cfg.data.train_data
    implicit.cfg.trainer.rollout_buffer = current
    with pytest.raises(ValueError, match="provenance"):
        implicit.load_checkpoints()

    reader.cfg.trainer.ckpt_path = str(tmp_path / "new")
    reader.cfg.trainer.resume_path = str(tmp_path / "global_step_200")
    current.max_staleness_steps = 7
    with pytest.raises(ValueError, match="max_staleness_steps"):
        reader.load_checkpoints()
    current.max_staleness_steps = age
    current.groups_per_family = {"other": 1}
    with pytest.raises(ValueError, match="rollout buffer"):
        reader.load_checkpoints()
    current.groups_per_family = {"math": 1}
    current.dispatch_batches = 2
    with pytest.raises(ValueError, match="dispatch_batches"):
        reader.load_checkpoints()

    current.dispatch_batches = dispatch
    step, _ = reader.load_checkpoints()
    assert step == 200

    # A later restart must use the expanded buffer without importing the original run again.
    reader.global_step = step + 1
    reader._finish_checkpoint_upload_blocking(reader._snapshot_checkpoint(rollout))
    implicit.cfg.trainer.ckpt_path = reader.cfg.trainer.ckpt_path
    assert implicit.load_checkpoints()[0] == 201


def test_mix_transition_checks_artifacts_quotas_and_committed_ledger(tmp_path, checkpoint_driver):
    writer, reader = checkpoint_driver("writer"), checkpoint_driver()
    original = {"polaris": 32}
    updated = {"polaris": 31, "structural": 1}
    for trainer, pin, groups in ((writer, "old", original), (reader, "new", updated)):
        with open_dict(trainer.cfg):
            trainer.cfg.data.train_data = [pin]
            trainer.cfg.runtime.input_artifacts = {pin: ["train.parquet", pin]}
            trainer.cfg.runtime.tokenizer_source = "fixture"
            trainer.cfg.trainer.train_batch_size = trainer.cfg.trainer.policy_mini_batch_size = 32
            trainer.cfg.trainer.rollout_buffer.batch_policy = "rolling"
            trainer.cfg.trainer.rollout_buffer.groups_per_family = groups
    writer.global_step = 35
    ledger = TrainingContextState(
        PromptLoaderState({"family_orders": {"polaris": {"epoch": 0, "position": 125}}}, []), [], None
    )
    snapshot = writer._snapshot_checkpoint(ledger)
    writer._finish_checkpoint_upload_blocking(snapshot)
    cfg = reader.cfg
    cfg.trainer.ckpt_path = str(tmp_path / "new")
    cfg.trainer.resume_path = str(tmp_path / "global_step_35")
    with pytest.raises(ValueError, match="rollout buffer"):
        reader.load_checkpoints()
    cfg.trainer.rollout_buffer.groups_per_family = original
    with pytest.raises(RuntimeError, match="recorded rollout state"):
        reader.load_checkpoints()
    cfg.trainer.rollout_buffer.groups_per_family = updated
    cfg.trainer.levanter_mix_transition = mix_transition_digest(
        [("train.parquet", "old")], original, [("train.parquet", "new")], updated
    )
    cfg.trainer.resume_path = None
    with pytest.raises(ValueError, match="explicit imported checkpoint"):
        reader.load_checkpoints()
    cfg.trainer.resume_path = str(tmp_path / "global_step_35")
    cfg.runtime.input_artifacts.new[1] = "wrong"
    with pytest.raises(ValueError, match="inputs and quotas"):
        reader.load_checkpoints()
    cfg.runtime.input_artifacts.new[1] = "new"
    cfg.trainer.rollout_buffer.groups_per_family = {"polaris": 30, "structural": 2}
    with pytest.raises(ValueError, match="inputs and quotas"):
        reader.load_checkpoints()
    cfg.trainer.rollout_buffer.groups_per_family = updated
    assert reader.load_checkpoints()[0] == 35
    Path(snapshot.marker_path).unlink()
    with pytest.raises(ValueError, match="latest committed"):
        reader.load_checkpoints()
    Path(snapshot.marker_path).write_text("35")
    Path(snapshot.rollout_state_path).unlink()
    with pytest.raises(RuntimeError, match="recorded rollout state"):
        reader.load_checkpoints()


def test_checkpoint_publication_couples_native_version_to_rollout_state(tmp_path, checkpoint_driver):
    writer = checkpoint_driver("writer")
    writer.global_step = 3
    rollout = TrainingContextState(PromptLoaderState({"offset": 27}, [{"uid": "retry"}]), [], None)
    staged = writer._snapshot_checkpoint(rollout)
    assert checkpoint_driver().load_checkpoints() == (0, None)
    writer._finish_checkpoint_upload_blocking(staged)
    reader = checkpoint_driver()
    assert reader.load_checkpoints()[0] == 3
    assert reader._restored_rollout_state == rollout
    version = next(tmp_path.rglob("version"))
    version.write_text("2")
    with pytest.raises(RuntimeError, match="Restored version mismatch"):
        checkpoint_driver().load_checkpoints()
    Path(staged.rollout_state_path).unlink()
    with pytest.raises(RuntimeError, match="recorded rollout state"):
        checkpoint_driver().load_checkpoints()
