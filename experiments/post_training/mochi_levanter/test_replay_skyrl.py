# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Run with the vendor SkyRL CPU environment."""

import asyncio
import importlib.util
import json
import math
import threading
import weakref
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
    from finestore.rl.run_diagnostics import (
        Fate,
        FateReason,
        NonfiniteCounts,
        NonfiniteField,
        TraceFlag,
        iter_token_traces,
        read_rollout_fates,
        read_update_health,
    )
    from finestore.rl.run_records import run_records_root
    from finestore.store import DataStore
    from marinskyrl.checkpoint_paths import BEST_CHECKPOINT_FILENAME, score_export_lease_path
    from omegaconf import open_dict
    from rigging.filesystem.distributed_lock import create_lock
    from rolloutengine.models import ModelTurn
    from skyrl_train import run_diagnostics
    from skyrl_train.config.utils import get_default_config
    from skyrl_train.config.worker_environment import configured_ray_worker_environment
    from skyrl_train.dataset.preprocess import convert_prompts_responses_to_batch_tensors
    from skyrl_train.dataset.routed_expert_batch import RoutedExpertRows
    from skyrl_train.group_admission import GroupAdvantageInvariant
    from skyrl_train.inference_engines.base import UNSTAMPED_POLICY_STEP
    from skyrl_train.inference_engines.vllm.route_capture import response_routes
    from skyrl_train.rollouts.buffer import RolloutGroup, RowFacts
    from skyrl_train.rollouts.context import TrainingContextState
    from skyrl_train.rollouts.loader import PromptLoaderState
    from skyrl_train.rollouts.task_projections import WholeTaskProjection
    from skyrl_train.rollouts.training_record import TrainingRollout, TrainingStep, TrainingTransition
    from skyrl_train.training_batch import TrainingInputBatch
    from skyrl_train.trajectory_runners.trajectory_processing import concatenate_trajectory_batches, token_reward_rows
    from skyrl_train.trajectory_runners.types import TaskRequestBatch
    from skyrl_train.utils.tracking import RecordsTarget
    from taskcompendium.grading_result import GradeResult, Outcome
    from tests.cpu.task_specs import lowered_task, task_input, text_task

    from experiments.post_training.mochi_assets import MOCHI_STEP_400407_EXPORT
    from experiments.post_training.mochi_levanter.learner_process import native_environment
    from experiments.post_training.mochi_levanter.monitoring import policy_metrics
    from experiments.post_training.mochi_levanter.optimizer import learner_optimizer
    from experiments.post_training.mochi_levanter.training_driver import MochiExperiment, MochiTrainer
    from experiments.post_training.mochi_levanter.training_group import (
        LevanterPolicyGroup,
        RejectedUpdate,
        collected_update,
        ordered_actions,
    )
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


def test_policy_group_rejects_a_nonfinite_update_with_every_ranks_loss_flags():
    def ranks(metrics, flags):
        actions = (np.array([-1.0, -2.0]),), (np.array([np.nan]),)
        return [
            {"metrics": metrics, "action_log_probs": scores, "nonfinite_loss": flagged}
            for scores, flagged in zip(actions, flags, strict=True)
        ]

    metrics = {"step": 4, "loss": math.nan, "grad_norm": math.nan, "nonfinite_loss_tokens": 1}
    with pytest.raises(RejectedUpdate, match="Invalid PPO update at step 4") as raised:
        collected_update(ranks(metrics, [(np.array([False, False]),), (np.array([True]),)]))
    np.testing.assert_array_equal(raised.value.nonfinite_loss, [False, False, True])
    np.testing.assert_array_equal(raised.value.actions, [-1.0, -2.0, np.nan])
    # A nonfinite gradient with finite loss terms is rejected without per-token flags.
    gradient = metrics | {"loss": 0.5, "nonfinite_loss_tokens": 0}
    with pytest.raises(RejectedUpdate) as raised:
        collected_update(ranks(gradient, [None, None]))
    assert raised.value.nonfinite_loss is None
    finite = gradient | {"grad_norm": 0.7}
    assert collected_update(ranks(finite, [None, None]))[0] == finite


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
    metrics, decisions = policy_metrics(
        data,
        np.array([-1, -3], np.float32),
        algorithm=get_default_config().trainer.algorithm,
        training_metrics_enabled=True,
        rollout_logprobs_enabled=True,
    )
    assert metrics["policy/log_ratio_mean"] == pytest.approx(0.5)
    assert metrics["policy/mismatch/pooled/log_ratio_mean"] == pytest.approx(-0.5)
    assert metrics["policy/ppo_clip_ratio"] == pytest.approx(0.5)
    # The first action's ratio e against its old score clips its positive advantage at the upper bound.
    assert (decisions.clipped_high.tolist(), decisions.clipped_low.tolist()) == ([True, False], [False, False])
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


def _two_row_group(uid: str, rollout_ids: list[str], rewards: tuple[float, float]):
    trajectory = dict(
        prompt_token_ids=[[2, 3], [2, 3]],
        response_ids=[[4, 5, 6], [7]],
        loss_masks=[[1, 0, 1], [1]],
        rewards=[[0.0, 0.0, rewards[0]], [rewards[1]]],
        rollout_logprobs=[np.array([-1.0, 0.0, -2.0]), np.array([-4.0])],
        rollout_routed_experts=[np.tile(np.array([[1, 2]], dtype=np.uint16), (n, 1, 1)) for n in [3, 1]],
        rollout_policy_steps=[np.array([2, UNSTAMPED_POLICY_STEP, 2]), np.array([2])],
        rollout_ids=rollout_ids,
        task_ids=["task", "task"],
    )
    return RolloutGroup(trajectory, uid, 2, {"family": "math"}), RowFacts.from_batch(trajectory)


def _recorded_batch(driver, store):
    driver.cfg.generator.sampling_params.logprobs = 0
    driver.context = SimpleNamespace(config=SimpleNamespace(batch_size=2, max_staleness_steps=2))
    driver.diagnostics = run_diagnostics.DiagnosticsWriter(RecordsTarget(store, "run", "attempt", None))
    driver.tokenizer = SimpleNamespace(pad_token_id=0, decode=str)
    # Equal rewards give group a only zero advantages; group b's rewards differ.
    groups, facts = zip(
        _two_row_group("a", ["r0", "r1"], (1.0, 1.0)), _two_row_group("b", ["s0", "s1"], (1.0, 0.0)), strict=True
    )
    return driver.convert_rollout_groups_to_training_input(list(groups), facts=facts)


def test_levanter_driver_records_an_update_while_its_write_is_still_running(driver, tmp_path, monkeypatch):
    release = threading.Event()
    write = run_diagnostics.write_run_diagnostics
    route_refs = []

    def held_write(*args, **kwargs):
        # Bounded, so that a driver that waits for the write fails the test instead of hanging it.
        release.wait(timeout=30)
        write(*args, **kwargs)

    monkeypatch.setattr(run_diagnostics, "write_run_diagnostics", held_write)
    export = str(tmp_path)
    with DataStore.open(run_records_root(export)) as store:
        data = _recorded_batch(driver, store)

        def train_batch(batch, step):
            route_refs.extend(weakref.ref(row.replay_experts) for row in batch.rows)
            status = {
                "step": step,
                "nonpadding": sum(len(row.tokens) for row in batch.rows),
                "replayed_tokens": batch.captured_tokens,
                "trained_tokens": 6,
                "grad_norm": 0.7,
                "loss": 0.1,
                "policy_entropy": 2.3,
                "nonfinite_loss_tokens": 0,
                "nonfinite_grad": 0,
            }
            # s0 scores its last action one nat above the sampler, beyond the TIS cap of 2.
            return status, np.array([-1.0, -2.0, -4.0, -1.0, -1.0, -4.0], np.float32)

        driver.policy_model = SimpleNamespace(train_batch=train_batch)
        asyncio.run(asyncio.wait_for(driver._run_training(data), timeout=60))
        # The completed step can free its expert routes while the write is still blocked.
        del data
        try:
            assert read_update_health(export, attempt_id="attempt") == []
            assert all(ref() is None for ref in route_refs)
        finally:
            release.set()
        assert driver.diagnostics.wait(30)

    fates = {row.rollout_id: row for row in read_rollout_fates(export, attempt_id="attempt", consume_step=3)}
    assert {(row.fate, row.fate_reason) for row in (fates["r0"], fates["r1"])} == {(Fate.NO_SIGNAL, FateReason.ALL_PASS)}
    assert {(row.fate, row.fate_reason) for row in (fates["s0"], fates["s1"])} == {(Fate.TRAINED, None)}
    assert (fates["r0"].lease_policy_step, fates["r0"].lag, fates["r0"].family) == (2, 1, "math")
    assert (fates["s0"].tis_cap, fates["s0"].clip_low, fates["s0"].clip_high) == (2.0, 0.8, 1.2)
    assert (fates["s0"].tis_truncated_tokens, fates["s0"].log_ratio_abs_max) == (1, 1.0)
    (trace,) = [trace for trace in iter_token_traces(export, attempt_id="attempt") if trace.rollout_id == "s0"]
    assert TraceFlag.OUTSIDE_CAP in trace.flags and trace.trainer_logprob == [-1.0, None, -1.0]
    (health,) = read_update_health(export, attempt_id="attempt")
    assert (health.trained_rollouts, health.trained_loss_tokens) == (2, 3)
    assert health.tis_truncated_fraction == pytest.approx(1 / 6)


def test_levanter_driver_records_nonfinite_token_before_rejecting_update(driver, tmp_path):
    export = str(tmp_path)
    with DataStore.open(run_records_root(export)) as store:
        data = _recorded_batch(driver, store)
        metrics = {
            "step": 3,
            "grad_norm": float("nan"),
            "loss": float("nan"),
            "policy_entropy": 2.3,
            "nonfinite_loss_tokens": 1,
            "nonfinite_grad": 5,
        }

        def train_batch(batch, step):
            actions = np.array([-1.0, np.nan, -4.0, -1.0, -1.0, -4.0], np.float32)
            raise RejectedUpdate(metrics, actions, np.array([False, True, False, False, False, False]))

        driver.policy_model = SimpleNamespace(train_batch=train_batch)
        driver._policy_version_step = driver.global_step - 1
        with pytest.raises(RejectedUpdate, match="Invalid PPO update at step 3"):
            asyncio.run(driver._run_training(data))
    assert driver.policy_version_step == driver.global_step - 1

    fates = {row.rollout_id: row for row in read_rollout_fates(export, attempt_id="attempt", consume_step=3)}
    assert (fates["r0"].first_nonfinite_token, fates["r0"].first_nonfinite_field) == (2, NonfiniteField.TRAINER_LOGPROB)
    assert (fates["r1"].fate, fates["r1"].fate_reason) == (Fate.NO_SIGNAL, FateReason.ALL_PASS)
    # The rejected update trained nothing: its nonfinite rollout and the rollouts it would have trained are dropped.
    for rollout_id in ("r0", "s0", "s1"):
        assert (fates[rollout_id].fate, fates[rollout_id].fate_reason) == (Fate.DROPPED, FateReason.NONFINITE)
    assert fates["s0"].tis_truncated_tokens is None
    traces = {trace.rollout_id: trace for trace in iter_token_traces(export, attempt_id="attempt")}
    assert traces["r0"].nonfinite_field == [None, None, NonfiniteField.TRAINER_LOGPROB]
    (health,) = read_update_health(export, attempt_id="attempt")
    assert health.nonfinite == NonfiniteCounts(trainer_logprob=1, loss=1, grad=5)
    assert health.trained_rollouts == 0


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


def test_checkpoint_publication_couples_native_version_to_rollout_state(tmp_path, monkeypatch):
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

    def save(checkpoint):
        path = Path(checkpoint)
        path.mkdir(parents=True)
        (path / "version").write_text("3")
        return str(path)

    def restore(path):
        return int((Path(path) / "version").read_text())

    def fresh():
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
        monkeypatch.setattr(trainer, "policy_model", SimpleNamespace(save=save, restore=restore))
        return trainer

    writer = fresh()
    writer.global_step = 3
    rollout = TrainingContextState(PromptLoaderState({"offset": 27}, [{"uid": "retry"}]), [], None)
    staged = writer._snapshot_checkpoint(rollout)
    assert fresh().load_checkpoints() == (0, None)
    writer._finish_checkpoint_upload_blocking(staged)
    cfg.runtime.attempt_id = "reader"
    reader = fresh()
    assert reader.load_checkpoints()[0] == 3
    assert reader._restored_rollout_state == rollout
    version = next(tmp_path.rglob("version"))
    version.write_text("2")
    with pytest.raises(RuntimeError, match="Restored version mismatch"):
        fresh().load_checkpoints()
    Path(staged.rollout_state_path).unlink()
    with pytest.raises(RuntimeError, match="recorded rollout state"):
        fresh().load_checkpoints()
