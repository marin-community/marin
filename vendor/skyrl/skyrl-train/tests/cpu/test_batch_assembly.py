import asyncio
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock

import numpy as np
import pytest
from hydra import compose, initialize_config_dir
from skyrl_gym.verification import VerificationResult
from skyrl_train.trainer import RayPPOTrainer
from skyrl_train.inference_engines.base import UNSTAMPED_POLICY_STEP
from skyrl_train.config.driver_validation import validate_cfg
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from transformers import PreTrainedTokenizerFast
from transformers.models.auto.configuration_auto import CONFIG_MAPPING
from skyrl_train.batch_metrics import reward_metrics
from marinskyrl.distillation import TeacherEvidenceKind
from skyrl_train.distillation_adapters import build_teacher_scoring_work
from skyrl_train.dynamic_sampling import GroupSelectionPolicy
from skyrl_train.rollouts.context import TrainingContext, TrainingContextState
from skyrl_train.rollouts.loader import PromptLoaderState
from skyrl_train.rollouts.payloads import ObjectStorePayloads

import torch
from omegaconf import OmegaConf, open_dict
from skyrl_train.batch_assembly import (
    assemble_rank_slice,
    assemble_slice,
    install_plan_advantages,
    BatchPlan,
    plan_worker_batch,
)
from skyrl_train.config.utils import get_default_config
from skyrl_train.group_admission import (
    AdmissionRejection,
    GroupAdmissionPolicy,
    GroupAdvantageInvariant,
    TrainingGroupInvariantError,
    resolve_group_advantage_invariant,
)
from skyrl_train.rollouts.buffer import (
    AdmittedRollout,
    BatchPolicy,
    RolloutBuffer,
    RolloutBufferConfig,
    RolloutContentPolicy,
    RolloutGroup,
    RowFacts,
)
from skyrl_train.trajectory_runners.trajectory_processing import (
    concatenate_trajectory_batches,
    normalize_trajectory_batches,
    token_reward_rows,
)
from skyrl_train.trajectory_runners.selected_topk import align_student_topk, collate_response_topk
from skyrl_train.trajectory_runners.types import BatchFields, TrajectoryID
from skyrl_train.utils.importance_ratio_diagnostics import LogRatioMonitor, mismatch_ratio_metrics
from skyrl_train.metric_reduction import WorldReduction
from tests.batch_assertions import WORKER_OMITTED_METRICS
from skyrl_train.utils.advantage_estimators import (
    compute_advantages_and_returns,
)


class RecordedRows:
    def set_trajectory_sink(self, sink):
        pass


@pytest.fixture
def config():
    directory = str(Path(__file__).resolve().parents[2] / "skyrl_train/config")
    with initialize_config_dir(config_dir=directory, version_base=None):
        return compose(
            config_name="ppo_base_config",
            overrides=[
                "+algorithm_recipe=ftpo",
                "trainer.use_sample_packing=false",
                "generator.sampling_params.logprobs=4",
                "generator.sampling_params.temperature=0",
                "trainer.logger=console",
                "trainer.training_metrics=true",
                "trainer.train_batch_size=4",
                "trainer.policy_mini_batch_size=4",
                "generator.n_samples_per_prompt=1",
            ],
        )


@pytest.mark.parametrize("lease", [None, 2])
def test_verified_closure_trainer_preserves_rollouts_and_trains_verified_repairs(config, lease):
    config.trainer.algorithm.ftpo = {
        "boundary": "verified_closure_and_continuation",
        "chosen_balance_strength": 0,
        "repair_sft_weight": 0.7,
        "auxiliary_weight": None,
    }
    validate_cfg(config)
    backend = Tokenizer(models.BPE())
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    backend.train_from_iterator(
        ['assistant [{"a":1}]'],
        trainers.BpeTrainer(
            vocab_size=258, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), special_tokens=["[PAD]", "[EOS]"]
        ),
    )
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, pad_token="[PAD]", eos_token="[EOS]")
    trainer = RayPPOTrainer(
        cfg=config,
        tracker=None,
        tokenizer=tokenizer,
        train_dataset=range(4),
        inference_engine_client=None,
        trajectory_runner=RecordedRows(),
        context=None,
        callbacks=[],
    )
    trainer.global_step = 3
    trainer.policy_model = SimpleNamespace(actor_infos=[SimpleNamespace(rank=SimpleNamespace(dp_size=2))])
    prefix = '[{"a":1'
    prompt = tokenizer.encode("assistant " + prefix, add_special_tokens=False)
    responses = [tokenizer.encode(text, add_special_tokens=False) for text in (" ]", " ", " ]", " ]")]
    original_responses = deepcopy(responses)
    candidates = np.array(
        [tokenizer.encode(text, add_special_tokens=False)[0] for text in ("]", "}", "x", "\n")], dtype=np.int32
    )
    verification = VerificationResult.verified(
        0,
        diagnostics={
            "stop_reason": "length",
            "closure": {
                "format": "json",
                "family": "json_nested",
                "control": "close_required",
                "prefix": prefix,
                "expected": '[{"a":1}]',
            },
        },
    )
    trajectory = {
        "prompt_token_ids": [prompt] * 4,
        "response_ids": responses,
        "loss_masks": [[1] * len(row) for row in responses],
        "rollout_policy_steps": [
            np.full(len(row), UNSTAMPED_POLICY_STEP if index == 1 else 1, dtype=np.int32)
            if index < 2
            else np.arange(1, len(row) + 1, dtype=np.int32)
            for index, row in enumerate(responses)
        ],
        "rewards": [[0.0] * len(row) for row in responses],
        "student_topk_indices": [np.tile(candidates, (len(row), 1)) for row in responses],
        "behavior_topk_logprobs": [
            np.tile(np.log([0.5, 0.3, 0.15, 0.05]), (len(row), 1)).astype(np.float32) for row in responses
        ],
        "verification_results": [
            verification,
            verification,
            VerificationResult.unavailable("transport failed"),
            verification,
        ],
        "is_last_step": [True] * 4,
        "exclude_from_baseline": [False, False, False, True],
    }
    uids = ["a", "b", "c", "d"]
    batch = trainer.convert_to_training_input(
        trajectory, uids, rollout_staleness=None if lease is None else [lease] * 4
    )
    assert batch.metadata["response_length"] == batch["response_mask"].shape[1] == 3
    assert trainer.all_metrics["async/staleness_tokens_mean"] == pytest.approx(0.0 if lease is None else 12 / 7)
    assert trainer.all_metrics["async/staleness_tokens_stamped"] == (0.0 if lease is None else 6 / 7)
    assert trainer.all_metrics["async/staleness_tokens_spanning"] == (0.0 if lease is None else 0.5)
    target_weights = batch["loss_mask"]
    assert target_weights.nonzero().tolist() == [[0, 1], [1, 1], [1, 2]]
    assert batch["ftpo_repair_mask"].nonzero().tolist() == [[1, 1], [1, 2]]
    assert trajectory["response_ids"] == original_responses
    repaired = batch["sequences"][1][batch["attention_mask"][1].bool()].tolist()
    assert tokenizer.decode(repaired, clean_up_tokenization_spaces=False) == 'assistant [{"a":1 }]'
    assert batch["student_topk_indices"].dtype == torch.int32
    assert batch["student_topk_indices"][batch["ftpo_chosen_mask"]].tolist() == [candidates[1]]
    assert trainer.all_metrics["ftpo/selected_boundaries"] == 1


@pytest.mark.parametrize("token_rewards", [False, True], ids=["scalar", "token"])
def test_reward_mean_uses_compensated_totals(token_rewards):
    values = [2.0**110, 2.0**54, 1.0, -(2.0**54), -(2.0**110)]
    response_lengths = [5, 1, 1, 1, 1] if token_rewards else [1] * 5
    batch = {
        "prompt_token_ids": [[0]] * 5,
        "response_ids": [[1] * length for length in response_lengths],
        "rewards": [values, [0.0], [0.0], [0.0], [0.0]] if token_rewards else values,
        "loss_masks": [[1] * length for length in response_lengths],
    }
    metrics = reward_metrics([RowFacts.from_batch(batch)], ["g0"] * 5, n_samples_per_prompt=1)
    assert metrics["reward/avg_raw_reward"] == 0.2


@pytest.fixture
def reward_trainer():
    cfg = get_default_config()
    cfg.trainer.train_batch_size = cfg.trainer.policy_mini_batch_size = 4
    cfg.generator.n_samples_per_prompt = 2
    cfg.trainer.algorithm.advantage_estimator = "rloo"
    cfg.trainer.logger = "console"
    validate_cfg(cfg)
    trainer = RayPPOTrainer(
        cfg=cfg,
        tracker=None,
        tokenizer=SimpleNamespace(pad_token_id=0),
        train_dataset=range(4),
        inference_engine_client=None,
        trajectory_runner=RecordedRows(),
        context=None,
        callbacks=[],
    )
    trainer.policy_model = SimpleNamespace(actor_infos=[SimpleNamespace(rank=SimpleNamespace(dp_size=3))])
    return trainer


def test_step_wise_informative_tokens_include_earlier_turns(reward_trainer):
    reward_trainer.cfg.trainer.step_wise_training = True
    trajectory = {
        "prompt_token_ids": [[1]] * 6,
        "response_ids": [[2, 3, 4], [2], [2], [2, 3], [2], [2]],
        "loss_masks": [[1, 1, 1], [1], [1], [1, 0], [1], [1]],
        "is_last_step": [False, True, True, False, True, True],
        "rewards": [0.0, 1.0, 0.0, 0.0, 1.0, 1.0],
    }
    reward_trainer.postprocess_trajectory_batch(trajectory, ["a", "a", "a", "b", "b", "b"])

    # Group b's earlier zero reward leaves its two equal final rewards uninformative.
    metrics = reward_trainer.all_metrics
    assert metrics["reward/avg_raw_reward"] == 0.75
    assert metrics["reward/informative_group_fraction"] == 0.5
    assert metrics["reward/informative_tokens"] == 5
    assert metrics["reward/informative_token_fraction"] == 5 / 8


def test_informative_groups_and_final_advantages_weight_only_loss_tokens(reward_trainer):
    trainer = reward_trainer
    trajectory = {
        "prompt_token_ids": [[1]] * 4,
        "response_ids": [[2, 3, 4, 5]] * 4,
        "loss_masks": [[1, 0, 0, 1], [1, 1, 0, 0], [1, 1, 0, 1], [1, 1, 1, 1]],
        "rewards": [1.0, 0.0, 1.0, 1.0],
        "loop_advantages": [[0.0] * 4, [0.0] * 4, [-0.1, 0.0, -0.1, 0.0], [0.0] * 4],
    }
    uids = ["a", "a", "b", "b"]
    batch = trainer.postprocess_trajectory_batch(trajectory, uids)
    data = trainer.convert_to_training_input(batch, uids)
    trainer.finalize_advantages_for_training(trainer.compute_advantages(data))

    # Only group a varies. In group b, one of the two penalized tokens is masked.
    metrics = trainer.all_metrics
    assert metrics["reward/informative_group_fraction"] == 0.5
    assert metrics["reward/informative_tokens"] == 4
    assert metrics["reward/informative_token_fraction"] == pytest.approx(4 / 11)
    assert metrics["rollout/nonzero_advantage_tokens"] == 5
    assert metrics["rollout/nonzero_advantage_token_fraction"] == pytest.approx(5 / 11)


def assert_batch_exact(actual, expected):
    assert actual.keys() == expected.keys()
    for key, value in expected.items():
        if value is None:
            assert actual[key] is None
        else:
            assert actual[key].dtype == value.dtype
            assert torch.equal(actual[key].view(torch.uint8), value.view(torch.uint8)), key
    assert actual.metadata.keys() == expected.metadata.keys()
    for key, value in expected.metadata.items():
        if isinstance(value, np.ndarray):
            np.testing.assert_array_equal(actual.metadata[key], value)
        else:
            assert actual.metadata[key] == value
    assert actual.routed_expert_rows.response_len == expected.routed_expert_rows.response_len
    assert actual.routed_expert_rows.num_experts == expected.routed_expert_rows.num_experts
    for row, reference in zip(actual.routed_expert_rows.rows, expected.routed_expert_rows.rows, strict=True):
        assert row.dtype == reference.dtype
        np.testing.assert_array_equal(row, reference)
    torch.testing.assert_close(actual.routed_experts_tensor(), expected.routed_experts_tensor(), rtol=0, atol=0)


@pytest.mark.parametrize("dp_size", [1, 3, 8])
@pytest.mark.parametrize("estimator", ["rloo", "rloo_n", "grpo"])
@pytest.mark.parametrize("loop_channel", [False, True, "first", "last"])
def test_dp_slices_with_fields_and_longest_rows_on_other_ranks_match_driver(dp_size, estimator, loop_channel):
    cfg = get_default_config()
    algorithm = cfg.trainer.algorithm
    algorithm.advantage_estimator = estimator
    algorithm.group_advantage_min_size = 2 if estimator == "rloo_n" else None
    algorithm.enable_token_reward_channel = True
    invariant = resolve_group_advantage_invariant(
        advantage_estimator=estimator,
        physical_group_size=4,
        minimum_group_size=algorithm.group_advantage_min_size,
    )
    with open_dict(algorithm):
        algorithm.resolved_group_advantage = invariant.to_config()
    groups = []
    for index in range(6):
        lengths = [0 if index in (2, 3) else 1, 2, 3, 9 if index == 5 else 4]
        rewards = [-0.0, -0.0, 0.0, -0.0] if index == 1 else [9.0 if index == 3 else 0.0, 1.0, 3.0, 2.0]
        batch = {
            "prompt_token_ids": [[index + 1] * (7 if index == 5 else 2) for _ in lengths],
            "response_ids": [
                ([10 + index] + [20 + row] * (length - 1)) if length else [] for row, length in enumerate(lengths)
            ],
            "loss_masks": [[1] * length for length in lengths],
            "rewards": rewards,
            "is_last_step": [True] * 4,
            "stop_reasons": ["stop", "length", None, "stop"],
        }
        if loop_channel is True or (loop_channel == "first" and index == 0) or (loop_channel == "last" and index == 5):
            batch["loop_advantages"] = [[0.0] * length for length in lengths]
            batch["reasoning_span_violations"] = [int(length > 0) for length in lengths]
            batch["reasoning_span_violation_tokens"] = [[0] if length else [] for length in lengths]
            batch["reasoning_span_token_penalties"] = [0.25 if length else 0.0 for length in lengths]
        if index % 2 == 0:
            batch["rewards"] = [
                [0.0] * (length - 1) + [reward] if length else [] for length, reward in zip(lengths, rewards)
            ]
        if index == 0:
            batch["rewards"][1] = [0.25, 0.75]
            batch["rewards"][0] = [-0.0]
        if index >= 4:
            batch["rollout_logprobs"] = [np.full(length, -1.25, dtype=np.float32) for length in lengths]
            batch["rollout_routed_experts"] = [np.full((length, 3, 2), index, dtype=np.uint8) for length in lengths]
            batch["token_level_shaping"] = [[-0.5] * length for length in lengths]
            batch["response_span_tags"] = [[2] * length for length in lengths]
            batch["exclude_from_baseline"] = [False, False, True, False]
        groups.append(RolloutGroup(batch, f"g{index}", index % 2, {"uid": f"g{index}"}))

    batches = [group.trajectory_batch for group in groups]
    facts = [RowFacts.from_batch(batch) for batch in batches]
    uids = [group.uid for group in groups for _ in group.trajectory_batch["response_ids"]]
    layout = dict(
        global_step=7,
        uids=uids,
        rollout_staleness=[2 - group.policy_step for group in groups for _ in group.trajectory_batch["response_ids"]],
        num_experts=128,
    )
    worker_plan = BatchPlan(
        facts=tuple(facts), fields=BatchFields.from_groups([group.fields for group in facts]), **layout
    )
    normalized = normalize_trajectory_batches(
        batches, fields=BatchFields.from_groups([BatchFields.from_batch(batch) for batch in batches])
    )
    if loop_channel:
        active = range(24) if loop_channel is True else range(4) if loop_channel == "first" else range(20, 24)
        violations = [int(row in active and row not in (8, 12)) for row in range(24)]
        assert normalized["reasoning_span_violations"] == violations
        assert normalized["reasoning_span_violation_tokens"] == [[0] if value else [] for value in violations]
        assert normalized["reasoning_span_token_penalties"] == [0.25 * value for value in violations]
        lengths = [1, 2, 3, 4] * 6
        lengths[8] = lengths[12] = 0
        lengths[-1] = 9
        assert normalized["loop_advantages"] == [[0.0] * length for length in lengths]
    normalized["rewards"] = token_reward_rows(normalized["rewards"], normalized["response_ids"])
    whole_plan = BatchPlan(
        facts=(RowFacts.from_batch(normalized),), fields=BatchFields.from_batch(normalized), **layout
    )
    whole = assemble_slice(whole_plan, range(len(uids)), normalized, pad_token_id=0, algorithm=algorithm)
    # This oracle sums the full token-width reward tensors through the public estimator.
    whole["advantages"], _ = compute_advantages_and_returns(
        token_level_rewards=whole["rewards"],
        response_mask=whole["response_mask"],
        index=uids,
        adv_estimator=algorithm.advantage_estimator,
        config=algorithm,
        gamma=algorithm.gamma,
        grpo_norm_by_std=algorithm.grpo_norm_by_std,
        exclude_from_baseline=whole.metadata.get("exclude_from_baseline"),
        group_advantage_invariant=invariant,
    )
    whole.metadata.update(pad_size=0, global_step=7)
    for rank, expected in enumerate(whole.chunk(whole.batch_size // dp_size)):
        rows = worker_plan.rank_rows(rank, dp_size)
        indices = worker_plan.group_indices(rank, dp_size)
        actual = assemble_rank_slice(
            worker_plan, indices, [batches[index] for index in indices], rows, pad_token_id=0, algorithm=algorithm
        )
        # The collective boundary supplies scores contributed by every other DP slice.
        other_scores = whole["rewards"].sum(-1)
        other_scores[rows.start : rows.stop] = 0
        install_plan_advantages(
            actual,
            worker_plan,
            rows,
            algorithm,
            reduction=WorldReduction(lambda values, operation: values + other_scores, True),
        )
        assert_batch_exact(actual, expected)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({}, None),
        (
            {"trainer.algorithm.rloo_clamp_all_fail_positive_advantage": True},
            "rloo_clamp_all_fail_positive_advantage requires the rloo_n or rloo_n_pbs",
        ),
        (
            {
                "trainer.algorithm.rloo_clamp_all_fail_positive_advantage": True,
                "trainer.algorithm.advantage_estimator": "grpo",
            },
            "rloo_clamp_all_fail_positive_advantage requires the rloo_n or rloo_n_pbs",
        ),
        (
            {
                "trainer.algorithm.rloo_clamp_all_fail_positive_advantage": True,
                "trainer.algorithm.advantage_estimator": "rloo_n",
                "trainer.algorithm.group_advantage_min_size": 2,
                "generator.trajectory_reward_shaping.enabled": True,
            },
            None,
        ),
        (
            {
                "trainer.algorithm.rloo_clamp_all_fail_positive_advantage": True,
                "trainer.algorithm.advantage_estimator": "rloo_n",
                "trainer.algorithm.group_advantage_min_size": 2,
                "generator.loop_judge.enabled": True,
            },
            None,
        ),
        (
            {
                "trainer.algorithm.rloo_clamp_all_fail_positive_advantage": True,
                "trainer.algorithm.advantage_estimator": "rloo_n",
            },
            "rloo_clamp_all_fail_positive_advantage does nothing without",
        ),
        ({"batch.loop_advantages": [[0.0, 0.1]] * 4}, "g0.*nonzero loop credit"),
        ({"batch.teacher_evidence": [None] * 4}, "g0.*teacher evidence"),
        ({"batch.distillation": [None] * 4}, "g0.*teacher evidence"),
        ({"batch.student_topk_indices": [None] * 4}, "g0.*teacher evidence"),
        ({"batch.behavior_topk_logprobs": [None] * 4}, "g0.*teacher evidence"),
        ({"rows": 3}, "g0.*rows requiring DP padding"),
        (
            {
                "trainer.policy.megatron_config.moe_router_replay": True,
                "generator.engine_init_kwargs.enable_return_routed_experts": True,
                "batch.rollout_routed_experts": [np.zeros((2, 1, 1), dtype=np.uint8)] * 4,
            },
            "g0.*route dtype without the model expert count",
        ),
        ({"trainer.algorithm.use_kl_loss": True}, "reference-model objectives"),
        ({"trainer.algorithm.advantage_estimator": "reward"}, "configured loss and estimator"),
        ({"trainer.algorithm.policy_loss_type": "clip_cov"}, "configured loss and estimator"),
        ({"trainer.placement.colocate_all": True}, "colocated placement"),
        ({"trainer.algorithm.distillation": {}}, "distillation"),
        ({"trainer.trajectory_selector.type": "top_k"}, "trajectory selection"),
        ({"trainer.step_wise_training": True}, "step-wise training"),
        ({"trainer.algorithm.advantage_batch_normalize": True}, "advantage batch normalization"),
        (
            {
                "generator.trajectory_reward_shaping.enabled": True,
                "generator.trajectory_reward_shaping.loop.advantage_penalty_per_token": 0.1,
            },
            "loop advantage credit",
        ),
        (
            {
                "generator.trajectory_reward_shaping.enabled": True,
                "generator.trajectory_reward_shaping.reasoning_span.target": "marker",
                "generator.trajectory_reward_shaping.reasoning_span.penalty": 0.5,
            },
            "marker-target reasoning penalties",
        ),
        (
            {
                "generator.trajectory_reward_shaping.enabled": True,
                "generator.trajectory_reward_shaping.reasoning_span.target": "marker",
                "generator.trajectory_reward_shaping.reasoning_span.penalty": 0.5,
                "generator.trajectory_reward_shaping.closure_compiler.enabled": True,
            },
            "closure_compiler and reasoning_span marker charges",
        ),
        (
            {
                "generator.trajectory_reward_shaping.enabled": True,
                "generator.trajectory_reward_shaping.closure_compiler.enabled": True,
            },
            "closure compiler penalties",
        ),
        ({"trainer.policy.megatron_config.expert_tensor_parallel_size": 2, "model_experts": 4}, "ETP greater than one"),
        (
            {
                "trainer.policy.megatron_config.expert_tensor_parallel_size": None,
                "trainer.policy.megatron_config.tensor_model_parallel_size": 2,
                "model_experts": 4,
            },
            "ETP greater than one",
        ),
        (
            {
                "trainer.policy.megatron_config.expert_tensor_parallel_size": None,
                "trainer.policy.megatron_config.tensor_model_parallel_size": 2,
                "model_experts": 8,
                "model_type": "grug_moe",
            },
            "ETP greater than one",
        ),
        (
            {
                "trainer.policy.megatron_config.expert_tensor_parallel_size": None,
                "trainer.policy.megatron_config.tensor_model_parallel_size": 2,
            },
            None,
        ),
        (
            {"trainer.train_batch_size": 3, "trainer.policy_mini_batch_size": 3, "generator.n_samples_per_prompt": 3},
            "rows requiring DP padding",
        ),
        ({"trainer.dump_data_batch": True}, "dense batch dumping"),
    ],
)
def test_worker_batch_rejects_settings_and_rows_that_change_driver_training_semantics(
    tmp_path, overrides, message, monkeypatch
):
    cfg = get_default_config()
    cfg.trainer.batch_builder = "worker"
    cfg.trainer.logger = "console"
    cfg.trainer.algorithm.use_kl_loss = False
    cfg.trainer.placement.colocate_all = False
    cfg.trainer.policy.megatron_config.expert_tensor_parallel_size = 1
    cfg.trainer.placement.policy_num_nodes = 1
    cfg.trainer.placement.policy_num_gpus_per_node = 2
    cfg.trainer.train_batch_size = cfg.trainer.policy_mini_batch_size = 2
    cfg.trainer.micro_train_batch_size_per_gpu = cfg.trainer.micro_forward_batch_size_per_gpu = 1
    cfg.generator.n_samples_per_prompt = 2
    metadata = (
        {"model_type": overrides.get("model_type", "qwen2_moe"), "num_experts": overrides["model_experts"]}
        if "model_experts" in overrides
        else {"model_type": "qwen2"}
    )
    (tmp_path / "config.json").write_text(json.dumps(metadata))
    cfg.trainer.policy.model.path = str(tmp_path)
    batch = {
        "prompt_token_ids": [[1]] * 4,
        "response_ids": [[2, 3]] * 4,
        "loss_masks": [[1, 1]] * 4,
        "rewards": [[0.0, 1.0]] * 4,
    }
    for key, value in overrides.items():
        if key.startswith("batch."):
            batch[key.removeprefix("batch.")] = value
        elif key not in {"rows", "model_experts", "model_type"}:
            OmegaConf.update(cfg, key, value, merge=False, force_add=True)
    if "rows" in overrides:
        batch = {key: values[: overrides["rows"]] for key, values in batch.items()}

    if metadata["model_type"] == "grug_moe":
        monkeypatch.delitem(CONFIG_MAPPING._extra_content, "grug_moe", raising=False)

    def check():
        validate_cfg(cfg)
        group = AdmittedRollout(
            0, "g0", 0, len(batch["response_ids"]), sum(map(len, batch["response_ids"])), RowFacts.from_batch(batch)
        )
        plan_worker_batch(cfg, (group,), global_step=0, dp_size=2, max_staleness_steps=0, num_experts=None)

    if message is None:
        check()
    else:
        with pytest.raises(ValueError, match=message):
            check()


def test_worker_ratio_moments_match_known_finite_token_values():
    metrics = mismatch_ratio_metrics(
        torch.tensor([[-1.0, 0.0, 1.0, 2.0, float("nan")]]),
        torch.zeros(1, 5),
        torch.ones(1, 5),
        torch.zeros(1, 5),
        response_mask=torch.ones(1, 5),
        reduction=WorldReduction(lambda values, operation: values, True),
    )
    expected = {
        "log_ratio_mean_squared": 1.5,
        "lower_clip_pressure": 0.25,
        "upper_clip_pressure": 0.5,
        "log_ratio_abs_max": 2.0,
    }
    for scope in ("pooled", "staleness0"):
        assert {key: metrics[f"policy/mismatch/{scope}/{key}"] for key in expected} == expected


def test_ratio_windows_include_tool_positions_and_exclude_padding():
    # Internal tool output, a fully masked tail, and a short unmasked response.
    response = torch.arange(1200) < torch.tensor([[1200], [556], [200]])
    loss = response.clone()
    loss[0, 100:1100] = False
    loss[1, 300:] = False
    learner = torch.full(loss.shape, 1.0)
    learner[0, 1100:] = 3.0
    learner[~loss] = torch.nan
    sampler = torch.zeros_like(learner)
    staleness = torch.arange(3)[:, None].expand_as(loss)

    metrics = mismatch_ratio_metrics(learner, sampler, loss, staleness, response_mask=response)
    assert metrics["policy/mismatch/staleness0/pos_last256/selected_tokens"] == 100
    assert metrics["policy/mismatch/staleness1/pos_last256/selected_tokens"] == 0
    assert metrics["policy/mismatch/staleness1/pos_middle/selected_tokens"] == 44
    assert metrics["policy/mismatch/staleness2/pos_first256/selected_tokens"] == 200
    assert metrics["policy/mismatch/staleness2/pos_last256/selected_tokens"] == 200
    expected = (100 * 3 + 200 * 1) / 300
    assert metrics["policy/mismatch/pooled/pos_last256/log_ratio_abs_mean"] == pytest.approx(expected)

    monitor = LogRatioMonitor(learner.device)
    monitor.add(learner, sampler, loss, response_mask=response)
    assert monitor.metrics()["log_ratio_pos_last256/log_ratio_abs_mean"] == pytest.approx(expected)


def test_ratio_windows_with_no_selected_tokens():
    scores = torch.zeros(1, 300)
    response = torch.ones_like(scores)
    metrics = mismatch_ratio_metrics(scores, scores, scores, scores, response_mask=response)
    assert metrics["policy/mismatch/pooled/pos_last256/selected_tokens"] == 0
    assert "policy/mismatch/pooled/pos_last256/log_ratio_abs_mean" not in metrics

    monitor = LogRatioMonitor(scores.device)
    monitor.add(scores, scores, scores, response_mask=response)
    aggregate = monitor.metrics()
    assert aggregate["log_ratio_diagnostics_failed"] == 0
    assert aggregate["log_ratio_pos_last256/log_ratio_abs_mean"] == 0


def test_worker_ratio_keys_match_driver_for_mixed_staleness():
    learner = torch.tensor([[-1.0, 0.0], [1.0, 2.0]])
    sampler = torch.zeros_like(learner)
    mask = torch.ones_like(learner)
    staleness = torch.tensor([[0, 0], [1, 1]])
    driver = mismatch_ratio_metrics(learner, sampler, mask, staleness, response_mask=mask)
    worker = mismatch_ratio_metrics(
        learner,
        sampler,
        mask,
        staleness,
        response_mask=mask,
        reduction=WorldReduction(lambda values, operation: values, True),
    )
    assert worker.keys() == driver.keys() - WORKER_OMITTED_METRICS


def test_student_selected_teacher_preserves_tool_gaps_and_rejects_broadcast_candidates():
    first = align_student_topk([3, 4, 5], [1, 0, 1], [3, 5], [[3, 7], [9, 5]], [[-1, -2], [-2, -3]])
    batch = {
        "trajectory_ids": [TrajectoryID("a", 0), TrajectoryID("b", 0)],
        "prompt_token_ids": [[1], [1, 2]],
        "response_ids": [[3, 4, 5], [6]],
        "loss_masks": [[1, 0, 1], [1]],
        "student_topk_indices": [first.indices, np.array([[8, 9]], np.int32)],
        "behavior_topk_logprobs": [first.topk_logprobs, np.array([[-1, -4]])],
    }

    def request(evidence, width):
        return build_teacher_scoring_work(
            batch,
            route_ids=("r", "r"),
            teacher_id="teacher",
            tokenizer_fingerprint="shared",
            plan_version="v1",
            coefficient=1.0,
            route_weights=(1.0, 1.0),
            evidence=evidence,
            top_k=width,
        ).request

    selected = TeacherEvidenceKind.STUDENT_SELECTED_TOPK
    work = request(selected, 2)
    assert work.student_selected_mask.tolist() == [[True, False, True], [True, False, False]]
    valid = work.student_selected_mask
    assert work.student_topk_indices[valid].tolist() == [[3, 7], [9, 5], [8, 9]]
    assert work.behavior_topk_logprobs[valid].tolist() == [[-1, -2], [-2, -3], [-1, -4]]
    assert (work.student_topk_indices[~valid] == -1).all()
    assert work.behavior_topk_logprobs[~valid].isnan().all()

    batch["rollout_logprobs"] = [np.array([-1.0, 0.0, -2.0]), np.array([-5.0])]
    with pytest.raises(ValueError, match="sampled scores disagree"):
        request(selected, 2)
    batch["rollout_logprobs"][0][-1] = -3.0
    batch["behavior_topk_logprobs"][1] = np.array([[-1.0]])
    with pytest.raises(ValueError, match="width"):
        request(selected, 2)
    assert request(TeacherEvidenceKind.CHOSEN_TOKEN, None).student_topk_indices is None


def rollout_policy(width: int | None) -> RolloutContentPolicy:
    return RolloutContentPolicy(
        GroupAdmissionPolicy(
            GroupAdvantageInvariant.exact_physical(physical_group_size=1),
            rollout_logprobs_required=True,
            student_topk_width=width,
        ),
        GroupSelectionPolicy(None),
    )


@pytest.mark.parametrize(
    "scores, reason",
    [([-1.0, -0.7], "sampled scores disagree"), ([-0.7, -0.1], "exceed unit mass")],
)
def test_fresh_rollout_reports_candidate_validation_failure(scores, reason):
    batch = {
        "prompt_token_ids": [[1]],
        "response_ids": [[2]],
        "loss_masks": [[1]],
        "rollout_logprobs": [np.array([-0.7])],
        "student_topk_indices": [np.array([[2, 3]])],
        "behavior_topk_logprobs": [np.array([scores])],
        "rewards": [1.0],
    }
    with pytest.raises(TrainingGroupInvariantError, match=reason) as exc:
        rollout_policy(2).verdict(RolloutGroup(batch, "fresh", 1, {}))
    assert exc.value.rejections == (AdmissionRejection.MISSING_BEHAVIOR_TOPK,)


def test_rebatching_cannot_turn_missing_scores_into_required_scores():
    row = {"prompt_token_ids": [[1]], "response_ids": [[2]], "loss_masks": [[1]], "rewards": [1.0]}
    scored = dict(row, rollout_logprobs=[np.array([-0.7])])
    batch = concatenate_trajectory_batches([scored, row])
    with pytest.raises(ValueError, match="rollout_logprobs are required"):
        concatenate_trajectory_batches([batch], require_rollout_logprobs=True)


@pytest.mark.parametrize("missing", [0, 1])
def test_optional_sampled_scores_survive_mixed_batching(missing):
    group = {
        "prompt_token_ids": [[1]],
        "response_ids": [[2]],
        "loss_masks": [[1]],
        "rewards": [1.0],
        "student_topk_indices": [np.array([[2, 3]])],
        "behavior_topk_logprobs": [np.array([[-0.7, -2.0]])],
    }
    groups = [dict(group), dict(group)]
    groups[1 - missing]["rollout_logprobs"] = [np.array([-0.7])]
    policy = GroupAdmissionPolicy(
        GroupAdvantageInvariant.exact_physical(physical_group_size=1),
        rollout_logprobs_required=False,
        student_topk_width=2,
    )
    batch = concatenate_trajectory_batches(groups)
    assert all(entry.decision.accepted for entry in policy.evaluate_batch(batch, ["a", "b"]))
    selected = collate_response_topk(batch, (2, 1), 2)
    assert selected.indices.tolist() == [[[2, 3]], [[2, 3]]]
    assert selected.mask.all()
    required = rollout_policy(2).admission.evaluate_batch(batch, ["a", "b"])
    assert required[missing].decision.rejections == (AdmissionRejection.MISSING_ROLLOUT_LOGPROBS,)
    assert required[1 - missing].decision.accepted
    # A reported zero has the same numeric value as padding.
    batch["rollout_logprobs"][1 - missing][0] = 0.0
    with pytest.raises(ValueError, match="sampled scores disagree"):
        collate_response_topk(batch, (2, 1), 2)


@pytest.mark.parametrize(
    "probabilities,sampled,reason",
    [
        ([0.4, 0.1], 0.2, "outranks"),
        ([0.6, 0.3], 0.2, "exceed unit mass"),
        ([0.6, 0.3], 0.1, None),
        ([0.4, 0.3], 0.3, None),
        ([0.4, 0.3], 0.30000001, None),
    ],
)
def test_sample_outside_topk_respects_rank_and_total_mass(probabilities, sampled, reason):
    batch = {
        "prompt_token_ids": [[1]],
        "response_ids": [[4]],
        "loss_masks": [[1]],
        "rewards": [1.0],
        "student_topk_indices": [np.array([[2, 3]])],
        "behavior_topk_logprobs": [np.log([probabilities]).astype(np.float32)],
        "rollout_logprobs": [np.log([sampled])],
    }
    group = RolloutGroup(batch, "sample", 1, {})
    policy = rollout_policy(2)
    if reason:
        with pytest.raises(TrainingGroupInvariantError, match=reason):
            policy.verdict(group)
    else:
        assert policy.verdict(group).trainable


@pytest.mark.asyncio
@pytest.mark.parametrize("width", [0, 8], ids=["ppo", "ftpo"])
async def test_resume_regenerates_incompatible_groups_only_when_capture_is_enabled(
    tmp_path, width, monkeypatch, config
):
    def rollout(uid, ids=None, scores=None):
        batch = {
            "prompt_token_ids": [[1]],
            "response_ids": [[2]],
            "loss_masks": [[1]],
            "rollout_logprobs": [np.array([-0.7])],
            "rewards": [1.0],
        }
        if ids is not None:
            batch["student_topk_indices"] = [np.array([ids], dtype=np.int32)]
            batch["behavior_topk_logprobs"] = [np.array([scores], dtype=np.float32)]
        return RolloutGroup(batch, uid, 7, {"uid": uid})

    saved_ids = list(range(2, 10))
    saved_scores = [-0.7, -2, -3, -4, -5, -6, -7, -8]
    saved_groups = [
        rollout("missing"),
        rollout("narrow", [2, 3], [-0.7, -2]),
        rollout("duplicate", [2, *range(2, 9)], saved_scores),
        rollout("mismatched", saved_ids, [-1.0, *saved_scores[1:]]),
        rollout("matching", saved_ids, saved_scores),
    ]
    uids = [group.uid for group in saved_groups]
    original = RolloutBuffer(RolloutBufferConfig(len(uids), len(uids), 1, BatchPolicy.FULL_BATCH, None, None))
    payloads = ObjectStorePayloads(str(tmp_path))
    writer = payloads.writer(SimpleNamespace(commit=SimpleNamespace(remote=original.commit)), rollout_policy(None))
    await original.publish(7)
    for group in saved_groups:
        await writer.write_rollout(await original.acquire_lease(), group)

    class Prompts(list):
        def uid(self, index):
            return self[index]

    # Keep the real loader and buffer. Only replace the Ray actor boundary.
    restored = None

    def local_buffer(config):
        nonlocal restored
        restored = RolloutBuffer(config)
        return SimpleNamespace(
            commit=SimpleNamespace(remote=restored.commit),
            restore=SimpleNamespace(remote=restored.restore),
            publish=SimpleNamespace(remote=restored.publish),
            admit=SimpleNamespace(remote=restored.admit),
            payload_refs=SimpleNamespace(remote=AsyncMock(side_effect=restored.payload_refs)),
        )

    monkeypatch.setattr("skyrl_train.rollouts.context.start_rollout_buffer", local_buffer)
    cfg = config if width else get_default_config()
    cfg.trainer.algorithm.off_policy_correction = "none"
    cfg.trainer.logger = "console"
    cfg.generator.n_samples_per_prompt = 1
    cfg.generator.sampling_params.logprobs = width
    cfg.trainer.train_batch_size = len(uids)
    cfg.trainer.policy_mini_batch_size = len(uids)
    cfg.trainer.placement.colocate_all = False
    cfg.trainer.placement.policy_num_gpus_per_node = 1
    cfg.trainer.placement.ref_num_gpus_per_node = 1
    cfg.trainer.rollout_buffer.max_staleness_steps = 3
    cfg.trainer.rollout_buffer.dispatch_batches = 1
    cfg.trainer.rollout_buffer.object_store_root = str(tmp_path)
    cfg.trainer.rollout_spans = False
    validate_cfg(cfg)
    prompts = Prompts([*uids, "in-flight"])
    saved = TrainingContextState(
        PromptLoaderState({"epoch": 0, "position": 0}, [{"uid": "in-flight"}]), original.snapshot().ready, str(tmp_path)
    )
    # Batch 7 fits the staleness limit but lies outside step 6's one-batch window.
    with pytest.raises(ValueError, match="dispatch window"):
        await TrainingContext.from_config(cfg, prompts, workers=None).load_state_dict(saved, next_step=6)

    context = TrainingContext.from_config(cfg, prompts, workers=None)
    await context.load_state_dict(saved, next_step=7)
    retained = [group.verdict.uid for group in restored.snapshot().ready]
    retried = [prompt["uid"] for prompt in context.loader.state_dict().retries]
    assert retained == (["matching"] if width else uids)
    assert retried == ([*uids[:-1], "in-flight"] if width else ["in-flight"])
    for item in restored.snapshot().ready:
        fields = item.verdict.row_facts.fields.present
        assert ("student_topk_indices" in fields) == bool(width)
        assert ("behavior_topk_logprobs" in fields) == bool(width)

    context._failure = asyncio.get_running_loop().create_future()
    await context.publish(7)
    fresh_ids = [2, *range(10, 17)]
    fresh_scores = [-0.7, -3, -4, -5, -6, -7, -8, -9]
    if width:
        for uid in uids[:-1]:
            prompt = context.loader.next_prompt(live=retained)
            assert prompt["uid"] == uid
            await context._writer.write_rollout(await restored.acquire_lease(), rollout(uid, fresh_ids, fresh_scores))

    groups, _ = await context.next_batch(stall_timeout=5, on_admitted=AsyncMock())
    batch = concatenate_trajectory_batches([group.trajectory_batch for group in groups])
    assert sorted(group.uid for group in groups) == sorted(uids)
    if width:
        selected = collate_response_topk(batch, (len(uids), 1), width)
        for row, group in enumerate(groups):
            ids, scores = (saved_ids, saved_scores) if group.uid == "matching" else (fresh_ids, fresh_scores)
            assert selected.indices[row, 0].tolist() == ids
            assert selected.logprobs[row, 0].tolist() == pytest.approx(scores)
    else:
        assert "student_topk_indices" not in batch and "behavior_topk_logprobs" not in batch


def test_training_batch_is_the_first_skyrl_import_of_a_ray_worker():
    """Unpickling a batch imports its module before any other SkyRL code, so an import cycle there kills the worker."""
    subprocess.run([sys.executable, "-c", "import skyrl_train.training_batch"], check=True)
