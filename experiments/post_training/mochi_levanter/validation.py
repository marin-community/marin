# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Check each Mochi driver configuration before reserving its Iris GPU gang."""

from omegaconf import DictConfig
from skyrl_train.config.objective_spec import CorrectionAction, TokenRule, off_policy_correction

from experiments.post_training.mochi_assets import MOCHI_STEP_400407_EXPORT
from experiments.post_training.mochi_levanter.optimizer import MuonHSettings
from experiments.post_training.mochi_levanter.replay_online import CONTEXT_LENGTH, RESPONSE_LENGTH

RECEIVERS = 16


def _validate_layout(cfg: DictConfig, *, policy_hosts: int, engines: int) -> None:
    trainer = cfg.trainer
    placement = trainer.placement
    if (
        trainer.strategy != "levanter"
        or trainer.policy.model.source_uri.rstrip("/") != MOCHI_STEP_400407_EXPORT
        or placement.policy_num_nodes != policy_hosts
        or placement.policy_num_gpus_per_node != 4
    ):
        raise ValueError(f"Expected Mochi step 400407 on {policy_hosts} four-GPU policy hosts")
    generator = cfg.generator
    geometry = (
        generator.num_inference_engines,
        generator.inference_engine_tensor_parallel_size,
        generator.inference_engine_pipeline_parallel_size,
        generator.inference_engine_data_parallel_size,
        generator.inference_engine_expert_parallel_size,
    )
    if geometry != (engines, 1, 1, RECEIVERS, RECEIVERS) or placement.colocate_all:
        raise ValueError(f"Expected {engines} separate DP=EP={RECEIVERS}, TP=PP=1 engines, got {geometry}")
    if (
        generator.backend != "vllm"
        or generator.enforce_eager
        or generator.engine_init_kwargs.max_model_len != CONTEXT_LENGTH
    ):
        raise ValueError("The publication benchmark requires compiled vLLM at 262144 context")
    if generator.weight_sync_transport != "expert_block" or not generator.expert_block_sync.verify:
        raise ValueError("Require expert-block sync with verification")


def validate_publication(cfg: DictConfig) -> None:
    """Require the half-rack native senders and independently loaded vLLM receivers."""
    _validate_layout(cfg, policy_hosts=4, engines=1)
    generator = cfg.generator
    if generator.enable_http_endpoint or generator.enable_prefix_caching or cfg.trainer.model_load_retry.max_retries:
        raise ValueError("Disable the HTTP endpoint, prefix caching and load retries for this standalone run")


def validate_capture(cfg: DictConfig) -> None:
    """Require long continuations and complete replay inputs."""
    validate_publication(cfg)
    options = cfg.generator.engine_init_kwargs
    sampling = cfg.generator.sampling_params
    if (
        not options.enable_return_routed_experts
        or options.logprobs_mode != "processed_logprobs"
        or options.generation_config != "vllm"
        or sampling.max_generate_length != RESPONSE_LENGTH
    ):
        raise ValueError("Long capture requires 16384 generated tokens with routes and processed vLLM logprobs")


def learner_optimizer(optimizer: DictConfig) -> MuonHSettings:
    """Translate the Mochi recipe before launching the JAX workers."""
    if (
        optimizer.scheduler != "constant_with_warmup"
        or optimizer.num_warmup_steps != 0
        or optimizer.get("lr_warmup_steps_ratio")
    ):
        raise ValueError("The native Mochi learner requires a constant learning rate without warmup")
    if optimizer.optimizer != "MuonH" or optimizer.max_grad_norm != 0 or optimizer.weight_decay != 0:
        raise ValueError("Expected unclipped MuonH without weight decay")
    beta1, beta2 = optimizer.adam_betas
    return MuonHSettings(learning_rate=optimizer.lr, beta1=beta1, beta2=beta2, **dict(optimizer.optimizer_kwargs))


def validate_learner(cfg: DictConfig) -> None:
    """Reject objectives whose semantics cannot be reproduced by the single-forward learner."""
    trainer = cfg.trainer
    if trainer.placement.policy_num_nodes == 16:
        engines = cfg.generator.num_inference_engines
        if engines not in (8, 12):
            raise ValueError("Expected eight or twelve inference engines with 16 learner hosts")
        _validate_layout(cfg, policy_hosts=16, engines=engines)
    else:
        _validate_layout(cfg, policy_hosts=12, engines=1)
    algorithm = trainer.algorithm
    policy = trainer.policy
    generation = cfg.generator
    if (
        generation.r3_transport != "by_value"
        or not generation.engine_init_kwargs.enable_return_routed_experts
        or generation.sampling_params.top_p != 1
        or trainer.batch_builder != "driver"
        or trainer.offload_optimizer_during_rollouts
        or trainer.step_wise_training
    ):
        raise ValueError("Expected whole-trajectory Mochi training with by-value router replay")
    if (
        algorithm.advantage_estimator != "rloo_n"
        or algorithm.policy_loss_type != "regular"
        or algorithm.loss_reduction != "token_mean"
        or algorithm.use_kl_loss
        or algorithm.use_kl_in_reward
        or (algorithm.eps_clip_low, algorithm.eps_clip_high) != (0.2, 0.2)
        or off_policy_correction(algorithm).rules != (TokenRule(CorrectionAction.TRUNCATE, high=2.0),)
        or trainer.train_batch_size != trainer.policy_mini_batch_size
        or trainer.update_epochs_per_batch != 1
    ):
        raise ValueError("Expected one RLOO-N PPO update with token TIS capped at two")
    learner_optimizer(policy.optimizer_config)
