# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Check each Mochi driver configuration before reserving its Iris GPU gang."""

from omegaconf import DictConfig, OmegaConf
from skyrl_train.config.driver_validation import moe_router_replay_requested
from skyrl_train.config.objective_spec import CorrectionAction, TokenRule, off_policy_correction

from experiments.post_training.mochi_assets import MOCHI_ENGINES_PER_RACK, MOCHI_STEP_400407_EXPORT
from experiments.post_training.mochi_levanter.learner_process import GPUS_PER_HOST, TRAINING_HOSTS
from experiments.post_training.mochi_levanter.optimizer import learner_optimizer
from experiments.post_training.mochi_levanter.replay_online import CONTEXT_LENGTH

RECEIVERS = 16


def _validate_layout(cfg: DictConfig, *, policy_hosts: int, engines: int) -> None:
    trainer = cfg.trainer
    placement = trainer.placement
    if (
        trainer.strategy != "levanter"
        or trainer.policy.model.source_uri != MOCHI_STEP_400407_EXPORT
        or placement.policy_num_nodes != policy_hosts
        or placement.policy_num_gpus_per_node != GPUS_PER_HOST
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
    # SkyRL reserves a dedicated group before inference only for strict spread or a policy selector.
    selector = OmegaConf.select(cfg, "runtime.placement.policy")
    if placement.policy_per_gpu_bundles or not (placement.policy_strict_spread_pg or selector):
        raise ValueError(
            "Mochi needs whole-host policy bundles. Disable policy_per_gpu_bundles and set "
            "policy_strict_spread_pg or a runtime.placement.policy selector."
        )
    if (
        generator.backend != "vllm"
        or generator.enforce_eager
        or generator.engine_init_kwargs.max_model_len != CONTEXT_LENGTH
    ):
        raise ValueError("Mochi training requires compiled vLLM at 262144 context")
    if generator.weight_sync_transport != "expert_block" or not generator.expert_block_sync.verify:
        raise ValueError("Require expert-block sync with verification")


def validate_learner(cfg: DictConfig) -> None:
    """Reject objectives whose semantics cannot be reproduced by the single-forward learner."""
    trainer = cfg.trainer
    if not moe_router_replay_requested(cfg):
        raise ValueError(
            "Mochi requires trainer.policy.megatron_config.moe_router_replay=true to retain captured routes"
        )
    small_hosts, large_hosts = TRAINING_HOSTS
    if trainer.placement.policy_num_nodes == large_hosts:
        engines = cfg.generator.num_inference_engines
        if engines < 2 * MOCHI_ENGINES_PER_RACK or engines % MOCHI_ENGINES_PER_RACK:
            raise ValueError("Expected at least two complete inference racks with 16 learner hosts")
        _validate_layout(cfg, policy_hosts=large_hosts, engines=engines)
    else:
        _validate_layout(cfg, policy_hosts=small_hosts, engines=1)
    algorithm = trainer.algorithm
    if algorithm.use_entropy_loss:
        raise ValueError("Mochi reports policy entropy but does not optimize an entropy penalty")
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
    ):
        raise ValueError("Expected one RLOO-N PPO update with token TIS capped at two")
    learner_optimizer(policy.optimizer_config)
