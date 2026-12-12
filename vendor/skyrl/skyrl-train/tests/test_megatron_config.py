"""Megatron configuration remains independent of GPU package imports."""

import sys

import pytest
from omegaconf import open_dict

from skyrl_train.config.utils import get_default_config
from skyrl_train.config.driver_validation import validate_cfg


def test_flash_attention_config_validates_without_fa2(monkeypatch):
    config = get_default_config()
    config.trainer.strategy = "megatron"
    config.trainer.flash_attn = True
    config.trainer.policy.model.path = "Qwen/Qwen3-0.6B"
    config.trainer.logger = "console"
    monkeypatch.setitem(sys.modules, "flash_attn", None)

    # A valid FA3 configuration must not require FA2's separate Python module.
    assert validate_cfg(config) is None


def test_chunked_sizing_accepts_ppo_and_rejects_incompatible_execution():
    config = get_default_config()
    config.trainer.strategy = "megatron"
    config.trainer.policy.model.path = "Qwen/Qwen3-0.6B"
    config.trainer.logger = "console"
    megatron = config.trainer.policy.megatron_config
    with open_dict(megatron):
        megatron.output_projection_chunk_size = 1024
        megatron.memory_profile = {
            "enabled": True,
            "max_sequence_length": 2048,
            "valid_token_counts": [512],
            "minimum_headroom_fraction": 0.1,
        }
    assert validate_cfg(config) is None

    # The default trained bound is 512 prompt plus 1024 generated tokens; sizing must cover it.
    config.generator.sampling_params.max_generate_length = 2048
    with pytest.raises(ValueError, match="below the trained sequence bound"):
        validate_cfg(config)
    config.generator.sampling_params.max_generate_length = 1024
    assert validate_cfg(config) is None

    megatron.tensor_model_parallel_size = 2
    with pytest.raises(ValueError, match="requires TP1"):
        validate_cfg(config)
    megatron.tensor_model_parallel_size = 1
    config.trainer.policy.optimizer_config.optimizer = "muonh"
    config.trainer.policy.optimizer_config.weight_decay = 0.0
    assert validate_cfg(config) is None


def test_deterministic_kernel_request_is_local_to_the_policy_actor(monkeypatch):
    from skyrl_train import trainer

    cfg = get_default_config()
    cfg.trainer.strategy = "megatron"
    cfg.trainer.algorithm.use_kl_loss = True
    cfg.trainer.placement.colocate_all = False
    cfg.trainer.placement.colocate_policy_ref = False
    cfg.trainer.policy.nccl_buffer_size_bytes = 4194304
    cfg.trainer.ref.nccl_buffer_size_bytes = 8388608
    assert not cfg.trainer.policy.megatron_config.request_deterministic_kernels
    cfg.trainer.policy.megatron_config.request_deterministic_kernels = True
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
