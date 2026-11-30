"""Megatron configuration remains independent of GPU package imports."""

import sys

import pytest
from omegaconf import open_dict

from skyrl_train import objective  # noqa: F401 - populate the policy-loss registry validate_cfg asserts on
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
    with open_dict(config.generator.engine_init_kwargs):
        config.generator.engine_init_kwargs.enable_return_routed_experts = True
    with open_dict(megatron):
        megatron.moe_router_replay = True
        megatron.output_projection_chunk_size = 1024
        megatron.memory_profile = {
            "enabled": True,
            "max_sequence_length": 1024,
            "valid_token_counts": [512],
            "minimum_headroom_fraction": 0.1,
        }
    assert validate_cfg(config) is None

    megatron.tensor_model_parallel_size = 2
    with pytest.raises(ValueError, match="requires TP1"):
        validate_cfg(config)
    megatron.tensor_model_parallel_size = 1
    config.trainer.policy.optimizer_config.optimizer = "muonh"
    config.trainer.policy.optimizer_config.weight_decay = 0.0
    assert validate_cfg(config) is None
    config.trainer.policy.megatron_config.tensor_model_parallel_size = 2
    with pytest.raises(ValueError, match="requires TP1"):
        validate_cfg(config)


def test_fp32_lm_head_accepts_pp_cp_ep_layouts_and_rejects_unsupported_configs():
    config = get_default_config()
    config.trainer.strategy = "megatron"
    config.trainer.logger = "console"
    config.trainer.use_sample_packing = True
    config.trainer.placement.policy_num_nodes = 24
    config.trainer.placement.ref_num_nodes = 24
    config.trainer.placement.colocate_all = False
    config.trainer.policy.megatron_config.pipeline_model_parallel_size = 24
    config.trainer.policy.megatron_config.context_parallel_size = 4
    config.trainer.policy.megatron_config.expert_model_parallel_size = 4
    config.trainer.policy.megatron_config.tensor_model_parallel_size = 1
    config.trainer.policy.megatron_config.fp32_lm_head = True
    config.trainer.ref.megatron_config.fp32_lm_head = True
    assert validate_cfg(config) is None

    bad_tp = get_default_config()
    bad_tp.trainer.strategy = "megatron"
    bad_tp.trainer.logger = "console"
    bad_tp.trainer.policy.megatron_config.tensor_model_parallel_size = 2
    bad_tp.trainer.policy.megatron_config.fp32_lm_head = True
    with pytest.raises(ValueError, match="tensor_model_parallel_size == 1"):
        validate_cfg(bad_tp)

    bad_deferred = get_default_config()
    bad_deferred.trainer.strategy = "megatron"
    bad_deferred.trainer.logger = "console"
    bad_deferred.trainer.ref.megatron_config.fp32_lm_head = True
    bad_deferred.trainer.ref.megatron_config.transformer_config_kwargs = {"defer_embedding_wgrad_compute": True}
    with pytest.raises(ValueError, match="defer_embedding_wgrad_compute"):
        validate_cfg(bad_deferred)
