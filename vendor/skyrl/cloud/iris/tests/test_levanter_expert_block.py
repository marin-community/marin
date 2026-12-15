"""Configuration checks for the native learner's expert-block publication path."""

import pytest
from omegaconf import open_dict

from marinskyrl.inference_placement import validate_expert_block_transport
from skyrl_train.config.utils import get_default_config


def test_native_publication_uses_separate_verified_workers_without_megatron():
    cfg = get_default_config()
    cfg.trainer.strategy = "levanter"
    cfg.trainer.placement.colocate_all = False
    with open_dict(cfg.trainer.policy):
        del cfg.trainer.policy.megatron_config
    cfg.generator.inference_engine_tensor_parallel_size = 1
    cfg.generator.inference_engine_pipeline_parallel_size = 1
    cfg.generator.inference_engine_data_parallel_size = 16
    cfg.generator.inference_engine_expert_parallel_size = 16
    cfg.generator.weight_sync_transport = "expert_block"
    cfg.generator.expert_block_sync.verify = True
    with open_dict(cfg.generator.engine_init_kwargs):
        cfg.generator.engine_init_kwargs.moe_backend = "triton"
    validate_expert_block_transport(cfg)

    cfg.trainer.placement.colocate_all = True
    with pytest.raises(ValueError, match="separate vLLM workers"):
        validate_expert_block_transport(cfg)
    cfg.trainer.placement.colocate_all = False
    cfg.generator.expert_block_sync.verify = False
    with pytest.raises(ValueError, match="verify=true"):
        validate_expert_block_transport(cfg)
