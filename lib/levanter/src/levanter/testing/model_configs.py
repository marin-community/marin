# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

from levanter.layers.attention import AttentionBackend
from levanter.models.llama import LlamaConfig
from levanter.models.snowball import SnowballConfig


def llama_test_config(
    attention_backend: AttentionBackend = AttentionBackend.VANILLA,
    num_kv_heads: int = 4,
    seq_len: int = 64,
) -> LlamaConfig:
    return LlamaConfig(
        max_seq_len=seq_len,
        hidden_dim=32,
        intermediate_dim=64,
        num_layers=2,
        num_heads=4,
        num_kv_heads=num_kv_heads,
        gradient_checkpointing=False,
        attn_backend=attention_backend,
        flash_attention_block_size=8 if attention_backend == AttentionBackend.DEFAULT else None,
    )


def snowball_test_config(**overrides) -> SnowballConfig:
    base = dict(
        vocab_size=48,
        hidden_dim=32,
        intermediate_dim=64,
        shared_expert_intermediate_dim=48,
        num_experts=8,
        num_experts_per_token=2,
        num_layers=5,  # layer 3 => i%4==3 long; layer 4 => last long; 0..2 short
        num_heads=4,
        num_kv_heads=2,
        head_dim=12,  # 4*12=48 != hidden(32): q_proj is non-square, catches transpose bugs
        max_seq_len=32,
        sliding_window=4,
        qk_mult=1.37,
        layer_norm_eps=1e-5,
        initializer_std=0.02,
        # These are model-graph correctness tests at tiny seq lengths (8-10). Force the portable,
        # numerically-exact reference kernel so they run identically on CPU/GPU/TPU; the platform
        # default would pick TPU Splash, which requires the KV length to be a multiple of 128.
        attention_implementation="reference",
    )
    base.update(overrides)
    return SnowballConfig(**base)
