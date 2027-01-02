# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

import importlib

import haliax as hax
import numpy as np
import pytest
import jax
import jax.numpy as jnp
from jax import random
from levanter.layers.rotary_named import RotaryEmbeddings
from levanter.testing.helpers import skip_if_no_torch
from transformers import LlamaConfig

from levanter.layers.rotary import (
    DefaultRotaryEmbeddingsConfig,
    Llama3RotaryEmbeddingsConfig,
    YarnRotaryEmbeddingsConfig,
)
from levanter.layers.rotary_native import apply_rotary
from levanter.layers.rotary_named import _rotate_half as levanter_rotate_half
from levanter.models.apertus import ApertusConfig
from levanter.models.gemma import Gemma3Config
from levanter.models.llama import LlamaConfig as LevanterLlamaConfig
from levanter.testing.model_configs import llama_test_config


@skip_if_no_torch
@pytest.mark.parametrize("test_seq_len", [64, 128, 256])
def test_apply_rotary_pos_emb(test_seq_len):
    import torch  # noqa: PLC0415  # optional dep: torch
    from transformers.models.llama import modeling_llama  # noqa: PLC0415  # optional dep: torch

    LlamaRotaryEmbedding = modeling_llama.LlamaRotaryEmbedding
    hf_apply_rotary_pos_emb = modeling_llama.apply_rotary_pos_emb
    hf_rotate_half = modeling_llama.rotate_half

    def assert_equal_out(hax_out, torch_out: torch.Tensor):
        assert np.isclose(
            torch_out.numpy(), np.array(hax_out.array), rtol=1e-2, atol=1e-2
        ).all(), f"{torch_out} != {hax_out}"

    def named_array_to_tensor(named_array):
        return torch.from_numpy(np.array(named_array.array))

    _llama_config = llama_test_config()
    Pos = _llama_config.max_Pos
    Heads = _llama_config.attention_config().Heads
    HeadSize = _llama_config.attention_config().HeadSize
    Batch = hax.Axis("batch", 3)

    # note here we switch Heads and Pos for the shape of the output tensors
    q = hax.random.normal(random.PRNGKey(0), (Batch, Pos, Heads, HeadSize))
    k = hax.random.normal(random.PRNGKey(1), (Batch, Pos, Heads, HeadSize))

    # Check the output of _rotate_half() from levanter and hf
    levanter_out_rf_q = levanter_rotate_half(q, HeadSize)
    levanter_out_rf_k = levanter_rotate_half(k, HeadSize)

    q_tensor = named_array_to_tensor(q).transpose(1, 2)  # needed for HF
    k_tensor = named_array_to_tensor(k).transpose(1, 2)
    hf_out_rf_q = hf_rotate_half(q_tensor).transpose(1, 2)  # re-transpose to match levanter
    hf_out_rf_k = hf_rotate_half(k_tensor).transpose(1, 2)

    assert_equal_out(levanter_out_rf_q, hf_out_rf_q)
    assert_equal_out(levanter_out_rf_k, hf_out_rf_k)

    rot_config = _llama_config.rope
    rot = RotaryEmbeddings(HeadSize, rot_config)
    hf_rot = LlamaRotaryEmbedding(_llama_config.to_hf_config(1000))

    position_ids = hax.arange(Pos)

    lev_rot_q = rot(q, position_ids)
    lev_rot_k = rot(k, position_ids)

    # actually apply the rotary embeddings
    hf_cos, hf_sin = hf_rot(q_tensor, named_array_to_tensor(position_ids).reshape(1, -1))
    hf_rot_q, hf_rot_k = hf_apply_rotary_pos_emb(q_tensor, k_tensor, hf_cos[:, :], hf_sin[:, :])
    hf_rot_q = hf_rot_q.transpose(1, 2)
    hf_rot_k = hf_rot_k.transpose(1, 2)

    assert_equal_out(lev_rot_q, hf_rot_q)
    assert_equal_out(lev_rot_k, hf_rot_k)


def test_yarn_rotary_embedding():
    # Test configuration
    HeadSize = hax.Axis("HeadSize", 64)
    Pos = hax.Axis("Pos", 128)
    Batch = hax.Axis("batch", 2)
    Heads = hax.Axis("Heads", 8)

    # Create Yarn config
    yarn_config = YarnRotaryEmbeddingsConfig(
        theta=10000.0, factor=2.0, beta_fast=32.0, beta_slow=1.0, original_max_position_embeddings=2048, mscale=1.0
    )

    # Build the rotary embeddings
    rope = RotaryEmbeddings(HeadSize, yarn_config)

    # Create test inputs
    q = hax.random.normal(random.PRNGKey(0), (Batch, Pos, Heads, HeadSize))
    position_ids = hax.arange(Pos)

    # Apply rotary embeddings
    q_rotated = rope(q, position_ids)

    # Basic assertions
    assert q_rotated.shape == q.shape
    assert q_rotated.axes == q.axes

    # Test that the output is different from input (rotary embeddings should modify the input)
    assert not hax.all(hax.isclose(q, q_rotated, rtol=1e-6, atol=1e-6))

    # Test HF config conversion
    theta, config = yarn_config.to_hf_config()
    assert theta == 10000.0
    assert config["rope_type"] == "yarn"
    assert config["factor"] == 2.0
    assert config["beta_fast"] == 32.0
    assert config["beta_slow"] == 1.0
    assert config["original_max_position_embeddings"] == 2048
    assert config["mscale"] == 1.0

    # Test creating from HF config
    yarn_config_from_hf = YarnRotaryEmbeddingsConfig.make_from_hf_config(theta, config)
    assert yarn_config_from_hf.theta == yarn_config.theta
    assert yarn_config_from_hf.factor == yarn_config.factor
    assert yarn_config_from_hf.beta_fast == yarn_config.beta_fast
    assert yarn_config_from_hf.beta_slow == yarn_config.beta_slow
    assert yarn_config_from_hf.original_max_position_embeddings == yarn_config.original_max_position_embeddings
    assert yarn_config_from_hf.mscale == yarn_config.mscale


@skip_if_no_torch
@pytest.mark.parametrize("factor", [1.0, 2.0, 4.0, 8.0])
def test_yarn_rotary_embedding_vs_hf(factor):
    """Test that YARN rotary embeddings match HuggingFace implementation."""
    import torch  # noqa: PLC0415  # optional dep: torch
    from transformers.models.llama import modeling_llama  # noqa: PLC0415  # optional dep: torch

    HFLlamaRotaryEmbedding = modeling_llama.LlamaRotaryEmbedding
    apply_rotary_pos_emb = modeling_llama.apply_rotary_pos_emb

    head_dim = 64
    seq_len = 32
    original_max_position_embeddings = 16  # Scaled down for testing
    theta = 500000.0

    HeadSize = hax.Axis("HeadSize", head_dim)
    Pos = hax.Axis("Pos", seq_len)
    Heads = hax.Axis("Heads", 4)
    Batch = hax.Axis("batch", 2)

    # Create YARN config
    yarn_config = YarnRotaryEmbeddingsConfig(
        theta=theta,
        factor=factor,
        beta_fast=32.0,
        beta_slow=1.0,
        original_max_position_embeddings=original_max_position_embeddings,
        mscale=1.0,
    )

    # Build Levanter YARN
    rope = RotaryEmbeddings(HeadSize, yarn_config)

    # Create test inputs
    q = hax.random.normal(random.PRNGKey(0), (Batch, Pos, Heads, HeadSize))
    position_ids = hax.arange(Pos)

    # Apply Levanter YARN
    q_rotated = rope(q, position_ids)

    # Create HF config with YARN rope_scaling
    rope_theta, rope_scaling = yarn_config.to_hf_config()
    hf_config = LlamaConfig(
        hidden_size=head_dim * Heads.size,
        num_attention_heads=Heads.size,
        head_dim=head_dim,
        max_position_embeddings=seq_len * int(factor),
        rope_theta=rope_theta,
        rope_scaling=rope_scaling,
    )

    # Build HF rotary embeddings
    hf_rope = HFLlamaRotaryEmbedding(config=hf_config)

    # Apply HF rotary embeddings
    # HF expects shape (batch, heads, seq, head_dim), so transpose
    q_torch = torch.from_numpy(np.array(q.array)).transpose(1, 2)
    position_ids_torch = torch.arange(seq_len).reshape(1, -1)

    hf_cos, hf_sin = hf_rope(q_torch, position_ids_torch)
    hf_q_rotated, _ = apply_rotary_pos_emb(q_torch, q_torch, hf_cos, hf_sin)
    hf_q_rotated = hf_q_rotated.transpose(1, 2)  # Back to (batch, seq, heads, head_dim)

    # Compare
    np.testing.assert_allclose(
        np.array(q_rotated.array),
        hf_q_rotated.numpy(),
        rtol=1e-5,
        atol=1e-5,
        err_msg=f"YARN rotary embeddings don't match HF for factor={factor}",
    )


@skip_if_no_torch
@pytest.mark.parametrize(
    ("config_cls", "hf_module", "hf_rotary_name", "rotary_kwargs"),
    [
        (LevanterLlamaConfig, "llama.modeling_llama", "LlamaRotaryEmbedding", {}),
        (Gemma3Config, "gemma3.modeling_gemma3", "Gemma3RotaryEmbedding", {"layer_type": "full_attention"}),
        (ApertusConfig, "apertus.modeling_apertus", "ApertusRotaryEmbedding", {}),
    ],
    ids=["llama", "gemma3", "apertus"],
)
def test_exported_linear_rope_matches_hf(config_cls, hf_module, hf_rotary_name, rotary_kwargs):
    """Transformers must apply the linear factor when it reads an exported config."""
    import torch  # noqa: PLC0415  # optional dep: torch

    hf_rotary_cls = getattr(importlib.import_module(f"transformers.models.{hf_module}"), hf_rotary_name)
    rope = DefaultRotaryEmbeddingsConfig(theta=100000.0, factor=4.0)
    config = config_cls(hidden_dim=64, num_heads=4, num_kv_heads=4, num_layers=2, max_seq_len=128, rope=rope)
    hf_config = config.to_hf_config(vocab_size=128)

    positions = np.arange(config.max_seq_len)
    hf_cos, hf_sin = hf_rotary_cls(hf_config)(
        torch.zeros(1, dtype=torch.float32), torch.from_numpy(positions)[None], **rotary_kwargs
    )

    half_dim = hf_cos.shape[-1] // 2
    angles = positions[:, None] * np.asarray(rope.inverse_frequencies(2 * half_dim))
    np.testing.assert_allclose(hf_cos[0, :, :half_dim].numpy(), np.cos(angles), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(hf_sin[0, :, :half_dim].numpy(), np.sin(angles), rtol=1e-5, atol=1e-5)


@pytest.mark.tpu
@pytest.mark.parametrize("dtype", [jnp.bfloat16, jnp.float32])
@pytest.mark.parametrize(
    "config",
    [
        DefaultRotaryEmbeddingsConfig(),
        DefaultRotaryEmbeddingsConfig(factor=4.0),
        Llama3RotaryEmbeddingsConfig(theta=500000.0),
        YarnRotaryEmbeddingsConfig(factor=4.0),
    ],
    ids=["default", "linear", "llama3", "yarn"],
)
def test_native_rotary_matches_named_values_and_input_gradients(config, dtype):
    Batch, Pos, Heads, HeadSize = (
        hax.Axis("batch", 2 * jax.device_count()),
        hax.Axis("position", 8),
        hax.Axis("heads", 2),
        hax.Axis("head_size", 128),
    )
    shape = (Batch.size, Pos.size, Heads.size, HeadSize.size)
    x = (jax.random.normal(random.PRNGKey(17), shape) * 0.5).astype(dtype)
    positions = jnp.broadcast_to(jnp.array([0, 1, 2, 17, 63, 128, 511, 1023]), (Batch.size, Pos.size))
    cotangent = jax.random.normal(random.PRNGKey(19), shape)
    named_rope = RotaryEmbeddings(HeadSize, config)

    def named(value):
        result = named_rope(hax.named(value, (Batch, Pos, Heads, HeadSize)), hax.named(positions, (Batch, Pos)))
        return result.rearrange((Batch, Pos, Heads, HeadSize)).array

    def native(value):
        return apply_rotary(value, positions, config)

    with hax.axis_mapping({}):
        expected, actual = jax.jit(named)(x), jax.jit(native)(x)
        expected_grad = jax.jit(jax.grad(lambda value: jnp.sum(named(value).astype(jnp.float32) * cotangent)))(x)
        actual_grad = jax.jit(jax.grad(lambda value: jnp.sum(native(value).astype(jnp.float32) * cotangent)))(x)
    for candidate, reference in ((actual, expected), (actual_grad, expected_grad)):
        candidate, reference = np.asarray(candidate.astype(jnp.float32)), np.asarray(reference.astype(jnp.float32))
        if dtype == jnp.bfloat16:
            np.testing.assert_array_equal(candidate, reference)
        else:
            np.testing.assert_allclose(candidate, reference, rtol=1e-5, atol=1e-5)
