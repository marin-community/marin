# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import math

import jax
import jax.numpy as jnp
import jmp
import numpy as np
import pytest
from jax.sharding import AxisType, Mesh
from levanter.data.text.examples import GrugLmExample
from levanter.testing.devices import use_test_devices

from experiments.grug.moe_hero_ep import model
from experiments.grug.moe_hero_ep.train import _loss_and_grads


@pytest.mark.timeout(300)
@pytest.mark.multidevice
def test_layer_cast_in_the_scan_keeps_the_loss_and_gradients_of_a_whole_model_cast():
    # The train step leaves the fp32 layer stacks uncast and casts one layer at a time inside the layer scan. The
    # loss and every gradient must equal, to the bit, those of casting the whole model to bf16 before the loss.
    config = model.GrugModelConfig(
        vocab_size=64,
        hidden_dim=32,
        intermediate_dim=16,
        shared_expert_intermediate_dim=16,
        num_shared_experts=1,
        num_experts=4,
        num_experts_per_token=2,
        num_layers=2,
        num_heads=4,
        num_kv_heads=2,
        local_kv_heads=2,
        global_kv_heads=2,
        head_dim=8,
        max_seq_len=8,
        sliding_window=4,
        global_every=2,
        capacity_factor=4.0,
        initializer_std=0.5 / math.sqrt(32),
        qk_mult=1.3,
        attention_implementation="reference",
        moe_implementation="fixed_all_to_all",
    )
    mp = jmp.get_policy("params=float32,compute=bfloat16,output=bfloat16")
    tokens = jnp.asarray(np.random.default_rng(0).integers(0, config.vocab_size, size=(4, 8), dtype=np.int32))
    batch = GrugLmExample(tokens=tokens, loss_weight=jnp.ones((4, 8), jnp.float32).at[:, -1].set(0.0))

    def whole_model_cast_loss(params):
        return mp.cast_to_compute(params).next_token_loss(
            batch.tokens,
            batch.loss_weight,
            mask=batch.attn_mask,
            reduction="mean",
            logsumexp_weight=1e-4,
            return_router_metrics=True,
        )

    with use_test_devices(4) as devices:
        mesh = Mesh(
            np.asarray(devices).reshape(1, 1, 2, 2, 1),
            ("replica_dcn", "data", "expert", "context", "model"),
            axis_types=(AxisType.Explicit,) * 5,
        )
        with jax.set_mesh(mesh):
            # Off the bf16 grid, as after training: the initial RMSNorm weights are ones and the router bias is zero.
            params = jax.tree.map(lambda w: w * 1.001 + 1e-3, model.Transformer.init(config, key=jax.random.key(0)))
            (loss, _), grads = jax.jit(lambda p: _loss_and_grads(p, batch, mp, 1e-4))(params)
            (expected_loss, _), expected_grads = jax.jit(jax.value_and_grad(whole_model_cast_loss, has_aux=True))(params)

    np.testing.assert_array_equal(np.asarray(loss), np.asarray(expected_loss))
    expected_leaves = jax.tree.leaves(expected_grads)
    for (path, grad), expected in zip(jax.tree_util.tree_leaves_with_path(grads), expected_leaves, strict=True):
        np.testing.assert_array_equal(np.asarray(grad), np.asarray(expected), err_msg=jax.tree_util.keystr(path))
