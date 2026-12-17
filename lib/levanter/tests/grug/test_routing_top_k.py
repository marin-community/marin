# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

import logging

import numpy as np
import pytest

import jax
import jax.numpy as jnp
from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec as P

import levanter.grug._moe.routing_top_k as routing_top_k_module
from haliax.jax_utils import is_amd_instinct
from levanter.grug._moe import topk
from levanter.grug._moe.routing_top_k import routing_top_k

_K = 5


@pytest.mark.parametrize("instinct", [True, False], ids=["instinct", "not_instinct"])
def test_routing_top_k_matches_lax_top_k_values_and_grads(monkeypatch, instinct: bool):
    monkeypatch.setattr(routing_top_k_module, "is_amd_instinct", lambda: instinct)
    # On a GPU host every device holds a token shard, so the kernel runs per shard; Levanter CI has one CPU
    # device, where top_k_indices falls back to jax.lax.top_k inside the shard_map.
    mesh = Mesh(np.asarray(jax.devices()), axis_names=("data",), axis_types=(AxisType.Explicit,))
    # Rounded logits put ties in every row.
    x = jnp.round(jax.random.normal(jax.random.key(0), (16 * len(jax.devices()), 256), jnp.float32) * 2) / 2

    def routed(x):
        return routing_top_k(x, _K, mesh=mesh, batch_axes=("data",))

    def sum_of_squares(top_k):
        return lambda x: jnp.sum(top_k(x)[0] ** 2)

    expected_values, expected_indices = jax.lax.top_k(x, _K)
    expected_grad = jax.grad(sum_of_squares(lambda x: jax.lax.top_k(x, _K)))(x)
    with jax.set_mesh(mesh):
        x_sharded = jax.device_put(x, NamedSharding(mesh, P("data", None)))
        values, indices = jax.jit(routed)(x_sharded)
        grad = jax.jit(jax.grad(sum_of_squares(routed)))(x_sharded)
    np.testing.assert_array_equal(np.asarray(indices), np.asarray(expected_indices))
    np.testing.assert_array_equal(np.asarray(values), np.asarray(expected_values))
    np.testing.assert_array_equal(np.asarray(grad), np.asarray(expected_grad))


def _routed_on_all_devices(x):
    mesh = Mesh(np.asarray(jax.devices()), axis_names=("data",), axis_types=(AxisType.Explicit,))
    with jax.set_mesh(mesh):
        x_sharded = jax.device_put(x, NamedSharding(mesh, P("data", None)))
        lowered = jax.jit(lambda x: routing_top_k(x, _K, mesh=mesh, batch_axes=("data",))).lower(x_sharded)
    return lowered.as_text()


@pytest.mark.skipif(not is_amd_instinct(), reason="the Triton top-k kernel runs on AMD Instinct")
def test_routing_top_k_runs_the_triton_kernel_on_instinct():
    # Without jax_triton, top_k_indices silently returns jax.lax.top_k, about 20x slower at the router's shape.
    x = jax.random.normal(jax.random.key(0), (16 * len(jax.devices()), 256), jnp.float32)
    assert "triton_kernel_call" in _routed_on_all_devices(x)


def test_routing_top_k_warns_once_without_jax_triton_on_instinct(monkeypatch, caplog):
    monkeypatch.setattr(routing_top_k_module, "is_amd_instinct", lambda: True)
    monkeypatch.setattr(topk, "jt", None)
    routing_top_k_module._warn_if_kernel_unavailable.cache_clear()
    x = jax.random.normal(jax.random.key(0), (16 * len(jax.devices()), 256), jnp.float32)
    with caplog.at_level(logging.WARNING, logger=routing_top_k_module.__name__):
        _routed_on_all_devices(x)
        _routed_on_all_devices(x)
    routing_top_k_module._warn_if_kernel_unavailable.cache_clear()
    assert sum("jax_triton or triton is not installed" in r.getMessage() for r in caplog.records) == 1
