# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import os
from types import SimpleNamespace
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import AxisType
from levanter.grug.grug_moe import (
    MOE_DROPPED_ASSIGNMENTS_METRIC,
    MOE_SKIPPED_PADDING_ASSIGNMENTS_METRIC,
    MOE_VALID_ASSIGNMENTS_METRIC,
    MoEExpertMlp,
    QBRoutedMoE,
)
from levanter.testing.devices import use_test_devices

from experiments.grug.moe_hero_fsdp import launch, train
from experiments.grug.moe_hero_fsdp.model import OFFLOAD_MOE_REMAT_POLICY


def test_build_hero_run_uses_run_id_argument(monkeypatch):
    monkeypatch.setenv("RUN_ID", "ignored-environment-run")

    step = launch.build_hero_run(
        run_id="cli-run",
        dp_racks=1,
        num_steps=1,
        version="2026.08.01",
    )

    assert step.name == "grug/cli-run"


def test_drop_metrics_separates_padding_from_capacity_drops():
    metrics = train._drop_metrics(
        jnp.array([2], dtype=jnp.int32),
        jnp.array([4], dtype=jnp.int32),
        jnp.array([12], dtype=jnp.int32),
        batch_size=2,
        sequence_length=4,
        top_k=2,
        num_layers=1,
    )

    assert metrics == {
        MOE_DROPPED_ASSIGNMENTS_METRIC: 2,
        "moe/drop_fraction": 2 / 12,
        MOE_SKIPPED_PADDING_ASSIGNMENTS_METRIC: 4,
        "moe/skipped_padding_fraction": 4 / 16,
        MOE_VALID_ASSIGNMENTS_METRIC: 12,
    }


def test_run_grug_applies_runtime_defaults_and_keeps_overrides(monkeypatch):
    monkeypatch.setenv("XLA_FLAGS", "--xla_gpu_enable_latency_hiding_scheduler=true")
    monkeypatch.delenv("LD_PRELOAD", raising=False)
    monkeypatch.delenv("MALLOC_CONF", raising=False)
    config = SimpleNamespace(
        trainer=SimpleNamespace(trainer=SimpleNamespace(id="test-run")),
        resources=object(),
        processes_per_task=1,
        run_mode=train.GrugRunMode.DEFAULT,
    )

    with patch.object(train, "dispatch_grug_training_run"):
        train.run_grug(config)

        assert os.environ["XLA_FLAGS"].split() == [
            "--xla_gpu_enable_latency_hiding_scheduler=true",
            train.XLA_DISABLE_GPU_COMMAND_BUFFER_FLAG,
        ]
        assert os.environ["LD_PRELOAD"] == "libjemalloc.so.2"
        assert os.environ["MALLOC_CONF"] == "background_thread:true,dirty_decay_ms:0,muzzy_decay_ms:0,narenas:2"

        explicit_flags = "--xla_gpu_enable_command_buffer=FUSION"
        monkeypatch.setenv("XLA_FLAGS", explicit_flags)
        monkeypatch.setenv("LD_PRELOAD", "/opt/custom/liballocator.so")
        monkeypatch.setenv("MALLOC_CONF", "narenas:8")
        train.run_grug(config)

        assert os.environ["XLA_FLAGS"] == explicit_flags
        assert os.environ["LD_PRELOAD"] == "/opt/custom/liballocator.so"
        assert os.environ["MALLOC_CONF"] == "narenas:8"


@pytest.mark.parametrize(
    ("implementation", "device_count", "expert_axis_size"),
    [("scatter", 1, 1), ("ring_filtered", 4, 2)],
)
def test_offload_moe_remat_backward_keeps_the_forward_expert_choice(implementation, device_count, expert_axis_size):
    """With the expert output offloaded, the gradient matches recompute_all's when the recompute rounds differently.

    Accelerators can round the recomputed router scores differently from the forward. CPU recomputes them exactly,
    so a callback adds 1e-6 to the odd experts' router weights in the backward only. Every expert ties with its
    neighbour, so this flips the top-k choice of each token whose activations sum to a positive value, and a backward
    that recomputed the choice would combine it with the expert output offloaded under the forward's choice.
    """
    axes = ("replica_dcn", "data", "expert")
    tokens, hidden, experts, topk = 64, 16, 16, 3
    capacity_factor = 8.0  # No capacity drops.
    tolerance = 1e-5
    with use_test_devices(device_count) as devices:
        mesh = jax.make_mesh(
            (1, device_count // expert_axis_size, expert_axis_size),
            axes,
            axis_types=(AxisType.Explicit,) * 3,
            devices=devices,
        )
        with jax.set_mesh(mesh):
            x_key, router_key, expert_key = jax.random.split(jax.random.key(0), 3)
            x = jax.random.normal(x_key, (tokens, hidden))
            router = jnp.repeat(jax.random.normal(router_key, (hidden, experts // 2)), 2, axis=1)
            expert_mlp = MoEExpertMlp.init(
                num_experts=experts,
                hidden_dim=hidden,
                intermediate_dim=8,
                initializer_std=0.5,
                key=expert_key,
                implementation=implementation,
                capacity_factor=capacity_factor,
                pooled_transport_capacity_factor=capacity_factor if implementation == "ring_filtered" else None,
            )
            routed_moe = QBRoutedMoE(num_experts_per_token=topk, batch_axes=axes)
            no_shift = np.zeros((hidden, experts), np.float32)
            backward_shift = [no_shift]

            @jax.custom_jvp
            def shifted_in_backward(router):
                return jax.pure_callback(
                    lambda r: np.asarray(r) + backward_shift[0],
                    jax.ShapeDtypeStruct(router.shape, router.dtype),
                    router,
                )

            shifted_in_backward.defjvp(lambda primals, tangents: (shifted_in_backward(*primals), tangents[0]))

            def block(x, router, expert_mlp):
                routed, _ = routed_moe(
                    x,
                    jnp.ones(tokens, dtype=jnp.bool_),
                    router=shifted_in_backward(router),
                    router_bias=jnp.zeros(experts),
                    expert_mlp=expert_mlp,
                    mesh=mesh,
                )
                return routed

            def gradients(policy, shift):
                backward_shift[0] = no_shift
                routed, vjp = jax.vjp(jax.jit(jax.checkpoint(block, policy=policy)), x, router, expert_mlp)
                # Callbacks run asynchronously; the forward's must finish before the shift applies.
                jax.block_until_ready((routed, vjp))
                backward_shift[0] = shift
                return vjp(jnp.cos(routed))

            odd_experts_up = no_shift.copy()
            odd_experts_up[:, 1::2] = 1e-6
            recompute_all = gradients(None, no_shift)
            offload_moe = gradients(OFFLOAD_MOE_REMAT_POLICY, odd_experts_up)

    for expected, actual in zip(jax.tree.leaves(recompute_all), jax.tree.leaves(offload_moe), strict=True):
        np.testing.assert_allclose(actual, expected, rtol=tolerance, atol=tolerance * float(jnp.max(jnp.abs(expected))))
