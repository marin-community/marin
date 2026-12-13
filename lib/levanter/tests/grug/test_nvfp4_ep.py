# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import AxisType, Mesh, NamedSharding
from jax.sharding import PartitionSpec as P

from levanter.grug._moe.ep_ragged_all_to_all import ShadowExperts
from levanter.grug.grug_moe import moe_mlp
from levanter.grug.mxfp8 import ExpertMxfp8
from levanter.utils.jax_utils import nvidia_compute_capability


@pytest.mark.timeout(900)
@pytest.mark.parametrize(
    ("capacity", "shadow"),
    [(1.0, None), (None, ShadowExperts(count=1, rows_per_token=1))],
    ids=["clipped", "dropless-shadow"],
)
def test_nvfp4_rematerialized_ragged_ep_matches_dense(capacity, shadow):
    devices = jax.local_devices()
    capability = nvidia_compute_capability()
    if len(devices) < 2 or capability != 10.0:
        pytest.skip("requires two SM100 GPUs")

    mesh = Mesh(
        np.array(devices[:2]).reshape(1, 2, 1), ("data", "expert", "model"), axis_types=(AxisType.Explicit,) * 3
    )
    batch = NamedSharding(mesh, P(("data", "expert"), None))
    experts = NamedSharding(mesh, P("expert", None, None))
    tokens, width, expert_count = 512, 256, 4
    rng = np.random.default_rng(630)
    x, w13, w2, combine, cotangent = (
        jnp.asarray(values, dtype=jnp.bfloat16)
        for values in (
            rng.normal(size=(tokens, width)),
            rng.normal(size=(expert_count, width, 2 * width)) / np.sqrt(width),
            rng.normal(size=(expert_count, width, width)) / np.sqrt(width),
            rng.uniform(0.25, 1, size=(tokens, 2)),
            rng.normal(size=(tokens, width)),
        )
    )
    # Each of four one-expert chunks accepts 256 rows. Expert 0 gets 512,
    # expert 1 gets 384, expert 2 gets 128, and expert 3 gets zero.
    routes = np.stack([np.zeros(tokens, np.int32), np.where(np.arange(tokens) % 4, 1, 2)], axis=1).astype(np.int32)
    kept = np.ones(routes.shape, np.float32)
    if capacity is not None:
        for expert in range(expert_count):
            kept.flat[np.flatnonzero(routes == expert)[256:]] = 0
    expected_drops = 0 if capacity is None else 384

    def dense(x, w13, w2, combine):
        hidden = jnp.einsum("th,ehi->tei", x, w13)
        gate, up = jnp.split(hidden, 2, axis=-1)
        out = jnp.einsum("tei,eih->teh", jax.nn.silu(gate) * up, w2)
        picked = jnp.take_along_axis(out, jnp.asarray(routes)[..., None], axis=1)
        return jnp.einsum("tkh,tk->th", picked, combine * kept)

    def reference(*operands):
        out, pullback = jax.vjp(dense, *operands)
        return out, *pullback(cotangent.astype(jnp.float32))

    with jax.default_matmul_precision("highest"):
        expected = jax.jit(reference)(*(a.astype(jnp.float32) for a in (x, w13, w2, combine)))

    def remat_step(x, w13, w2, combine, selected, dy, key):
        def layer(x, w13, w2, combine):
            out, counts = moe_mlp(
                x,
                selected,
                combine,
                w13,
                w2,
                implementation="ragged_all_to_all",
                mesh=mesh,
                capacity_factor=capacity,
                shadow_experts=shadow,
                report_capacity_overflow=True,
                ragged_expert_mxfp8=ExpertMxfp8.NVFP4,
                rounding_key=key,
            )
            return out, counts.dropped

        out, pullback, dropped = jax.vjp(jax.checkpoint(layer), x, w13, w2, combine, has_aux=True)
        return dropped, (out, *pullback(dy))

    with jax.set_mesh(mesh):
        args = tuple(
            jax.device_put(a, spec)
            for a, spec in zip(
                (x, w13, w2, combine, routes, cotangent), (batch, experts, experts, batch, batch, batch), strict=True
            )
        )
        step = jax.jit(remat_step, compiler_options={"xla_gpu_enable_command_buffer": ""})
        first_key, second_key = jax.random.split(jax.random.key(31))
        drops, first = step(*args, first_key)
        _, repeat = step(*args, first_key)
        _, reseeded = step(*args, second_key)

    assert int(drops) == expected_drops
    np.testing.assert_array_equal(first[0], reseeded[0])
    assert any(not np.array_equal(a, b) for a, b in zip(first[1:4], reseeded[1:4], strict=True))
    for name, actual, replay, ref, slices in zip(
        ("output", "dx", "dw13", "dw2", "dcombine"), first, repeat, expected, (2, 2, 4, 4, 2), strict=True
    ):
        np.testing.assert_array_equal(actual, replay, err_msg=f"same-seed {name}")
        a = np.asarray(actual, dtype=np.float32).reshape(slices, -1)
        b = np.asarray(ref, dtype=np.float32).reshape(slices, -1)
        scale = np.linalg.norm(b, axis=1)
        np.testing.assert_array_equal(a[scale == 0], 0, err_msg=f"inactive {name}")
        rel = np.linalg.norm(a - b, axis=1)[scale > 0] / scale[scale > 0]
        print(f"{name} relative Frobenius by nonempty expert or shard: {rel.tolist()}")
        # This comparison includes both projections' FP4 forward rounding; the kernel-level
        # tests separately bound errors relative to its already quantized operands.
        assert np.max(rel) < 0.35, name
