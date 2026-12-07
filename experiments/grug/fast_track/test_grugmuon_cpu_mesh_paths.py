# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Shared-base regression (planner q0169, infra j7860): every mesh route of grugmuon_stacked's Newton-Schulz must
run off-GPU and give the no-mesh update (the known-good per-matrix path).

- one-device mesh (every axis size 1): per-leaf route, j7847's replicate-first fix (r2268, ShardingTypeError);
- two-device mesh (data=2): the bucketed shard_map route, whose batched Newton-Schulz imported the CUTLASS QuACK
  kernel on CPU before e33a81200 (r2273 pss-check2, r2256 TPU smoke: ModuleNotFoundError: cutlass).

The two-device case runs in a child process with two host CPU devices (levanter.testing.cpu_devices)."""

from pathlib import Path

import pytest

AXES = ("replica_dcn", "data", "expert", "model")


def _leaves():
    import numpy as np

    rng = np.random.default_rng(0)
    return {
        "w2": rng.standard_normal((48, 24)).astype(np.float32),
        "w3": rng.standard_normal((4, 64, 32)).astype(np.float32),  # stacked layers [L, in, out]
        "w4": rng.standard_normal((2, 4, 32, 16)).astype(np.float32),  # stacked experts [L, E, in, out]
    }


def check_mesh_matches_no_mesh(shape) -> None:
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.sharding import AxisType, Mesh, NamedSharding
    from jax.sharding import PartitionSpec as P

    from experiments.grug.fast_track import grugmuon_stacked as gm

    assert jax.default_backend() != "gpu"
    specs = {"w2": P("data", "model"), "w3": P(None, "data", "model"), "w4": P(None, "expert", "data", "model")}
    n = int(np.prod(shape))
    mesh = Mesh(np.asarray(jax.devices()[:n]).reshape(shape), AXES, axis_types=(AxisType.Explicit,) * 4)
    sharded_route = bool(gm._intra_rack_axes(mesh))
    assert sharded_route == (n > 1), (shape, gm._intra_rack_axes(mesh))

    tx = gm._grug_scale_with_muon()
    raw = _leaves()
    ref_params = {k: jnp.asarray(v) for k, v in raw.items()}
    ref, _ = jax.jit(tx.update)(ref_params, tx.init(ref_params), ref_params)
    with jax.set_mesh(mesh):
        params = {k: jax.device_put(v, NamedSharding(mesh, specs[k])) for k, v in raw.items()}
        out, _ = jax.jit(tx.update)(params, tx.init(params), params)
        abstract = {k: jax.ShapeDtypeStruct(v.shape, jnp.float32, sharding=NamedSharding(mesh, specs[k]))
                    for k, v in raw.items()}  # fmt: skip
        upd, _ = jax.eval_shape(tx.update, abstract, jax.eval_shape(tx.init, abstract), abstract)
    assert {k: v.shape for k, v in upd.items()} == {k: v.shape for k, v in raw.items()}
    for k in raw:
        # bf16 Newton-Schulz on both sides, batched differently by the two routes: entries (|x| <= ~0.35, bf16 ulp
        # 2^-9 there) differ by up to ~12 ulps; r10126/r10164/r10166/r14257 all had 2/4096 entries of w4 at 0.0234 on
        # (1, 2, 1, 1) against the old atol 2e-2. A wrong route differs at O(1), which the Frobenius bound catches.
        got, want = np.asarray(out[k], np.float64), np.asarray(ref[k], np.float64)
        np.testing.assert_allclose(got, want, rtol=0, atol=4e-2, err_msg=f"{shape} {k}")
        assert np.linalg.norm(got - want) / np.linalg.norm(want) < 3e-2, (shape, k)
    print(f"mesh {shape} sharded_route={sharded_route}: matches the no-mesh update", flush=True)


def test_one_device_mesh_route():
    check_mesh_matches_no_mesh((1, 1, 1, 1))


@pytest.mark.timeout(1200)
def test_two_device_mesh_route_off_gpu():
    from levanter.testing.cpu_devices import run_on_cpu_devices

    run_on_cpu_devices(
        f"import sys; sys.path.insert(0, {str(Path(__file__).parent)!r}); "
        "import test_grugmuon_cpu_mesh_paths as t; t.check_mesh_matches_no_mesh((1, 2, 1, 1))",
        device_count=2,
    )
