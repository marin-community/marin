# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Newton-Schulz on a mesh whose every axis has size 1 (r2268, pss's check): the 3D and 4D leaves keep mesh-axis
names in their matrix dims, and explicit sharding rejected the X X^T contraction over them (ShardingTypeError in
``gram``). Known good: the same update with no mesh at all."""

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import AxisType, Mesh, NamedSharding
from jax.sharding import PartitionSpec as P

from experiments.grug.fast_track.grugmuon_stacked import _grug_scale_with_muon

AXES = ("replica_dcn", "data", "expert", "model")


def _mesh():
    return Mesh(np.asarray(jax.devices()[:1]).reshape((1, 1, 1, 1)), AXES, axis_types=(AxisType.Explicit,) * 4)


def _leaves():
    rng = np.random.default_rng(0)
    return {
        "w2": rng.standard_normal((48, 24)).astype(np.float32),
        "w3": rng.standard_normal((3, 64, 32)).astype(np.float32),  # stacked layers [L, in, out]
        "w4": rng.standard_normal((2, 2, 32, 16)).astype(np.float32),  # stacked experts [L, E, in, out]
    }


SPECS = {"w2": P("data", "model"), "w3": P(None, "data", "model"), "w4": P(None, "expert", "data", "model")}


def test_one_device_mesh_matches_no_mesh():
    tx = _grug_scale_with_muon()
    raw = _leaves()
    ref_params = {k: jnp.asarray(v) for k, v in raw.items()}
    ref, _ = jax.jit(tx.update)(ref_params, tx.init(ref_params), ref_params)

    mesh = _mesh()
    with jax.set_mesh(mesh):
        params = {k: jax.device_put(v, NamedSharding(mesh, SPECS[k])) for k, v in raw.items()}
        out, _ = jax.jit(tx.update)(params, tx.init(params), params)
        for k in raw:
            assert out[k].shape == raw[k].shape
            if k != "w2":  # 2D leaves come back replicated, as before; 3D/4D keep the leaf's layout
                assert tuple(out[k].sharding.spec) == tuple(SPECS[k]), k
    for k in raw:
        np.testing.assert_allclose(np.asarray(out[k]), np.asarray(ref[k]), rtol=0, atol=1e-5, err_msg=k)


def test_one_device_mesh_traces_abstract_params():
    """pss's check: eval_shape of init and update on abstract, sharded leaves under the one-device mesh."""
    tx = _grug_scale_with_muon()
    mesh = _mesh()
    with jax.set_mesh(mesh):
        params = {k: jax.ShapeDtypeStruct(v.shape, jnp.float32, sharding=NamedSharding(mesh, SPECS[k]))
                  for k, v in _leaves().items()}  # fmt: skip
        st = jax.eval_shape(tx.init, params)
        upd, _ = jax.eval_shape(tx.update, params, st, params)
    assert {k: v.shape for k, v in upd.items()} == {k: v.shape for k, v in params.items()}
