# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""okls_stats (logging-only OKLS diagnostics): the per-matrix stats against direct float64 numpy, the W&B summary,
the leaf-name folding and the hook's schedule. Optimizer state only (no forward pass), CPU."""

import math
import types

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments.grug.fast_track.test_kl_shampoo import _matrices, _tree

pytestmark = pytest.mark.timeout(600)


def _run(exact: bool, steps: int = 3, eps: float = 1e-9, beta2: float = 0.9482):
    from experiments.grug.fast_track.okls import scale_with_okls

    tx = scale_with_okls(beta1=0.9684, beta2=beta2, eps=eps, norm="sphere", exact_root=exact)
    params = _tree(jax.random.key(0))
    state = tx.init(params)
    for step in range(steps):
        grads = jax.tree.map(lambda p: 1e-3 * jax.random.normal(jax.random.key(7 + step), p.shape), params)
        _, state = tx.update(grads, state, params)
    return state


def _srank_np(d):
    s = np.linalg.svd(d, compute_uv=False)
    return float(np.sum(s ** 2) / (s[0] ** 2 * min(d.shape)))


def test_matrix_stats_match_numpy():
    from experiments.grug.fast_track.okls_stats import find_okls_factors, make_okls_stats

    eps, beta2 = 1e-9, 0.9482
    state = _run(exact=True, eps=eps, beta2=beta2)
    found = find_okls_factors(state)
    assert sorted(path_name for path_name, _ in found) == sorted(f"['{k}']" for k in ("m2", "m3", "m4"))
    res = jax.device_get(make_okls_stats(eps, beta2)([f for _, f in found]))
    for (_, f), st in zip(found, res, strict=True):
        mats = {k: _matrices(np.asarray(getattr(f, k), np.float64)) for k in ("s_a", "s_b", "p_a", "p_b", "momentum")}
        for i in range(len(mats["s_a"])):
            s_a, p_a, s_b, p_b, mom = (mats[k][i] for k in ("s_a", "p_a", "s_b", "p_b", "momentum"))
            tr = np.trace(s_a) / s_a.shape[0]
            np.testing.assert_allclose(np.ravel(st["scale_a"])[i], tr, rtol=1e-5)
            np.testing.assert_allclose(np.ravel(st["floor_a"])[i], eps / (1 - beta2) / tr, rtol=1e-5)
            assert np.ravel(st["resid_a"])[i] < 1e-3 and np.ravel(st["resid_b"])[i] < 1e-3  # exact roots
            assert 1.0 <= np.ravel(st["top_a"])[i] <= s_a.shape[0] * 1.0001  # lambda_max bound / mean eigenvalue
            np.testing.assert_allclose(np.ravel(st["srank"])[i], _srank_np(p_a @ mom @ p_b), rtol=5e-2)
            np.testing.assert_allclose(np.ravel(st["srank_mom"])[i], _srank_np(mom), rtol=5e-2)
            assert np.ravel(st["unset"])[i] == 0
            w = np.linalg.eigvalsh(s_a)
            # power iterations approach lambda_max from below
            cond, true = np.ravel(st["cond_a"])[i], w.max() / w.min()
            assert 0.8 * true <= cond <= 1.01 * true, (cond, true)
            fm, true = np.ravel(st["floor_min_a"])[i], eps / (1 - beta2) / w.min()
            assert 0.8 * true <= fm <= 1.01 * true, (fm, true)
            assert np.ravel(st["over_a"])[i] >= 0.999


def test_cans_residual_and_orthogonal_srank():
    from experiments.grug.fast_track.okls_stats import _srank, find_okls_factors, make_okls_stats

    res = jax.device_get(make_okls_stats(1e-9, 0.9482)([f for _, f in find_okls_factors(_run(exact=False))]))
    for st in res:  # CANS roots: fp16 GEMMs, residual at the iteration's accuracy, not zero
        assert 0 < float(np.max(st["resid_a"])) < 0.1, st["resid_a"]
    q, _ = np.linalg.qr(np.random.default_rng(0).standard_normal((48, 32)))
    np.testing.assert_allclose(float(_srank(jnp.asarray(q.T, jnp.float32))), 1.0, rtol=1e-3)
    r1 = np.outer(np.arange(1.0, 9.0), np.ones(5))
    np.testing.assert_allclose(float(_srank(jnp.asarray(r1, jnp.float32))), 1 / 5, rtol=1e-3)


def test_summarize_and_names():
    from experiments.grug.fast_track.okls_stats import due, path_name, summarize

    assert path_name("['stacked_blocks'].stacked.mlp['w_up']") == "stacked_blocks.stacked.mlp.w_up"
    assert path_name(".blocks[3].attn.w_o") == "blocks.3.attn.w_o"
    assert path_name("bucket_256x512_3") == "bucket_256x512_3"
    one = {k: np.array([1.0, 3.0]) for k in ("scale_a", "scale_b", "floor_a", "floor_b", "top_a", "top_b",
                                             "resid_a", "resid_b", "srank", "srank_mom", "cond_a", "cond_b", "over_a", "over_b",
                                             "floor_min_a", "floor_min_b")}
    one["unset"] = np.array([0.0, 0.0])
    other = {k: np.array([5.0]) for k in one}
    other["unset"] = np.array([1.0])  # skipped in every stat but unset_frac
    row = summarize(["blocks.0.w", "blocks.1.w"], [one, other])
    assert row["okls/unset_frac"] == 1 / 3 and row["okls/fam/blocks.w/unset_frac"] == 1 / 3
    assert row["okls/srank"] == 2.0 and row["okls/srank_min"] == 1.0 and row["okls/floor_a_max"] == 3.0
    np.testing.assert_allclose(row["okls/log10_scale_a"], math.log10(3.0) / 2)
    assert [d for d in range(1, 701) if due(d, 100)] == [1, 2, 5, *range(10, 301, 10), 400, 500, 600, 700]


def test_hook_logs_and_never_raises(monkeypatch):
    import levanter.tracker

    from experiments.grug.fast_track.okls_stats import make_okls_stats_hook

    logged = []
    monkeypatch.setattr(levanter.tracker, "log", lambda row, step: logged.append((step, row)))
    cfg = types.SimpleNamespace(okls_eps=1e-9, okls_beta2=0.9482)
    hook = make_okls_stats_hook(cfg, every=100)
    state = _run(exact=False)
    info = lambda done, opt: types.SimpleNamespace(next_step=done, step=done - 1,  # noqa: E731
                                                  state=types.SimpleNamespace(opt_state=opt))
    hook(info(3, (None, state)))  # not due
    hook(info(10, (None, state)))
    assert len(logged) == 1 and logged[0][0] == 9 and np.isfinite(logged[0][1]["okls/srank"])
    hook(info(20, {"no": "okls"}))  # an error stops the hook, training goes on
    hook(info(30, (None, state)))
    assert len(logged) == 1


SHARDED = """
import jax, numpy as np
from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec as P
from experiments.grug.fast_track.okls import scale_with_okls
from experiments.grug.fast_track.okls_stats import find_okls_factors, make_okls_stats
from experiments.grug.fast_track.test_kl_shampoo import _tree
mesh = Mesh(np.asarray(jax.devices()).reshape((1, 1, 2, 1)), ("replica_dcn", "data", "expert", "model"),
            axis_types=(AxisType.Explicit,) * 4)
specs = {"m2": P(None, None), "m3": P(None, None, None), "m4": P(None, "expert", None, None)}
for impl in ("release", "kernel"):
    tx = scale_with_okls(beta1=0.9684, beta2=0.9482, eps=1e-9, norm="sphere", exact_root=True, impl=impl)
    params = _tree(jax.random.key(0))
    ref_state = tx.init(params)
    with jax.set_mesh(mesh):
        put = lambda t: {k: jax.device_put(v, NamedSharding(mesh, specs[k])) for k, v in t.items()}
        state = jax.jit(tx.init)(put(params))
        for step in range(3):
            g = jax.tree.map(lambda p: 1e-3 * jax.random.normal(jax.random.key(7 + step), p.shape), params)
            _, state = jax.jit(tx.update)(put(g), state, put(params))
        found = find_okls_factors(state)
        got = jax.device_get(make_okls_stats(1e-9, 0.9482)([f for _, f in found]))
    for step in range(3):
        g = jax.tree.map(lambda p: 1e-3 * jax.random.normal(jax.random.key(7 + step), p.shape), params)
        _, ref_state = jax.jit(tx.update)(g, ref_state, params)
    ref_found = find_okls_factors(ref_state)
    want = jax.device_get(make_okls_stats(1e-9, 0.9482)([f for _, f in ref_found]))
    if impl == "kernel":  # the mesh adds an expert bucket: compare the all-matrix summary (padding rows are unset)
        from experiments.grug.fast_track.okls_stats import summarize
        a = summarize([p for p, _ in found], got)
        b = summarize([p for p, _ in ref_found], want)
        for k in ("okls/srank", "okls/srank_mom", "okls/log10_scale_a", "okls/log10_scale_b", "okls/floor_a",
                  "okls/floor_b", "okls/top_a", "okls/top_b"):
            np.testing.assert_allclose(a[k], b[k], rtol=2e-3, err_msg=k)
        continue
    assert len(got) == len(want) and len(got) >= 2, impl
    for a, b in zip(got, want):
        for k in a:
            np.testing.assert_allclose(np.asarray(a[k]), np.asarray(b[k]), rtol=2e-3, atol=1e-4 if k.startswith("resid") else 1e-12,
                                       err_msg=f"{impl} {k}")
print("STATS_SHARDED_OK")
"""


def test_stats_on_expert_sharded_state():
    """r14020 / r14066: the hook failed on the expert-sharded factors (explicit-sharding matmul types, then an XLA
    sharding error in a shard_map on 8 GPUs; now an Auto-mesh jit, checked on hardware by okls_bench --stats).
    On a 2-device mesh the stats of release and kernel states equal the unsharded ones."""
    import os
    import subprocess
    import sys

    root = os.path.abspath(os.path.join(os.path.dirname(__file__), *[".."] * 3))
    env = {**os.environ, "XLA_FLAGS": "--xla_force_host_platform_device_count=2", "JAX_PLATFORMS": "cpu",
           "PYTHONPATH": root + os.pathsep + os.environ.get("PYTHONPATH", "")}
    proc = subprocess.run([sys.executable, "-c", SHARDED], env=env, capture_output=True, text=True, timeout=550)
    assert "STATS_SHARDED_OK" in proc.stdout, proc.stdout[-3000:] + proc.stderr[-6000:]
