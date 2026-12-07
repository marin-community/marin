# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Operator node okls: Online KL-Shampoo directions (tilde-research/online-kl-shampoo-release) on the MuonH sphere
step (``okls.py``).

(1) The CANS coupled Newton-Schulz inverse root is within fp16-GEMM accuracy of the exact S^-1/2 on SPD matrices;
(2) with exact roots, every update matches a float64 numpy transcription of the release ``okls_step`` direction
(warm start, KL EMA with the previous roots, Nesterov momentum) over a whole trajectory; with CANS it stays within
the iteration's accuracy; (3) 4D leaves sharded over the expert axis give the unsharded result; (4) on a tiny MoE with
the speedrun's softcap radius + family pin, OKLS changes only the MuonH-group updates (every other leaf bitwise) and
keeps every sphere finite. Optimizer only (no forward pass), on two CPU devices."""

import dataclasses
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments.grug.fast_track.test_kl_shampoo import _matrices, _tree
from experiments.grug.fast_track.test_radial_muonh import (  # noqa: F401 (fixture)
    _config,
    _optimizer,
)


# CANS-mode bar: the fp16 GEMM inputs give each root 1-2% error at these toy sizes (6-10 dims; 0.15-0.3% at the
# model's 256-512, exact-GEMM CANS 2e-5; numpy emulation, 2026-12-07), so two fp16 roundings of one direction
# (two roots each) differ by up to ~5%. The plumbing is checked tight with exact roots.
CANS_TOL = 6e-2


def _inv_sqrt(s):
    w, v = np.linalg.eigh(0.5 * (s + s.T))
    return (v / np.sqrt(w)) @ v.T


class _Ref:
    """The release okls_step direction U for one matrix, float64, exact inverse roots."""

    def __init__(self, m, n, beta1, beta2, eps):
        self.m, self.n, self.b1, self.b2, self.eps = m, n, beta1, beta2, eps
        self.mom = np.zeros((m, n))
        self.k = 0

    def step(self, g):
        m, n, eps = self.m, self.n, self.eps
        if self.k == 0:
            f = np.sum(g * g)
            self.s_a = math.sqrt(m / (n * f + eps)) * g @ g.T
            self.s_b = math.sqrt(n / (m * f + eps)) * g.T @ g
            self.s_a += (np.linalg.norm(self.s_a) / math.sqrt(m) + eps) * np.eye(m)
            self.s_b += (np.linalg.norm(self.s_b) / math.sqrt(n) + eps) * np.eye(n)
            self.p_a, self.p_b = _inv_sqrt(self.s_a), _inv_sqrt(self.s_b)
        self.k += 1
        self.mom = self.b1 * self.mom + (1 - self.b1) * g
        nest = (1 - self.b1) * g + self.b1 * self.mom
        gpb, pag = g @ self.p_b, self.p_a @ g
        self.s_a = self.b2 * self.s_a + (1 - self.b2) / n * gpb @ gpb.T + eps * np.eye(m)
        self.s_b = self.b2 * self.s_b + (1 - self.b2) / m * pag.T @ pag + eps * np.eye(n)
        self.p_a, self.p_b = _inv_sqrt(self.s_a), _inv_sqrt(self.s_b)
        return self.p_a @ nest @ self.p_b


def test_cans_inverse_root():
    from experiments.grug.fast_track.okls import scaled_cans_coupled_ns

    rng = np.random.default_rng(0)
    for m, n, ridge in ((8, 20, 1e-2), (64, 96, 1e-2), (96, 64, 1e-3), (48, 48, 1e-1)):
        g = rng.standard_normal((3, m, n))
        s = g @ np.swapaxes(g, -1, -2) / n
        s += (np.linalg.norm(s, axis=(-2, -1)) / math.sqrt(m) * ridge)[:, None, None] * np.eye(m)
        s *= 10.0 ** rng.uniform(-4, 4, (3, 1, 1))  # scale invariance through the max-eigenvalue bound
        got = np.asarray(scaled_cans_coupled_ns(jnp.asarray(s, jnp.float32)), np.float64)
        for i in range(3):
            want = _inv_sqrt(s[i])
            rel = np.linalg.norm(got[i] - want) / np.linalg.norm(want)
            assert rel < 2e-2, (m, ridge, i, rel)  # fp16 GEMMs (the release: 0.25-0.55%)
            np.testing.assert_allclose(got[i], got[i].T)


@pytest.mark.parametrize("exact", [True, False])
@pytest.mark.parametrize("norm", ["sphere", "matrix"])
def test_matches_release_trajectory(exact, norm):
    from experiments.grug.fast_track.okls import scale_with_okls

    b1, b2, eps = 0.9684, 0.9482, 1e-9
    tx = scale_with_okls(beta1=b1, beta2=b2, eps=eps, norm=norm, exact_root=exact)
    params = _tree(jax.random.key(0))
    state = tx.init(params)
    refs = {k: [_Ref(*v.shape[-2:], b1, b2, eps) for _ in _matrices(v)] for k, v in params.items()}
    for step in range(8):
        grads = jax.tree.map(lambda p: (1.0 + step) * jax.random.normal(jax.random.key(100 + step), p.shape), params)
        dirs, state = tx.update(grads, state, params)
        assert int(state.count) == step + 1
        for k in params:
            for i, g in enumerate(_matrices(grads[k])):
                want = refs[k][i].step(g)
                if norm == "matrix":
                    m, n = g.shape
                    want = want * math.sqrt(min(m, n)) * math.sqrt(max(1.0, n / m)) / np.linalg.norm(want)
                got = _matrices(dirs[k])[i]
                if exact:
                    np.testing.assert_allclose(got, want, rtol=1e-4, atol=1e-4 * np.abs(want).max(),
                                               err_msg=f"step {step} {k}[{i}]")
                else:  # CANS roots: fp16 GEMMs, errors do not compound (each root is fresh)
                    rel = np.linalg.norm(got - want) / np.linalg.norm(want)
                    assert rel < 3e-2, (step, k, i, rel)


def test_validation_and_env():
    from experiments.belay_loop.speedrun_arm import okls_extras

    with pytest.raises(ValueError):
        _optimizer(matrix_direction="okls", okls_beta2=1.0)
    with pytest.raises(ValueError):
        _optimizer(matrix_direction="okls", okls_norm="layer")
    assert _optimizer(matrix_direction="okls").matrix_direction == "okls"
    assert okls_extras(("a=1",), {}) == (("a=1",), "")
    extra, suffix = okls_extras(("a=1",), {"OKLS": "1", "OKLS_BETA2": "0.98", "OKLS_EPS": "1e-7",
                                           "OKLS_NORM": "matrix"})
    assert extra == ("a=1", "matrix_direction=okls", "okls_beta2=0.98", "okls_eps=1e-07", "okls_norm=matrix")
    assert suffix == "-okls-s0.98-e1e-07-matrix"
    with pytest.raises(ValueError):
        okls_extras((), {"OKLS_BETA1": "0.9"})
    with pytest.raises(ValueError):
        okls_extras((), {"OKLS": "1", "KLS": "1"})


def check_sharded_and_optimizer() -> None:
    from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec

    from experiments.grug.fast_track.okls import scale_with_okls

    # (3) expert-sharded 4D leaves == unsharded: tight with exact roots; with CANS the fp16 roundings move with XLA
    # fusion, so only to the iteration's accuracy. The reference is jitted too, outside the mesh: an eager reference
    # rounds every fp16 cast while jit may keep excess precision, and the two then differ by the CANS error itself
    # (2.1e-2 at step 4 on m2, r14009/r14023), which says nothing about sharding; bar CANS_TOL.
    mesh = Mesh(np.asarray(jax.devices()[:2]).reshape((1, 1, 2, 1)), ("replica_dcn", "data", "expert", "model"),
                axis_types=(AxisType.Explicit,) * 4)
    specs = {"m2": PartitionSpec(None, None), "m3": PartitionSpec(None, None, None),
             "m4": PartitionSpec(None, "expert", None, None)}
    for exact in (True, False):
        tx = scale_with_okls(beta1=0.9684, beta2=0.9482, eps=1e-9, norm="sphere", exact_root=exact)
        params = _tree(jax.random.key(1))
        ref_state, ref_update, refs = tx.init(params), jax.jit(tx.update), {}
        for step in range(1, 6):
            grads = jax.tree.map(lambda p: jax.random.normal(jax.random.key(10 + step), p.shape), params)
            refs[step], ref_state = ref_update(grads, ref_state, params)
        with jax.set_mesh(mesh):
            sharded = {k: jax.device_put(v, NamedSharding(mesh, specs[k])) for k, v in params.items()}
            state = jax.jit(tx.init)(sharded)
            upd = jax.jit(tx.update)
            init_specs = jax.tree.map(lambda x: x.sharding.spec, state)
            for step in range(1, 6):
                grads = jax.tree.map(lambda p: jax.random.normal(jax.random.key(10 + step), p.shape), params)
                ref_dirs = refs[step]
                g_sh = {k: jax.device_put(v, NamedSharding(mesh, specs[k])) for k, v in grads.items()}
                dirs, state = upd(g_sh, state, sharded)
                assert dirs["m4"].sharding.spec == specs["m4"], dirs["m4"].sharding
                # the compiled train step needs the state's sharding fixed across calls
                assert jax.tree.map(lambda x: x.sharding.spec, state) == init_specs
                for k in params:
                    got, want = np.asarray(dirs[k], np.float64), np.asarray(ref_dirs[k], np.float64)
                    if exact:
                        np.testing.assert_allclose(got, want, rtol=1e-4, atol=1e-5, err_msg=f"step {step} {k}")
                    else:
                        assert np.linalg.norm(got - want) / np.linalg.norm(want) < CANS_TOL, (step, k)

    # (4) the optimizer: OKLS changes only the MuonH groups.
    from experiments.grug.fast_track.model import Transformer

    mesh = Mesh(np.asarray(jax.devices()[:2]).reshape((1, 2, 1, 1)), ("replica_dcn", "data", "expert", "model"),
                axis_types=(AxisType.Explicit,) * 4)
    with jax.set_mesh(mesh):
        model = Transformer.init(_config(dense=False), key=jax.random.key(0))
    import equinox as eqx

    params = eqx.filter(model, eqx.is_array)
    sched = dict(warmup=2, muonh_decay_power=0.7, lr_schedule="cosine")
    norm_ctl = dict(radial_muonh="softcap", radial_muonh_cap=2.0, radial_pin="family", radial_pin_rho=1.25)
    cfgs = {"muon": dataclasses.replace(_optimizer(**norm_ctl), **sched),
            "okls": dataclasses.replace(_optimizer(matrix_direction="okls", **norm_ctl), **sched),
            "okls_kernel": dataclasses.replace(_optimizer(matrix_direction="okls", okls_impl="kernel", **norm_ctl),
                                               **sched)}
    # the speedrun bundle's parts on the OKLS path, each alone and stacked: each must change the sphere updates
    bundle = {"okls_sparrow": dict(muon_sparrow=True), "okls_pre_norm": dict(muon_pre_norm="out"),
              "okls_normuon": dict(muon_normuon_beta2=0.95),
              "okls_stack": dict(muon_sparrow=True, muon_pre_norm="out", muon_normuon_beta2=0.95)}
    for n, b in bundle.items():
        cfgs[n] = dataclasses.replace(_optimizer(matrix_direction="okls", okls_impl="kernel", **norm_ctl, **b), **sched)
    bundle_diff = dict.fromkeys(bundle, 0.0)

    def leaves(t):
        return {jax.tree_util.keystr(p): x for p, x in jax.tree_util.tree_flatten_with_path(t)[0]}

    labels = leaves(cfgs["muon"].create_mask(params))
    assert labels == leaves(cfgs["okls"].create_mask(params))
    sphere = {k for k, v in labels.items() if v in ("muonh", "muonh_radial", "kda_beta", "kda_beta_radial")}
    assert any(labels[k] == "muonh_radial" for k in sphere)
    flat = leaves(params)
    with jax.set_mesh(mesh):
        grads = jax.jit(lambda ps: jax.tree.map(lambda p: 0.01 * jnp.sin(37.0 * p + 1.0), ps))(params)
        txs = {n: c.build(12) for n, c in cfgs.items()}
        states = {n: jax.jit(t.init)(params) for n, t in txs.items()}
        steps = {n: jax.jit(t.update) for n, t in txs.items()}
        diff = 0.0
        for step in range(6):
            out = {}
            for n in txs:
                u, states[n] = steps[n](grads, states[n], params)
                out[n] = leaves(u)
            for k in labels:
                if k in sphere:
                    a, b = np.asarray(out["okls"][k], np.float64), np.asarray(out["okls_kernel"][k], np.float64)
                    assert np.linalg.norm(a - b) <= CANS_TOL * max(np.linalg.norm(a), 1e-30), (step, k)  # same OKLS
                    new = np.asarray(flat[k], np.float64) + np.asarray(out["okls"][k], np.float64)
                    assert np.all(np.isfinite(new)), k
                    for n in bundle:
                        assert np.all(np.isfinite(np.asarray(out[n][k]))), (n, k)
                        bundle_diff[n] = max(bundle_diff[n], float(np.abs(np.asarray(out[n][k], np.float64) - b).max()))
                    if labels[k] in ("muonh", "kda_beta"):  # fixed-radius spheres keep their norm
                        ax = (0, 1) if new.ndim == 2 else tuple(range(1, new.ndim))
                        np.testing.assert_allclose(np.sqrt((new ** 2).sum(ax)),
                                                   np.sqrt((np.asarray(flat[k], np.float64) ** 2).sum(ax)),
                                                   rtol=1e-4, err_msg=f"step {step} {k}")
                else:
                    np.testing.assert_array_equal(out["okls"][k], out["muon"][k], err_msg=f"step {step} {k}")
                    np.testing.assert_array_equal(out["okls_kernel"][k], out["muon"][k], err_msg=f"step {step} {k}")
                    for n in bundle:
                        np.testing.assert_array_equal(out[n][k], out["muon"][k], err_msg=f"step {step} {n} {k}")
            diff = max(diff, max(float(np.abs(np.asarray(out["okls"][k]) - np.asarray(out["muon"][k])).max())
                                 for k in sphere))
        assert diff > 0  # step 0 is at warmup LR 0; later steps differ
        assert all(v > 1e-6 for v in bundle_diff.values()), bundle_diff  # no bundle part is silently ignored
    print(f"okls: sharded parity ok; optimizer {len(sphere)} sphere leaves changed, {len(labels) - len(sphere)} "
          "other leaves bitwise")


@pytest.mark.timeout(1800)
def test_sharded_and_optimizer():
    from pathlib import Path

    from levanter.testing.cpu_devices import run_on_cpu_devices

    run_on_cpu_devices(
        f"import sys; sys.path.insert(0, {str(Path(__file__).parent)!r}); import test_okls as t; "
        "t.check_sharded_and_optimizer()",
        device_count=2,
    )


def test_zero_first_gradient():
    """A matrix whose first gradients are exactly zero (an expert without tokens, a leaf behind a zero-initialized
    projection) warm-starts on its first nonzero gradient: same directions as a run that starts there."""
    from experiments.grug.fast_track.okls import scale_with_okls

    tx = scale_with_okls(beta1=0.9684, beta2=0.9482, eps=1e-9, norm="sphere")
    params = _tree(jax.random.key(0))
    grads = [jax.tree.map(lambda p: jax.random.normal(jax.random.key(50 + t), p.shape), params) for t in range(4)]
    late = {"m2": jnp.zeros_like(params["m2"]),  # all of m2 and expert 0 of m4 start one step late
            "m3": params["m3"] * 0 + 1e-2, "m4": params["m4"].at[:, 0].set(0.0)}
    state, ref_state = tx.init(params), tx.init(params)
    first, state = tx.update(late, state, params)
    assert np.all(np.asarray(first["m2"]) == 0) and np.all(np.asarray(first["m4"][:, 0]) == 0)
    assert np.all(np.asarray(state.factors["m2"].s_a) == 0)
    for t in range(4):
        dirs, state = tx.update(grads[t], state, params)
        ref, ref_state = tx.update(grads[t], ref_state, params)
        for x in jax.tree.leaves(dirs):
            assert np.all(np.isfinite(np.asarray(x)))
        np.testing.assert_allclose(np.asarray(dirs["m2"]), np.asarray(ref["m2"]), rtol=1e-3, atol=1e-4)


@pytest.mark.parametrize("exact", [True, False])
def test_kernel_impl_matches_release(exact):
    """okls_kernel (batched by shape) gives the per-leaf port's directions: tight with exact roots, to the fp16
    iteration's accuracy with CANS (XLA fuses the batched roots differently)."""
    from experiments.grug.fast_track.okls import scale_with_okls

    params = _tree(jax.random.key(0))
    txs = {impl: scale_with_okls(beta1=0.9684, beta2=0.9482, eps=1e-9, norm="sphere", exact_root=exact, impl=impl)
           for impl in ("release", "kernel")}
    states = {impl: tx.init(params) for impl, tx in txs.items()}
    for step in range(6):
        grads = jax.tree.map(lambda p: (1.0 + step) * jax.random.normal(jax.random.key(300 + step), p.shape), params)
        out = {}
        for impl, tx in txs.items():
            out[impl], states[impl] = jax.jit(tx.update)(grads, states[impl], params)
        for k in params:
            a, b = np.asarray(out["release"][k], np.float64), np.asarray(out["kernel"][k], np.float64)
            rel = np.linalg.norm(a - b) / np.linalg.norm(a)
            assert rel < (1e-4 if exact else CANS_TOL), (step, k, rel)
    with pytest.raises(ValueError):
        scale_with_okls(beta1=0.9, beta2=0.9, eps=1e-9, norm="sphere", impl="release", refresh_every=2)
    with pytest.raises(ValueError):
        _optimizer(matrix_direction="okls", okls_refresh_every=2)  # kernel-only knob
    assert _optimizer(matrix_direction="okls", okls_impl="kernel", okls_refresh_every=2).okls_refresh_every == 2
    from experiments.belay_loop.speedrun_arm import okls_extras

    extra, suffix = okls_extras((), {"OKLS": "1", "OKLS_IMPL": "kernel", "OKLS_MM": "bf16x3", "OKLS_REFRESH": "4"})
    assert extra == ("matrix_direction=okls", "okls_impl=kernel", "okls_mm=bf16x3", "okls_refresh_every=4")
    assert suffix == "-okls-kernel-bf16x3-k4"
    extra, suffix = okls_extras((), {"OKLS": "1", "OKLS_IMPL": "kernel", "OKLS_BALANCE": "1"})
    assert extra == ("matrix_direction=okls", "okls_impl=kernel", "okls_balance=True") and suffix == "-okls-kernel-bal1"
    with pytest.raises(ValueError):
        okls_extras((), {"OKLS": "1", "OKLS_BALANCE": "yes"})
    with pytest.raises(ValueError):
        _optimizer(matrix_direction="okls", okls_balance=True)  # kernel-only knob
    assert _optimizer(matrix_direction="okls", okls_impl="kernel", okls_balance=True).okls_balance
    extra, suffix = okls_extras((), {"OKLS": "1", "OKLS_IMPL": "kernel", "OKLS_CANS_DELTA": "1e-4"})
    assert extra == ("matrix_direction=okls", "okls_impl=kernel", "okls_cans_delta=0.0001")
    assert suffix == "-okls-kernel-cd0.0001"
    with pytest.raises(ValueError):
        _optimizer(matrix_direction="okls", okls_cans_delta=1e-4)  # kernel-only knob
    assert _optimizer(matrix_direction="okls", okls_impl="kernel", okls_cans_delta=1e-4).okls_cans_delta == 1e-4
    extra, suffix = okls_extras((), {"OKLS": "1", "OKLS_IMPL": "kernel", "OKLS_POST": "ns"})
    assert extra == ("matrix_direction=okls", "okls_impl=kernel", "okls_post=ns") and suffix == "-okls-kernel-ns"
    with pytest.raises(ValueError):
        _optimizer(matrix_direction="okls", okls_post="ns")  # kernel-only knob
    with pytest.raises(ValueError):
        _optimizer(matrix_direction="okls", okls_impl="kernel", okls_post="sign")
    assert _optimizer(matrix_direction="okls", okls_impl="kernel", okls_post="ns").okls_post == "ns"
    extra, suffix = okls_extras((), {"OKLS": "1", "OKLS_IMPL": "kernel", "OKLS_MM": "tf32", "OKLS_CANS_DELTA": "1e-4",
                                     "OKLS_CANS_GEMM": "tf32"})
    assert extra[-2:] == ("okls_cans_delta=0.0001", "okls_cans_gemm=tf32") and suffix.endswith("-cd0.0001-tf32")
    with pytest.raises(ValueError):
        _optimizer(matrix_direction="okls", okls_impl="kernel", okls_cans_gemm="tf32")  # needs okls_cans_delta
    assert _optimizer(matrix_direction="okls", okls_impl="kernel", okls_mm="tf32", okls_cans_delta=1e-4,
                      okls_cans_gemm="tf32").okls_cans_gemm == "tf32"
    extra, suffix = okls_extras((), {"OKLS": "1", "OKLS_IMPL": "kernel", "OKLS_EPS": "0", "OKLS_EPS_REL": "0.03"})
    assert extra[-1] == "okls_eps_rel=0.03" and suffix.endswith("-er0.03")
    with pytest.raises(ValueError):
        _optimizer(matrix_direction="okls", okls_eps_rel=0.03)  # kernel-only knob
    with pytest.raises(ValueError):
        _optimizer(matrix_direction="okls", okls_impl="kernel", okls_eps_rel=-1.0)
    assert _optimizer(matrix_direction="okls", okls_impl="kernel", okls_eps=0.0, okls_eps_rel=0.03).okls_eps_rel == 0.03
    extra, suffix = okls_extras((), {"OKLS": "1", "OKLS_IMPL": "kernel", "OKLS_EPS_REL": "0.03", "OKLS_WARM_RIDGE": "0"})
    assert extra[-1] == "okls_warm_ridge=0.0" and suffix.endswith("-er0.03-wr0")  # the label keeps the env text
    with pytest.raises(ValueError):
        _optimizer(matrix_direction="okls", okls_impl="kernel", okls_warm_ridge=0.0)  # needs okls_eps_rel
    with pytest.raises(ValueError):
        _optimizer(matrix_direction="okls", okls_warm_ridge=0.5)  # kernel-only knob
    assert _optimizer(matrix_direction="okls", okls_impl="kernel", okls_eps_rel=0.03,
                      okls_warm_ridge=0.0).okls_warm_ridge == 0.0


def test_post_sparrow_is_sparrow_of_the_okls_direction():
    """B3 (``okls_post="sparrow"``): the sphere step moves along Sparrow's map of the OKLS direction (Sparrow's own
    transform at momentum 0, so it keeps no state): RowClip(Spectral(Row(D))) on the tall expert w_up, Row(D) on the
    KDA gate, Muon's Newton-Schulz of D elsewhere."""
    from experiments.grug.fast_track.grugmuon_stacked import _grug_scale_with_muon
    from experiments.grug.fast_track.okls import scale_with_okls, scale_with_okls_h
    from experiments.grug.fast_track.optimizer import _scale_invariant_hyperball_updates
    from experiments.grug.fast_track.test_sparrow import _tree as sparrow_tree

    params = sparrow_tree()
    leaves, treedef = jax.tree.flatten(params)
    grads = treedef.unflatten([1e-2 * jax.random.normal(jax.random.key(i), x.shape) for i, x in enumerate(leaves)])
    kw = dict(beta1=0.9684, beta2=0.9482, eps=1e-9, norm="sphere", exact_root=True)
    sp = _grug_scale_with_muon(momentum=0.0, nesterov=False, steps=5, sparrow=True)
    b3, okls = scale_with_okls_h(learning_rate=0.1, post_tx=sp, **kw), scale_with_okls(**kw)
    s3, s1 = b3.init(params), okls.init(params)
    for _ in range(2):
        got, s3 = b3.update(grads, s3, params)
        d, s1 = okls.update(grads, s1, params)
    mapped, _ = sp.update(d, sp.init(params), params)
    want = _scale_invariant_hyperball_updates(params, mapped, 0.1)
    for a, b in zip(jax.tree.leaves(got), jax.tree.leaves(want), strict=True):
        np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-5, atol=1e-6)
    cols = lambda x: np.asarray(jnp.sqrt(jnp.sum(jnp.square(x), axis=-2)))  # noqa: E731  (output units)
    up = mapped["stacked_blocks"]["stacked"]["mlp"]["expert_mlp"]["w_up"]
    assert cols(up).max() <= 1.0 + 1e-4 and (cols(up) < 0.98).any()  # the row ball binds on some units only
    gate, d_gate = mapped["kda_blocks"]["stacked"]["attn"]["w_g"], d["kda_blocks"]["stacked"]["attn"]["w_g"]
    np.testing.assert_allclose(cols(gate), 1.0, atol=1e-5)
    np.testing.assert_allclose(np.asarray(gate * cols(d_gate)[..., None, :]), np.asarray(d_gate), rtol=1e-4, atol=1e-6)
    b1 = _scale_invariant_hyperball_updates(params, d, 0.1)["stacked_blocks"]["stacked"]["attn"]["w_o"]
    assert not np.allclose(np.asarray(b1), np.asarray(got["stacked_blocks"]["stacked"]["attn"]["w_o"]), atol=1e-4)


def test_post_sparrow_config_and_env():
    from experiments.belay_loop.speedrun_arm import okls_extras

    extra, suffix = okls_extras((), {"OKLS": "1", "OKLS_POST": "sparrow"})
    assert extra == ("matrix_direction=okls", "okls_post=sparrow") and suffix.endswith("-sparrow")
    _optimizer(matrix_direction="okls", okls_post="sparrow").build(10)  # either impl
    _optimizer(matrix_direction="okls", okls_impl="kernel", okls_post="sparrow", muon_sparrow_scope="up").build(10)
    with pytest.raises(ValueError):
        _optimizer(matrix_direction="okls", okls_post="sparrow", coefficient_type="aol").build(10)
    with pytest.raises(ValueError):
        _optimizer(matrix_direction="okls", okls_post="sparrow", muon_sparrow=True).build(10)


# --- the speedrun bundle's parts on the OKLS path (okls stack, 2026-12-07) ------------------------------------------


def _bundle_inputs():
    from experiments.grug.fast_track.test_sparrow import _tree as sparrow_tree

    params = sparrow_tree()
    leaves, treedef = jax.tree.flatten(params)
    grads = treedef.unflatten([1e-2 * jax.random.normal(jax.random.key(i), x.shape) for i, x in enumerate(leaves)])
    return params, grads, dict(beta1=0.9684, beta2=0.9482, eps=1e-9, norm="sphere", exact_root=True)


def _run(tx, grads, params, steps=2):
    state = tx.init(params)
    for _ in range(steps):
        out, state = tx.update(grads, state, params)
    return out, state


def test_okls_sparrow_post_maps_sparrow_matrices_only():
    """``muon_sparrow`` on OKLS: Sparrow's map of the OKLS direction on Sparrow's matrices (the tall expert w_up:
    RowClip(Spectral(Row(D))); the KDA gate: Row(D)), every other matrix keeping D exactly (B3 would orthogonalize
    those too)."""
    from experiments.grug.fast_track.grugmuon_stacked import _grug_scale_with_muon
    from experiments.grug.fast_track.okls import okls_sparrow_post, scale_with_okls

    params, grads, kw = _bundle_inputs()
    d, _ = _run(scale_with_okls(**kw), grads, params)
    post = okls_sparrow_post("up_g", steps=5, muon_eps=1e-8, coefficient_type="quintic")
    got, _ = post.update(d, post.init(params), params)
    b3 = _grug_scale_with_muon(momentum=0.0, nesterov=False, steps=5, sparrow=True)
    full, _ = b3.update(d, b3.init(params), params)
    ga, fa, da = (jax.tree_util.tree_flatten_with_path(t)[0] for t in (got, full, d))
    mapped = {"stacked_blocks.stacked.mlp.expert_mlp.w_up", "kda_blocks.stacked.attn.w_g"}
    seen = set()
    for (p, g), (_, f), (_, x) in zip(ga, fa, da, strict=True):
        name = ".".join(str(getattr(k, "key", getattr(k, "idx", k))) for k in p)
        if name in mapped:
            seen.add(name)
            np.testing.assert_allclose(np.asarray(g), np.asarray(f), rtol=1e-5, atol=1e-6, err_msg=name)
            assert not np.allclose(np.asarray(g), np.asarray(x), atol=1e-4), name
        else:
            np.testing.assert_array_equal(np.asarray(g), np.asarray(x), err_msg=name)
            assert not np.allclose(np.asarray(f), np.asarray(x), atol=1e-4), name  # B3 does change these
    assert seen == mapped


def test_okls_pre_norm_is_okls_of_the_normalized_gradient():
    """``muon_pre_norm`` on OKLS: the OKLS update of the column-normalized gradients (MuonEq ``out``)."""
    from experiments.grug.fast_track.grugmuon_stacked import _pre_normalize
    from experiments.grug.fast_track.okls import okls_pre_norm, scale_with_okls_h

    params, grads, kw = _bundle_inputs()
    got, _ = _run(scale_with_okls_h(learning_rate=0.1, pre_tx=okls_pre_norm("out"), **kw), grads, params)
    normed = jax.tree.map(lambda g: _pre_normalize(g, "out"), grads)
    want, _ = _run(scale_with_okls_h(learning_rate=0.1, **kw), normed, params)
    plain, _ = _run(scale_with_okls_h(learning_rate=0.1, **kw), grads, params)
    for a, b, c in zip(jax.tree.leaves(got), jax.tree.leaves(want), jax.tree.leaves(plain), strict=True):
        np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-5, atol=1e-7)
    assert any(not np.allclose(np.asarray(a), np.asarray(c), atol=1e-5)
               for a, c in zip(jax.tree.leaves(got), jax.tree.leaves(plain)))
    with pytest.raises(ValueError):
        okls_pre_norm("none")


def test_scale_by_normuon_is_muons_normuon():
    """``scale_by_normuon`` after Muon's direction is exactly ``_grug_scale_with_muon(normuon_beta2=...)``."""
    from experiments.grug.fast_track.grugmuon_stacked import _grug_scale_with_muon
    from experiments.grug.fast_track.okls import scale_by_normuon

    import optax

    params, grads, _ = _bundle_inputs()
    leaves, treedef = jax.tree.flatten(grads)
    a_tx = _grug_scale_with_muon(steps=5, normuon_beta2=0.95)
    b_tx = optax.chain(_grug_scale_with_muon(steps=5), scale_by_normuon(0.95))
    sa, sb = a_tx.init(params), b_tx.init(params)
    for i in range(3):
        g = treedef.unflatten([(1.0 + 0.3 * i) * x for x in leaves])
        a, sa = a_tx.update(g, sa, params)
        b, sb = b_tx.update(g, sb, params)
        for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b), strict=True):
            np.testing.assert_allclose(np.asarray(x), np.asarray(y), rtol=1e-6, atol=1e-7)
    with pytest.raises(ValueError):
        scale_by_normuon(0.0)


def test_okls_normuon_changes_the_update_and_keeps_its_state():
    from experiments.grug.fast_track.okls import OKLSNorMuonState, scale_with_okls_h

    params, grads, kw = _bundle_inputs()
    got, state = _run(scale_with_okls_h(learning_rate=0.1, normuon_beta2=0.95, **kw), grads, params, steps=3)
    plain, plain_state = _run(scale_with_okls_h(learning_rate=0.1, **kw), grads, params, steps=3)
    assert isinstance(state, OKLSNorMuonState) and not isinstance(plain_state, OKLSNorMuonState)
    nu = state.nu["stacked_blocks"]["stacked"]["attn"]["w_o"]
    assert nu.shape == (2, 1, 32) and float(jnp.min(nu)) > 0
    assert any(not np.allclose(np.asarray(a), np.asarray(c), atol=1e-5)
               for a, c in zip(jax.tree.leaves(got), jax.tree.leaves(plain)))
    for a, b in zip(jax.tree.leaves(state.okls), jax.tree.leaves(plain_state), strict=True):  # OKLS itself unchanged
        np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-6, atol=1e-9)


def test_bundle_on_okls_config_and_env():
    """The bundle's knobs reach the OKLS groups (each changes the built update) or refuse: Sparrow, pre-norm and
    NorMuon have OKLS paths; the Polar Express quintics and ORCA act on Newton-Schulz / the MuonH step only."""
    from experiments.belay_loop.speedrun_arm import direction_extras, okls_extras

    extra, _ = okls_extras((), {"OKLS": "1"})
    extra, label, _ = direction_extras(extra, {"MUON_PRE_NORM": "out", "MUON_NORMUON": "0.95"})
    assert extra == ("matrix_direction=okls", "muon_pre_norm=out", "muon_normuon_beta2=0.95") and label == "-pnout-nm0.95"
    stack = dict(matrix_direction="okls", okls_impl="kernel", muon_sparrow=True, muon_pre_norm="out",
                 muon_normuon_beta2=0.95)
    _optimizer(**stack).build(10)
    _optimizer(matrix_direction="okls", muon_sparrow=True, muon_sparrow_scope="up").build(10)
    for knob in ({"coefficient_type": "polar_express"}, {"orca_gamma": 1.0}):
        with pytest.raises(ValueError, match="matrix_direction"):
            _optimizer(matrix_direction="okls", **knob)
    with pytest.raises(ValueError, match="okls_post"):
        _optimizer(matrix_direction="okls", muon_sparrow=True, okls_post="ns").build(10)
