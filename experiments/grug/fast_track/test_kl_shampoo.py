# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Operator node kls: online KL-Shampoo directions on the MuonH sphere step (``kl_shampoo.py``).

(1) Every update against a float64 numpy transcription of the paper's practical KL-Shampoo (arXiv 2509.03378), fed
the transform's own previous state (the eigenbases of rank-deficient factors are only defined up to rotation);
(2) the first update's state from the gradient itself; (3) 4D leaves sharded over the expert axis give the unsharded
result; (4) on a tiny MoE with the speedrun's softcap radius + family pin, KL-Shampoo changes only the MuonH-group
updates (every other leaf bitwise) and keeps every learned-radius sphere finite. Optimizer only (no forward pass), on
two CPU devices."""

import dataclasses
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments.grug.fast_track.test_radial_muonh import (  # noqa: F401 (fixture)
    _config,
    _optimizer,
)


def _ref_step(g, s_a, s_b, q_a, q_b, lam_a, lam_b, beta, damping, refresh):
    """One update of the paper's practical KL-Shampoo (statistics only), float64."""
    d_a, d_b = g.shape

    def inv(lam):
        return 1.0 / np.sqrt(np.maximum(lam + damping * lam.mean(), 1e-30))

    p_b = q_b @ np.diag(inv(lam_b) ** 2) @ q_b.T
    p_a = q_a @ np.diag(inv(lam_a) ** 2) @ q_a.T
    delta_a, delta_b = g @ p_b @ g.T / d_b, g.T @ p_a @ g / d_a
    s_a2, s_b2 = beta * s_a + (1 - beta) * delta_a, beta * s_b + (1 - beta) * delta_b
    lam_a2 = beta * lam_a + (1 - beta) * np.diag(q_a.T @ delta_a @ q_a)
    lam_b2 = beta * lam_b + (1 - beta) * np.diag(q_b.T @ delta_b @ q_b)
    if refresh:
        q_a, q_b = np.linalg.qr(s_a2 @ q_a)[0], np.linalg.qr(s_b2 @ q_b)[0]
    return s_a2, s_b2, q_a, q_b, lam_a2, lam_b2


def _ref_direction(u, q_a, q_b, lam_a, lam_b, damping, norm):
    def inv(lam):
        return 1.0 / np.sqrt(np.maximum(lam + damping * lam.mean(), 1e-30))

    d = q_a @ np.diag(inv(lam_a)) @ q_a.T @ u @ q_b @ np.diag(inv(lam_b)) @ q_b.T
    if norm == "matrix":
        d_a, d_b = u.shape
        d = d * math.sqrt(min(d_a, d_b)) * math.sqrt(max(1.0, d_b / d_a)) / np.linalg.norm(d)
    return d


def _tree(key):
    k1, k2, k3 = jax.random.split(key, 3)
    return {"m2": jax.random.normal(k1, (6, 10)), "m3": jax.random.normal(k2, (3, 10, 6)),
            "m4": jax.random.normal(k3, (2, 4, 6, 10))}


def _matrices(x):
    x = np.asarray(x, np.float64)
    return x.reshape((-1, *x.shape[-2:]))


@pytest.mark.parametrize("norm,freq", [("matrix", 1), ("sphere", 3)])
def test_matches_reference(norm, freq):
    from experiments.grug.fast_track.kl_shampoo import scale_with_kl_shampoo

    beta, damping, mom = 0.9, 1e-3, 0.9
    tx = scale_with_kl_shampoo(momentum=mom, nesterov=True, beta=beta, damping=damping, freq=freq, norm=norm)
    params = _tree(jax.random.key(0))
    state = tx.init(params)
    update = jax.jit(tx.update)
    bufs = {k: np.zeros(_matrices(v).shape) for k, v in params.items()}
    for step in range(1, 9):
        grads = jax.tree.map(lambda p: p * 0 + jax.random.normal(jax.random.key(step), p.shape) * (1 + step), params)
        before = state
        dirs, state = update(grads, state, params)
        for k in params:
            g_all = _matrices(grads[k])
            bufs[k] = mom * bufs[k] + g_all
            u_all = mom * bufs[k] + g_all
            f0, f1 = before.factors[k], state.factors[k]
            for i, (g, u) in enumerate(zip(g_all, u_all)):
                s_a1, s_b1, q_a1, q_b1 = (_matrices(getattr(f1, n))[i] for n in ("s_a", "s_b", "q_a", "q_b"))
                lam_a1 = np.asarray(f1.lam_a, np.float64).reshape(-1, g.shape[0])[i]
                lam_b1 = np.asarray(f1.lam_b, np.float64).reshape(-1, g.shape[1])[i]
                if step == 1:
                    rms = np.sqrt(np.mean(g * g))
                    np.testing.assert_allclose(s_a1, g @ g.T / (g.shape[1] * rms), rtol=1e-4, atol=1e-5)
                    np.testing.assert_allclose(s_b1, g.T @ g / (g.shape[0] * rms), rtol=1e-4, atol=1e-5)
                    for s, q, lam in ((s_a1, q_a1, lam_a1), (s_b1, q_b1, lam_b1)):
                        np.testing.assert_allclose(q.T @ q, np.eye(len(q)), atol=1e-5)
                        np.testing.assert_allclose(q.T @ s @ q, np.diag(lam), atol=1e-4 * np.abs(s).max())
                        assert np.all(np.diff(lam) <= 1e-6 * lam.max())
                else:
                    prev = [_matrices(getattr(f0, n))[i] for n in ("s_a", "s_b", "q_a", "q_b")]
                    prev += [np.asarray(f0.lam_a, np.float64).reshape(-1, g.shape[0])[i],
                             np.asarray(f0.lam_b, np.float64).reshape(-1, g.shape[1])[i]]
                    want = _ref_step(g, *prev, beta, damping, refresh=step % freq == 0)
                    for name, w, got1 in zip(("s_a", "s_b", "q_a", "q_b", "lam_a", "lam_b"), want,
                                            (s_a1, s_b1, q_a1, q_b1, lam_a1, lam_b1), strict=True):
                        if name.startswith("q") and step % freq == 0:
                            # QR is unique up to column signs.
                            w = w * np.sign(np.sum(w * got1, axis=0, keepdims=True))
                        np.testing.assert_allclose(got1, w, rtol=2e-3, atol=2e-4 * np.abs(w).max(),
                                                   err_msg=f"step {step} {k}[{i}] {name}")
                want_d = _ref_direction(u, q_a1, q_b1, lam_a1, lam_b1, damping, norm)
                got_d = _matrices(dirs[k])[i]
                np.testing.assert_allclose(got_d, want_d, rtol=2e-3, atol=2e-4 * np.abs(want_d).max(),
                                           err_msg=f"step {step} {k}[{i}] direction")


def test_validation_and_env():
    from experiments.belay_loop.speedrun_arm import kls_extras

    with pytest.raises(ValueError):
        _optimizer(matrix_direction="soap")
    with pytest.raises(ValueError):
        _optimizer(matrix_direction="kl_shampoo", kls_beta=1.0)
    with pytest.raises(ValueError):
        _optimizer(matrix_direction="kl_shampoo", kls_norm="layer")
    assert _optimizer(matrix_direction="kl_shampoo").matrix_direction == "kl_shampoo"
    assert kls_extras(("a=1",), {}) == (("a=1",), "")
    extra, suffix = kls_extras(("a=1",), {"KLS": "1", "KLS_BETA": "0.9", "KLS_FREQ": "5", "KLS_NORM": "sphere"})
    assert extra == ("a=1", "matrix_direction=kl_shampoo", "kls_beta=0.9", "kls_freq=5", "kls_norm=sphere")
    assert suffix == "-kls-b0.9-f5-sphere"
    with pytest.raises(ValueError):
        kls_extras((), {"KLS_BETA": "0.9"})


def check_sharded_and_optimizer() -> None:
    from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec

    from experiments.grug.fast_track.kl_shampoo import scale_with_kl_shampoo

    # (3) expert-sharded 4D leaves == unsharded.
    tx = scale_with_kl_shampoo(momentum=0.9, nesterov=True, beta=0.9, damping=1e-3, freq=2, norm="matrix")
    params = _tree(jax.random.key(1))
    ref_state = tx.init(params)
    mesh = Mesh(np.asarray(jax.devices()[:2]).reshape((1, 1, 2, 1)), ("replica_dcn", "data", "expert", "model"),
                axis_types=(AxisType.Explicit,) * 4)
    specs = {"m2": PartitionSpec(None, None), "m3": PartitionSpec(None, None, None),
             "m4": PartitionSpec(None, "expert", None, None)}
    with jax.set_mesh(mesh):
        sharded = {k: jax.device_put(v, NamedSharding(mesh, specs[k])) for k, v in params.items()}
        state = jax.jit(tx.init)(sharded)
        upd = jax.jit(tx.update)
        for step in range(1, 6):
            grads = jax.tree.map(lambda p: jax.random.normal(jax.random.key(10 + step), p.shape), params)
            ref_dirs, ref_state = tx.update(grads, ref_state, params)
            g_sh = {k: jax.device_put(v, NamedSharding(mesh, specs[k])) for k, v in grads.items()}
            dirs, state = upd(g_sh, state, sharded)
            assert dirs["m4"].sharding.spec == specs["m4"], dirs["m4"].sharding
            for k in params:
                np.testing.assert_allclose(np.asarray(dirs[k]), np.asarray(ref_dirs[k]), rtol=1e-4, atol=1e-5,
                                           err_msg=f"step {step} {k}")

    # (4) the optimizer: KL-Shampoo changes only the MuonH groups.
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
            "kls": dataclasses.replace(_optimizer(matrix_direction="kl_shampoo", **norm_ctl), **sched)}

    def leaves(t):
        return {jax.tree_util.keystr(p): x for p, x in jax.tree_util.tree_flatten_with_path(t)[0]}

    labels = leaves(cfgs["muon"].create_mask(params))
    assert labels == leaves(cfgs["kls"].create_mask(params))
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
                    new = np.asarray(flat[k], np.float64) + np.asarray(out["kls"][k], np.float64)
                    assert np.all(np.isfinite(new)), k
                    if labels[k] in ("muonh", "kda_beta"):  # fixed-radius spheres keep their norm
                        ax = (0, 1) if new.ndim == 2 else tuple(range(1, new.ndim))
                        np.testing.assert_allclose(np.sqrt((new ** 2).sum(ax)),
                                                   np.sqrt((np.asarray(flat[k], np.float64) ** 2).sum(ax)),
                                                   rtol=1e-4, err_msg=f"step {step} {k}")
                else:
                    np.testing.assert_array_equal(out["kls"][k], out["muon"][k], err_msg=f"step {step} {k}")
            diff = max(diff, max(float(np.abs(np.asarray(out["kls"][k]) - np.asarray(out["muon"][k])).max())
                                 for k in sphere))
        assert diff > 0  # step 0 is at warmup LR 0; later steps differ
    print(f"kl_shampoo: sharded parity ok; optimizer {len(sphere)} sphere leaves changed, {len(labels) - len(sphere)} "
          "other leaves bitwise")


@pytest.mark.timeout(1800)
def test_sharded_and_optimizer():
    from pathlib import Path

    from levanter.testing.cpu_devices import run_on_cpu_devices

    run_on_cpu_devices(
        f"import sys; sys.path.insert(0, {str(Path(__file__).parent)!r}); import test_kl_shampoo as t; "
        "t.check_sharded_and_optimizer()",
        device_count=2,
    )
