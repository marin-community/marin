# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Node elra (angle_alloc.py): the weight solve (mean_p(w) = 1 to float32 precision, clip bounds), the signal rule,
the exact great-circle rescale, w = 1 bitwise the control, and the real optimizer on the toy dense model."""

import dataclasses
import math

import numpy as np
import pytest

from experiments.belay_loop import speedrun_arm
from experiments.grug.fast_track import angle_alloc as aa

F32_TOL = 8 * float(np.finfo(np.float32).eps)
_NONSI_TLD = dict(radial_muonh="nonsi", head_anneal_power=2.0, matrix_anneal_power=2.0, matrix_anneal_continuous=True)


def test_constants():
    assert speedrun_arm.ELR_ALLOC_MODES == aa.ALLOC_MODES
    assert abs(aa.rho0_noise(0.95, 0.95) - aa.ALLOC_RHO0) < 0.005  # 0.7073: the derived noise floor for b = m = 0.95
    assert (aa.ALLOC_W_MIN, aa.ALLOC_W_MAX, aa.ALLOC_S_MIN, aa.ALLOC_S_MAX) == (0.25, 4.0, 0.01, 1.0)


@pytest.mark.parametrize("seed", range(6))
def test_solve_weights_mean_and_bounds(seed):
    import jax.numpy as jnp

    rng = np.random.default_rng(seed)
    n = int(rng.integers(5, 200))
    sizes = rng.integers(1, 4_000_000, n).astype(np.float64)
    pw = jnp.asarray(sizes / sizes.sum(), jnp.float32)
    raw = {0: rng.uniform(0.01, 1.0, n), 1: np.full(n, 0.37), 2: np.where(rng.random(n) < 0.1, 1.0, 0.01),
           3: rng.uniform(0.01, 0.02, n), 4: np.r_[1.0, np.full(n - 1, 0.01)], 5: rng.uniform(0.5, 1.0, n)}[seed]
    w = np.asarray(aa.solve_weights(jnp.asarray(raw, jnp.float32), pw), np.float64)
    assert np.all(w >= aa.ALLOC_W_MIN) and np.all(w <= aa.ALLOC_W_MAX)
    pmean = float(np.sum(np.asarray(pw, np.float64) * w))
    assert abs(pmean - 1.0) <= F32_TOL * 4, pmean
    # order-preserving: a larger signal never gets a smaller weight
    order = np.argsort(raw, kind="stable")
    assert np.all(np.diff(w[order]) >= -1e-6)
    if seed == 1:
        np.testing.assert_allclose(w, 1.0, atol=F32_TOL)


def test_dither_raw():
    import jax.numpy as jnp

    n = 97
    rows = {m: [np.asarray(aa.dither_raw(jnp.int32(c), n, m)) for c in range(1, 2 * aa.DITHER_BLOCK + 3)]
            for m in aa.DITHER_MODES}  # fmt: skip
    for m, rs in rows.items():
        d = aa.DITHER_DELTAS[m]
        for r in rs:
            assert set(np.unique(r).tolist()) <= {1.0 - d, 1.0 + d}, m
        # unbiased +-delta, over the distinct draws only (dblock has 3 blocks here); 4 standard errors
        draws = np.unique(np.stack(rs), axis=0)
        sem = d / math.sqrt(draws.size)
        assert abs(float(np.mean(draws)) - 1.0) < 4 * sem, (m, float(np.mean(draws)), sem)
    step, block = rows["dstep"], rows["dblock"]
    np.testing.assert_array_equal(rows["dstep25"][7] - 1.0, 0.5 * (step[7] - 1.0))  # same signs, half the amplitude
    np.testing.assert_array_equal(rows["dblock25"][300] - 1.0, 0.5 * (block[300] - 1.0))
    assert not np.array_equal(step[0], step[1])  # fresh per step
    assert all(np.array_equal(block[0], block[c]) for c in range(aa.DITHER_BLOCK))  # one draw per block
    assert not np.array_equal(block[0], block[aa.DITHER_BLOCK])
    # resumable: the same update count gives the same draw
    np.testing.assert_array_equal(np.asarray(aa.dither_raw(jnp.int32(5), n, "dstep")), step[4])
    sizes = np.random.default_rng(0).integers(1, 4_000_000, n).astype(np.float64)
    pw = jnp.asarray(sizes / sizes.sum(), jnp.float32)
    w = np.asarray(aa.solve_weights(jnp.asarray(step[3]), pw), np.float64)
    assert abs(float(np.sum(np.asarray(pw, np.float64) * w)) - 1.0) <= F32_TOL * 4
    np.testing.assert_allclose(w.max() / w.min(), 3.0, rtol=1e-5)  # the solve only rescales (clip never binds)
    with pytest.raises(ValueError):
        aa.angle_alloc(None, None, "sig", stop_step=5)


def test_signal_fraction_bounds():
    import jax.numpy as jnp

    rho = jnp.linspace(0.0, 1.0, 101)
    s = np.asarray(aa.signal_fraction(rho))
    assert s.min() == pytest.approx(0.01) and s.max() == pytest.approx(1.0)
    np.testing.assert_allclose(s[85], (0.85 - 0.71) / 0.29, rtol=1e-5)


def _reference_rotate(p, u, w):
    p, u = p.astype(np.float64), u.astype(np.float64)
    r = np.linalg.norm(p)
    q = p + u
    rq = np.linalg.norm(q)
    phat = p / r
    t = q / rq - np.dot(q.ravel(), phat.ravel()) / rq * phat
    e = t / np.linalg.norm(t)
    th = math.atan2(np.dot(q.ravel(), e.ravel()), np.dot(q.ravel(), phat.ravel()))
    return rq * (math.cos(w * th) * phat + math.sin(w * th) * e) - p, th


@pytest.mark.parametrize("w", [1.0, 0.25, 0.7, 2.0, 4.0])
def test_rotate_step_exact(w):
    import jax.numpy as jnp

    rng = np.random.default_rng(1)
    p = rng.normal(size=(3, 16, 8)).astype(np.float32)
    # a sphere step of angle ~0.02 plus a radius change of 1%, per layer
    d = rng.normal(size=p.shape).astype(np.float32)
    u = np.empty_like(p)
    for i in range(3):
        di = d[i] - np.sum(d[i] * p[i]) / np.sum(p[i] * p[i]) * p[i]
        new = p[i] + 0.02 * np.linalg.norm(p[i]) * di / np.linalg.norm(di)
        new = new / np.linalg.norm(new) * np.linalg.norm(p[i]) * 1.01
        u[i] = new - p[i]
    wv = jnp.full((3, 1, 1), w, jnp.float32)
    out, theta = aa.rotate_step(jnp.asarray(p), jnp.asarray(u), wv)
    out = np.asarray(out)
    if w == 1.0:
        assert np.array_equal(out, u)  # bitwise the inner update
    for i in range(3):
        ref, th = _reference_rotate(p[i], u[i], w)
        assert abs(float(theta[i, 0, 0]) - th) < 1e-6
        np.testing.assert_allclose(out[i], ref, rtol=0, atol=2e-6 * np.linalg.norm(p[i]))
        # the radius change is the inner step's, the angle is w times it
        r_new = np.linalg.norm(p[i].astype(np.float64) + out[i])
        assert abs(r_new / np.linalg.norm(p[i]) - 1.01) < 1e-5
        # angle in float64 by atan2 (the earlier acos of a cosine built from a float32 sum lost ~2e-5 rad near cos = 1)
        q64, p64 = p[i].astype(np.float64) + out[i].astype(np.float64), p[i].astype(np.float64)
        ph = p64 / np.linalg.norm(p64)
        along = float(np.sum(q64 * ph))
        across = float(np.linalg.norm(q64 - along * ph))
        assert abs(math.atan2(across, along) - w * th) < 2e-4 * max(w * th, 1e-3) + 2e-6


def check_optimizer() -> None:
    """The real nonsi-tld optimizer on the toy dense model (two CPU devices), gradients = per-leaf signal + noise:
    angle_alloc=one is bitwise the control (updates and every hyperparameter), sig and perm keep mean_p(w) = 1 with
    w in [0.25, 4], the measured per-matrix angle ratio to the control's matches w, and the allocation logger runs."""
    import equinox as eqx
    import jax
    import jax.numpy as jnp
    from jax.sharding import AxisType, Mesh

    from experiments.grug.fast_track.law_ball import HiddenNormLog
    from experiments.grug.fast_track.model import Transformer
    from experiments.grug.fast_track.test_radial_muonh import _config, _optimizer
    from experiments.grug.fast_track.test_tld_anneal import _leaves

    total, start = 24, 14
    mesh = Mesh(np.asarray(jax.devices()[:2]).reshape((1, 2, 1, 1)), ("replica_dcn", "data", "expert", "model"),
                axis_types=(AxisType.Explicit,) * 4)  # fmt: skip
    with jax.set_mesh(mesh):
        model = Transformer.init(_config(dense=True), key=jax.random.key(0))
    params = eqx.filter(model, eqx.is_array)
    base = dataclasses.replace(_optimizer(**_NONSI_TLD, matrix_anneal_start=start), warmup=2)
    labels = _leaves(base.create_mask(params))
    keys = sorted(labels)
    signal = {k: (i % 5) / 4.0 for i, k in enumerate(keys)}  # 0 (pure noise) .. 1 per leaf

    def grads_at(t):
        def g(path, p):
            k = jax.tree_util.keystr(path)
            noise = jax.random.normal(jax.random.fold_in(jax.random.key(7), t * 1000 + keys.index(k)), p.shape)
            return 0.01 * (signal[k] * jnp.sin(37.0 * p + 1.0) + noise.astype(p.dtype))

        return jax.tree_util.tree_map_with_path(g, params)

    runs, states = {}, {}
    with jax.set_mesh(mesh):
        grads = [jax.jit(lambda t=t: grads_at(t))() for t in range(total)]
        for name in ("control", "one", "sig", "perm", "dstep", "dblock", "dblock25", "sigb", "permb", "dstop"):
            cfg = (base if name == "control" else
                   dataclasses.replace(base, angle_alloc="dstep", angle_alloc_stop_step=start) if name == "dstop" else
                   dataclasses.replace(base, angle_alloc=name))  # fmt: skip
            tx = cfg.build(total)
            state = jax.jit(tx.init)(params)
            update = jax.jit(tx.update)
            steps = []
            for t in range(total):
                updates, state = update(grads[t], state, params)
                steps.append(({k: float(v) for k, v in state.hyperparams.items()}, _leaves(updates)))
            runs[name], states[name] = steps, state
    muon = [k for k in keys if labels[k] in aa.ALLOC_LABELS]
    assert muon
    for t in range(total):
        (h0, u0), (h1, u1) = runs["control"][t], runs["one"][t]
        assert h0 == h1
        for k in keys:
            assert np.array_equal(np.asarray(u0[k]), np.asarray(u1[k])), (t, k)  # w = 1: bitwise the control
    # dither stopped at the anneal start: bitwise the control from update start + 1 on, and dithered before it
    for t in range(total):
        (h0, u0), (h1, u1) = runs["control"][t], runs["dstop"][t]
        assert h0 == h1
        same = all(np.array_equal(np.asarray(u0[k]), np.asarray(u1[k])) for k in keys)
        assert same == (t + 1 > start), t
    for name in ("sig", "perm", "dstep", "dblock", "dblock25", "sigb", "permb"):
        st = aa.find_alloc_states(states[name])[0]
        w_tree, sizes, ws = _leaves(st.weight), [], []
        for k in muon:
            w = np.asarray(w_tree[k], np.float64).reshape(-1)
            n, size = aa.slice_sizes(np.asarray(params_leaf(params, k)).shape)
            assert w.size == n
            ws.extend(w.tolist())
            sizes.extend([size] * n)
        ws, sizes = np.asarray(ws), np.asarray(sizes, np.float64)
        assert np.all(ws >= aa.ALLOC_W_MIN) and np.all(ws <= aa.ALLOC_W_MAX)
        if name in aa.BOUNDED_MODES:
            assert np.all(ws >= aa.BOUNDED_W[0] - 1e-6) and np.all(ws <= aa.BOUNDED_W[1] + 1e-6), (name, ws)
        assert abs(float(np.sum(sizes * ws) / np.sum(sizes)) - 1.0) <= 1e-5
        assert np.ptp(ws) > 1e-3, f"{name}: the allocation never moved a weight"
        if name in aa.DITHER_MODES:
            d = aa.DITHER_DELTAS[name]
            np.testing.assert_allclose(ws.max() / ws.min(), (1 + d) / (1 - d), rtol=1e-4)  # two levels 1 -+ d, rescaled
        # every non-head, non-Adam group is unchanged; the Muon matrices' angle is w x the control's (last step)
        (_, uc), (_, ua) = runs["control"][-1], runs[name][-1]
        for k in keys:
            if labels[k] not in aa.ALLOC_LABELS:
                assert np.array_equal(np.asarray(uc[k]), np.asarray(ua[k])), (name, k)
                continue
            p = np.asarray(params_leaf(params, k), np.float64)
            w = np.asarray(w_tree[k], np.float64)
            for i in range(w.reshape(-1).size):
                sl = (slice(None),) * 2 if p.ndim == 2 else (i,)
                ang = []
                for u in (uc, ua):
                    q = p[sl] + np.asarray(u[k], np.float64)[sl]
                    cos = np.sum(q * p[sl]) / (np.linalg.norm(q) * np.linalg.norm(p[sl]))
                    ang.append(math.acos(min(cos, 1.0)))
                if ang[0] > 1e-4:
                    assert abs(ang[1] / ang[0] - w.reshape(-1)[i]) < 2e-2 * w.reshape(-1)[i], (name, k, i, ang)
        log = HiddenNormLog(dataclasses.replace(base, angle_alloc=name), params)
        with jax.set_mesh(mesh):
            row = log.measure(states[name], params, total)
        assert abs(row["hidden/alloc_w_pmean"] - 1.0) < 1e-5, row["hidden/alloc_w_pmean"]
        assert row["hidden/alloc_count"] == total
        print(name, "w range", float(ws.min()), float(ws.max()), "rho", row["hidden/alloc_rho_min"],
              row["hidden/alloc_rho_max"])
    # the signal leaves get more angle than the pure-noise leaves under sig (parameter-weighted, last step)
    st = aa.find_alloc_states(states["sig"])[0]
    w_tree = _leaves(st.weight)
    hi = [float(np.mean(np.asarray(w_tree[k]))) for k in muon if signal[k] == 1.0]
    lo = [float(np.mean(np.asarray(w_tree[k]))) for k in muon if signal[k] == 0.0]
    if hi and lo:
        assert np.mean(hi) > np.mean(lo), (hi, lo)


def params_leaf(params, key):
    import jax

    return {jax.tree_util.keystr(p): x for p, x in jax.tree_util.tree_flatten_with_path(params)[0]}[key]


@pytest.mark.timeout(1800)
def test_optimizer():
    from pathlib import Path

    from levanter.testing.cpu_devices import run_on_cpu_devices

    run_on_cpu_devices(
        f"import sys; sys.path.insert(0, {str(Path(__file__).parent)!r}); "
        "import test_angle_alloc as t; t.check_optimizer()",
        device_count=2,
    )


def test_validation_and_labels():
    from experiments.belay_loop import elra_read
    from experiments.grug.fast_track.test_radial_muonh import _optimizer

    with pytest.raises(ValueError):
        _optimizer(**_NONSI_TLD, angle_alloc="bogus")
    with pytest.raises(ValueError):
        _optimizer(muonw=True, angle_alloc="sig")
    assert speedrun_arm.ELR_DITHER_MODES == aa.DITHER_MODES
    assert _optimizer(**_NONSI_TLD).angle_alloc is None
    assert elra_read.CELLS["sigalloc"] == elra_read.CTRL + "-asig"
    assert elra_read.CELLS["permalloc"] == elra_read.CTRL + "-aperm"
