# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""okls_kernel tests (self-contained: JAX, optax, numpy, pytest). CPU; no training.

(1) the bucket plan; (2) the transform matches a float64 reference of the OKLS update equations (``_Ref``)
over a trajectory (exact roots: tight; CANS: to the fp16 iteration's accuracy), for wide, tall, square, 3D and 4D
leaves in one tree; (3) on 4 CPU devices, buckets spread over the devices and expert banks sharded over the expert
axis give the unsharded result, with the state's sharding fixed across steps; (4) a zero first gradient warm-starts
late; (5) ``refresh_every`` k refreshes the roots on every k-th update only; (6) ``mm=bf16x3`` stays near ``highest``."""

import math
import os
import subprocess
import sys
import textwrap

import jax
import jax.numpy as jnp
import numpy as np
import pytest

pytestmark = pytest.mark.timeout(900)

B1, B2, EPS = 0.9684, 0.9482, 1e-9
# CANS-mode bar: the fp16 GEMM inputs give each root 1-2% error at these toy sizes (6-10 dims; 0.15-0.3% at the
# model's 256-512, exact-GEMM CANS 2e-5; numpy emulation, 2026-12-07), so two fp16 roundings of one direction
# (two roots each) differ by up to ~5%. The plumbing is checked tight with exact roots.
CANS_TOL = 6e-2


def _tree(key):
    k = jax.random.split(key, 5)
    return {"wide": jax.random.normal(k[0], (6, 10)), "tall": jax.random.normal(k[1], (10, 6)),
            "stack": jax.random.normal(k[2], (3, 10, 6)), "sq": jax.random.normal(k[3], (2, 8, 8)),
            "bank": jax.random.normal(k[4], (2, 4, 6, 10))}


def _matrices(x):
    x = np.asarray(x, np.float64)
    return x.reshape((-1, *x.shape[-2:]))


def _inv_sqrt(s):
    w, v = np.linalg.eigh(0.5 * (s + s.T))
    return (v / np.sqrt(w)) @ v.T


class _Ref:
    """The OKLS update of one matrix written directly from its equations (README, Algorithm), float64, exact (eigh)
    roots, warm start on the first nonzero G."""

    def __init__(self, m, n, b1=B1, b2=B2, eps=EPS):
        self.m, self.n, self.b1, self.b2, self.eps = m, n, b1, b2, eps
        self.mom = np.zeros((m, n))
        self.started = False

    def step(self, g):
        m, n, eps = self.m, self.n, self.eps
        if not self.started and np.sum(g * g) > 0:
            f = np.sum(g * g)
            self.s_a = math.sqrt(m / (n * f + eps)) * g @ g.T
            self.s_b = math.sqrt(n / (m * f + eps)) * g.T @ g
            self.s_a += (np.linalg.norm(self.s_a) / math.sqrt(m) + eps) * np.eye(m)
            self.s_b += (np.linalg.norm(self.s_b) / math.sqrt(n) + eps) * np.eye(n)
            self.p_a, self.p_b = _inv_sqrt(self.s_a), _inv_sqrt(self.s_b)
            self.started = True
        self.mom = self.b1 * self.mom + (1 - self.b1) * g
        if not self.started:
            return np.zeros((m, n))
        nest = (1 - self.b1) * g + self.b1 * self.mom
        gpb, pag = g @ self.p_b, self.p_a @ g
        self.s_a = self.b2 * self.s_a + (1 - self.b2) / n * gpb @ gpb.T + eps * np.eye(m)
        self.s_b = self.b2 * self.s_b + (1 - self.b2) / m * pag.T @ pag + eps * np.eye(n)
        self.p_a, self.p_b = _inv_sqrt(self.s_a), _inv_sqrt(self.s_b)
        return self.p_a @ nest @ self.p_b


def test_plan():
    from experiments.grug.fast_track.okls_kernel import plan

    shapes = [(6, 10), (10, 6), (3, 10, 6), (2, 8, 8), (2, 4, 6, 10)]
    buckets = plan(shapes, [False, False, False, False, True], shards=4, expert_shards=2)
    keyed = {(b.m, b.n, b.expert): b for b in buckets}
    assert set(keyed) == {(6, 10, False), (8, 8, False), (6, 10, True)}
    rep = keyed[(6, 10, False)]
    assert [(p.leaf, p.transpose, p.rows) for p in rep.pieces] == [(0, False, 1), (1, True, 1), (2, True, 3)]
    assert (rep.rows, rep.padded) == (5, 8)
    assert (keyed[(8, 8, False)].rows, keyed[(8, 8, False)].padded) == (2, 4)
    ex = keyed[(6, 10, True)]
    assert (ex.rows, ex.padded, ex.pieces[0].rows) == (4, 4, 4)  # per device: 2 layers x 2 local experts
    with pytest.raises(ValueError):
        plan([(2, 3, 6, 10)], [True], shards=4, expert_shards=2)


@pytest.mark.parametrize("root", ["exact", "cans"])
@pytest.mark.parametrize("norm", ["sphere", "matrix"])
def test_matches_float64_reference(root, norm):
    from experiments.grug.fast_track.okls_kernel import okls_directions

    tx = okls_directions(beta1=B1, beta2=B2, eps=EPS, norm=norm, root=root)
    params = _tree(jax.random.key(0))
    state = tx.init(params)
    refs = {k: [_Ref(*v.shape[-2:]) for _ in _matrices(v)] for k, v in params.items()}
    update = jax.jit(tx.update)
    for step in range(8):
        grads = jax.tree.map(lambda p: (1.0 + step) * jax.random.normal(jax.random.key(100 + step), p.shape), params)
        dirs, state = update(grads, state, params)
        assert int(state.count) == step + 1
        for k in params:
            assert dirs[k].shape == params[k].shape and dirs[k].dtype == params[k].dtype
            for i, g in enumerate(_matrices(grads[k])):
                want = refs[k][i].step(g)
                if norm == "matrix":
                    want = want * math.sqrt(g.shape[1]) / np.linalg.norm(want)
                got = _matrices(dirs[k])[i]
                if root == "exact":
                    np.testing.assert_allclose(got, want, rtol=1e-4, atol=1e-4 * np.abs(want).max(),
                                               err_msg=f"step {step} {k}[{i}]")
                else:
                    assert np.linalg.norm(got - want) / np.linalg.norm(want) < CANS_TOL, (step, k, i)


def test_zero_first_gradient():
    from experiments.grug.fast_track.okls_kernel import okls_directions

    tx = okls_directions(beta1=B1, beta2=B2, eps=EPS, root="exact")
    params = _tree(jax.random.key(0))
    state = tx.init(params)
    refs = {k: [_Ref(*v.shape[-2:]) for _ in _matrices(v)] for k, v in params.items()}
    for step in range(5):
        grads = jax.tree.map(lambda p: jax.random.normal(jax.random.key(50 + step), p.shape), params)
        if step < 2:  # all of "wide" and expert 0 of "bank" start late
            grads["wide"] = jnp.zeros_like(grads["wide"])
            grads["bank"] = grads["bank"].at[:, 0].set(0.0)
        dirs, state = tx.update(grads, state, params)
        for k in params:
            assert np.all(np.isfinite(np.asarray(dirs[k])))
            for i, g in enumerate(_matrices(grads[k])):
                want, got = refs[k][i].step(g), _matrices(dirs[k])[i]
                np.testing.assert_allclose(got, want, rtol=1e-4, atol=1e-4 * max(np.abs(want).max(), 1e-30))


def test_refresh_every_k():
    from experiments.grug.fast_track.okls_kernel import exact_inv_sqrt  # schedule, not root accuracy
    from experiments.grug.fast_track.okls_kernel.core import Factors, okls_update

    rows, m, n, k = 5, 6, 10, 3
    g0 = jax.random.normal(jax.random.key(0), (rows, m, n))
    f = Factors(*(jnp.zeros((rows, d, d)) for d in (m, n, m, n)))
    mom = jnp.zeros((rows, m, n))
    kw = dict(beta1=B1, beta2=B2, eps=EPS, root=exact_inv_sqrt)
    _, mom, f = okls_update(jnp.int32(1), g0, mom, f, **kw, refresh_every=k)  # warm start: warm roots kept
    for count in range(2, 8):
        g = jax.random.normal(jax.random.key(count), (rows, m, n))
        _, mom2, f2 = okls_update(jnp.int32(count), g, mom, f, **kw, refresh_every=k)
        for got, s, prev in ((f2.p_a, f2.s_a, f.p_a), (f2.p_b, f2.s_b, f.p_b)):
            want = exact_inv_sqrt(s) if count % k == 0 else prev
            np.testing.assert_allclose(np.asarray(got), np.asarray(want), rtol=1e-3, atol=1e-5, err_msg=str(count))
        assert not np.allclose(np.asarray(f2.s_a), np.asarray(f.s_a))  # the factors update every step
        mom, f = mom2, f2


def test_bf16x3_close_to_highest():
    from experiments.grug.fast_track.okls_kernel import okls_directions

    params = _tree(jax.random.key(0))
    out = {}
    for mm in ("highest", "bf16x3"):
        tx = okls_directions(beta1=B1, beta2=B2, eps=EPS, root="exact", mm=mm)
        state = tx.init(params)
        try:
            for step in range(4):
                grads = jax.tree.map(lambda p: jax.random.normal(jax.random.key(9 + step), p.shape), params)
                dirs, state = jax.jit(tx.update)(grads, state, params)
        except Exception as exc:  # noqa: BLE001
            if mm == "bf16x3":
                pytest.skip(f"bf16x3 dot algorithm unsupported on {jax.default_backend()}: {exc!r}"[:300])
            raise
        out[mm] = dirs
    for k in params:
        a, b = np.asarray(out["highest"][k], np.float64), np.asarray(out["bf16x3"][k], np.float64)
        assert np.linalg.norm(a - b) / np.linalg.norm(a) < 1e-3, k


SHARDED = textwrap.dedent('''
    import jax, jax.numpy as jnp, numpy as np
    from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec as P
    from experiments.grug.fast_track.okls_kernel import okls_directions
    from experiments.grug.fast_track.okls_kernel import test_okls_kernel as t
    assert jax.device_count() == 4
    mesh = Mesh(np.asarray(jax.devices()).reshape((1, 2, 2, 1)), ("replica", "data", "expert", "model"),
                axis_types=(AxisType.Explicit,) * 4)
    specs = {"wide": P(None, None), "tall": P(None, "data"), "stack": P(None, None, None), "sq": P(None, None, None),
             "bank": P(None, "expert", None, None)}
    for root, mm, k in (("exact", "highest", 1), ("cans", "highest", 1), ("exact", "highest", 3)):
        tx = okls_directions(beta1=t.B1, beta2=t.B2, eps=t.EPS, root=root, mm=mm, refresh_every=k)
        params = t._tree(jax.random.key(1))
        ref_state = tx.init(params)
        ref_update = jax.jit(tx.update)
        with jax.set_mesh(mesh):
            put = lambda tree: {kk: jax.device_put(v, NamedSharding(mesh, specs[kk])) for kk, v in tree.items()}
            sharded = put(params)
            state = jax.jit(tx.init)(sharded)
            update = jax.jit(tx.update)
            init_specs = jax.tree.map(lambda x: x.sharding.spec, state)
            assert any(s == P(("data", "expert"), None, None) for s in jax.tree.leaves(init_specs,
                       is_leaf=lambda x: isinstance(x, P))), init_specs
            for step in range(1, 6):
                grads = jax.tree.map(lambda p: jax.random.normal(jax.random.key(10 + step), p.shape), params)
                dirs, state = update(put(grads), state, sharded)
                assert jax.tree.map(lambda x: x.sharding.spec, state) == init_specs
                for kk in params:
                    assert dirs[kk].sharding.spec == specs[kk], (kk, dirs[kk].sharding)
        # the unsharded reference, outside the mesh
        for step in range(1, 6):
            grads = jax.tree.map(lambda p: jax.random.normal(jax.random.key(10 + step), p.shape), params)
            ref_dirs, ref_state = ref_update(grads, ref_state, params)
        for kk in params:
            got, want = np.asarray(dirs[kk], np.float64), np.asarray(ref_dirs[kk], np.float64)
            rel = np.linalg.norm(got - want) / np.linalg.norm(want)
            assert rel < (1e-4 if root == "exact" else t.CANS_TOL), (root, k, kk, rel)
    print("SHARDED_OK")
''')


def test_sharded_matches_unsharded():
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.abspath(os.path.join(here, *[".."] * 4))
    env = {**os.environ, "XLA_FLAGS": "--xla_force_host_platform_device_count=4", "JAX_PLATFORMS": "cpu",
           "PYTHONPATH": os.pathsep.join([root, here, os.environ.get("PYTHONPATH", "")])}
    proc = subprocess.run([sys.executable, "-c", SHARDED], env=env, capture_output=True, text=True, timeout=800)
    assert "SHARDED_OK" in proc.stdout, proc.stdout[-3000:] + proc.stderr[-6000:]


def test_bench_modes_agree():
    """bench.py's per-leaf and bucketed modes compute the same directions; both run."""
    from experiments.grug.fast_track.okls_kernel.bench import bench, parse_shapes, per_leaf
    from experiments.grug.fast_track.okls_kernel import okls_directions

    shapes = parse_shapes("1x2x6x10,2@10x6,3x8x8")
    assert shapes == [(1, 2, 6, 10), (10, 6), (10, 6), (3, 8, 8)] and len(parse_shapes("d512")) == 40
    grads = [jax.random.normal(jax.random.key(i), s) for i, s in enumerate(shapes)]
    kw = dict(beta1=B1, beta2=B2, eps=EPS)
    a_tx, b_tx = per_leaf(**kw), okls_directions(**kw)
    a_st, b_st = a_tx.init(grads), b_tx.init(grads)
    for _ in range(3):
        a, a_st = jax.jit(a_tx.update)(grads, a_st, grads)
        b, b_st = jax.jit(b_tx.update)(grads, b_st, grads)
    for x, y in zip(a, b, strict=True):
        assert np.linalg.norm(np.asarray(x) - np.asarray(y)) / np.linalg.norm(np.asarray(x)) < CANS_TOL
    for mode in ("per_leaf", "bucketed"):
        r = bench(shapes, mode, 2, **kw, mm="highest", refresh_every=1)
        assert r["finite"] and r["ms_median"] > 0 and r["matrices"] == 2 + 2 + 3


def test_waiting_rows_need_no_mask():
    """A waiting matrix (zero gradient so far) and a padding row keep S = 0 and D = 0 with finite roots, and the
    live rows are unaffected (no masking pass in the update)."""
    from experiments.grug.fast_track.okls_kernel import cans_inv_sqrt
    from experiments.grug.fast_track.okls_kernel.core import Factors, okls_update

    rows, m, n = 3, 6, 10
    f = Factors(*(jnp.zeros((rows, d, d)) for d in (m, n, m, n)))
    mom = jnp.zeros((rows, m, n))
    kw = dict(beta1=B1, beta2=B2, eps=EPS, root=cans_inv_sqrt)
    assert np.all(np.isfinite(np.asarray(cans_inv_sqrt(jnp.zeros((2, 5, 5))))))
    for count in range(1, 4):
        g = jax.random.normal(jax.random.key(count), (rows, m, n)).at[1].set(0.0)
        d, mom, f = jax.jit(lambda c, gg, mm, ff: okls_update(c, gg, mm, ff, **kw))(jnp.int32(count), g, mom, f)
        assert np.all(np.isfinite(np.asarray(d))) and all(np.all(np.isfinite(np.asarray(x))) for x in f)
        assert np.all(np.asarray(d[1]) == 0) and np.all(np.asarray(f.s_a[1]) == 0) and np.all(np.asarray(f.s_b[1]) == 0)
        assert np.all(np.asarray(mom[1]) == 0) and np.linalg.norm(np.asarray(d[0])) > 0


def test_ablate_validates():
    from experiments.grug.fast_track.okls_kernel import okls_directions

    with pytest.raises(ValueError):
        okls_directions(beta1=B1, beta2=B2, eps=EPS, ablate=("nope",)).update(_tree(jax.random.key(0)),
                                                                                okls_directions(beta1=B1, beta2=B2, eps=EPS).init(_tree(jax.random.key(0))))


@pytest.mark.parametrize("k", [1, 3])
def test_balance_keeps_directions_and_equalizes_scales(k):
    """``balance``: at eps = 0 the directions are the unbalanced ones (the S_a / c, c S_b gauge; with refresh_every,
    the kept roots follow it), and every pair ends with tr S_a / m = tr S_b / n."""
    from experiments.grug.fast_track.okls_kernel import exact_inv_sqrt
    from experiments.grug.fast_track.okls_kernel.core import Factors, okls_update

    rows, m, n = 4, 6, 10
    kw = dict(beta1=B1, beta2=B2, eps=0.0, root=exact_inv_sqrt, refresh_every=k)
    zero = Factors(*(jnp.zeros((rows, d, d)) for d in (m, n, m, n)))
    state = {False: (jnp.zeros((rows, m, n)), zero), True: (jnp.zeros((rows, m, n)), zero)}
    ratio = {}
    for count in range(1, 13):
        # a gradient scale that changes along the trajectory, unequal on the two sides
        g = jax.random.normal(jax.random.key(count), (rows, m, n)) * jnp.linspace(0.2, 3.0, m)[:, None] * (1.5 ** count)
        out = {}
        for bal in (False, True):
            d, mom, f = okls_update(jnp.int32(count), g, *state[bal], **kw, balance=bal)
            state[bal], out[bal] = (mom, f), np.asarray(d, np.float64)
            ta = np.trace(np.asarray(f.s_a), axis1=-2, axis2=-1) / m
            tb = np.trace(np.asarray(f.s_b), axis1=-2, axis2=-1) / n
            ratio[bal] = ta / tb
        np.testing.assert_allclose(out[True], out[False], rtol=2e-4, atol=2e-4 * np.abs(out[False]).max())
    np.testing.assert_allclose(ratio[True], 1.0, rtol=1e-4)
    assert np.max(np.abs(np.log(ratio[False]))) > 1e-3  # unbalanced, the pairs are not at equal scales (non-trivial)


def test_balance_skips_waiting_rows():
    from experiments.grug.fast_track.okls_kernel import exact_inv_sqrt
    from experiments.grug.fast_track.okls_kernel.core import Factors, okls_update

    rows, m, n = 3, 4, 5
    g = jax.random.normal(jax.random.key(0), (rows, m, n)).at[1].set(0.0)
    f = Factors(*(jnp.zeros((rows, d, d)) for d in (m, n, m, n)))
    d, _, f = okls_update(jnp.int32(1), g, jnp.zeros((rows, m, n)), f, beta1=B1, beta2=B2, eps=EPS,
                          root=exact_inv_sqrt, balance=True)
    assert np.all(np.isfinite(np.asarray(d))) and np.all(np.asarray(d[1]) == 0)
    assert np.all(np.asarray(f.s_a[1]) == 0) and np.all(np.asarray(f.s_b[1]) == 0)


def test_relative_ridge_is_the_damped_root():
    from experiments.grug.fast_track.okls_kernel import exact_inv_sqrt, relative_ridge

    a = np.asarray(jax.random.normal(jax.random.key(0), (3, 7, 7)), np.float64)
    s = a @ np.swapaxes(a, -1, -2)
    s[2] = 0.0  # a waiting matrix: no ridge, stays zero
    got = np.asarray(relative_ridge(exact_inv_sqrt, 0.05)(jnp.asarray(s, jnp.float32)), np.float64)
    for i in range(2):
        want = _inv_sqrt(s[i] + 0.05 * np.trace(s[i]) / 7 * np.eye(7))
        np.testing.assert_allclose(got[i], want, rtol=1e-4, atol=1e-4 * np.abs(want).max())
    assert relative_ridge(exact_inv_sqrt, 0.0) is exact_inv_sqrt


def _shrinking_run(scale, eps, eps_rel, steps=24, rows=3, m=6, n=10):
    """Directions of a gradient stream whose scale falls 1 -> 1e-2 over the run (as the speedrun's factors do over
    the first ~100 steps), times ``scale``; the last step's direction and the damped root's condition number."""
    from experiments.grug.fast_track.okls_kernel import exact_inv_sqrt
    from experiments.grug.fast_track.okls_kernel.core import Factors, okls_update

    mom, f = jnp.zeros((rows, m, n)), Factors(*(jnp.zeros((rows, d, d)) for d in (m, n, m, n)))
    base = jax.random.normal(jax.random.key(7), (rows, m, n)) * jnp.linspace(0.3, 3.0, n)  # anisotropic columns
    for count in range(1, steps + 1):
        g = (base + 0.3 * jax.random.normal(jax.random.key(count), (rows, m, n))) * scale * 1e-2 ** (count / steps)
        d, mom, f = okls_update(jnp.int32(count), g, mom, f, beta1=B1, beta2=B2, eps=eps, root=exact_inv_sqrt,
                                eps_rel=eps_rel)
    p = np.asarray(f.p_b, np.float64)
    cond = np.linalg.cond(p) ** 2  # P_b = (S_b + ridge)^-1/2
    return np.asarray(d, np.float64), np.median(cond)


def test_relative_ridge_fixes_the_eps_slow_mode():
    """Regression for the eps 1e-7 / b2 .98 slow mode (okls-diag4: the absolute floor eps / (1 - b2) grew to 70-100%
    of the shrinking factors' mean eigenvalue and the preconditioner collapsed to a multiple of I). With the
    absolute eps 1e-7, the same gradients at a 1e-6 smaller scale give a near-identity preconditioner and a
    different direction; with ``eps_rel`` (eps = 0) the directions are identical at any scale and the damped
    factors keep their conditioning. (Numpy float64 mirror: cond 3.7 vs 1.5, direction change 0.12.)"""
    d_big, cond_big = _shrinking_run(1.0, 1e-7, 0.0)
    d_small, cond_small = _shrinking_run(1e-6, 1e-7, 0.0)
    unit = lambda d: d / np.linalg.norm(d, axis=(-2, -1), keepdims=True)  # noqa: E731  (the sphere step's view)
    assert np.max(np.abs(unit(d_small) - unit(d_big))) > 0.05  # eps_rel 0: the floor swamps the small factors
    assert cond_small < 2.0 < cond_big  # ... and its preconditioner is ~I

    r_big, rc_big = _shrinking_run(1.0, 0.0, 0.03)
    r_small, rc_small = _shrinking_run(1e-6, 0.0, 0.03)
    np.testing.assert_allclose(unit(r_small), unit(r_big), rtol=1e-3, atol=1e-4)
    assert abs(rc_small / rc_big - 1) < 1e-2 and rc_big > 2.0
    assert rc_big <= 1 + 10 / 0.03  # cond <= 1 + (lambda_max / mean) / eps_rel, lambda_max / mean <= n


def test_eps_rel_pins_the_gauge_and_warm_ridge():
    """eps_rel turns ``balance`` on: with eps = 0 nothing else pins the S_a / S_b gauge (okls-diag5 at b2 .98: log10
    scales -9.5 / -3.9 by step 800), so every pair ends at tr S_a / m = tr S_b / n. ``warm_ridge`` scales the warm
    start's isotropic term: 0 leaves the scaled Gram matrices (plus eps)."""
    from experiments.grug.fast_track.okls_kernel import exact_inv_sqrt
    from experiments.grug.fast_track.okls_kernel.core import Factors, okls_update, warm_start

    rows, m, n = 3, 6, 10
    mom, f = jnp.zeros((rows, m, n)), Factors(*(jnp.zeros((rows, d, d)) for d in (m, n, m, n)))
    for count in range(1, 9):
        g = jax.random.normal(jax.random.key(count), (rows, m, n)) * jnp.linspace(0.2, 3.0, m)[:, None] * 2.0 ** count
        d, mom, f = okls_update(jnp.int32(count), g, mom, f, beta1=B1, beta2=0.98, eps=0.0, root=exact_inv_sqrt,
                                eps_rel=0.03, warm_ridge=0.0)
        assert np.all(np.isfinite(np.asarray(d)))
    ta = np.trace(np.asarray(f.s_a), axis1=-2, axis2=-1) / m
    tb = np.trace(np.asarray(f.s_b), axis1=-2, axis2=-1) / n
    np.testing.assert_allclose(ta / tb, 1.0, rtol=1e-4)

    g = jax.random.normal(jax.random.key(0), (rows, m, n))
    s0 = np.asarray(warm_start(g, 0.0, exact_inv_sqrt, jnp.matmul, 0.0).s_a, np.float64)
    gram = np.einsum("bij,bkj->bik", np.asarray(g, np.float64), np.asarray(g, np.float64))
    scale = np.sqrt(m / (n * np.sum(np.asarray(g, np.float64) ** 2, axis=(-2, -1))))[:, None, None]
    np.testing.assert_allclose(s0, scale * gram, rtol=1e-4, atol=1e-6)
    s1 = np.asarray(warm_start(g, 0.0, exact_inv_sqrt, jnp.matmul).s_a, np.float64)
    k = np.linalg.norm(scale * gram, axis=(-2, -1)) / np.sqrt(m)
    np.testing.assert_allclose(s1, scale * gram + k[:, None, None] * np.eye(m), rtol=1e-4, atol=1e-6)


def test_warm_ridge_zero_needs_eps_rel():
    from experiments.grug.fast_track.okls_kernel import okls_directions

    with pytest.raises(ValueError):
        okls_directions(beta1=B1, beta2=B2, eps=EPS, warm_ridge=0.0)
    okls_directions(beta1=B1, beta2=B2, eps=0.0, eps_rel=0.03, warm_ridge=0.0)


@pytest.mark.parametrize("refresh,balance,eps_rel,warm_ridge", [(1, True, 0.0, 1.0), (3, False, 0.0, 1.0),
                                                                (3, True, 0.0, 1.0), (1, False, 0.03, 1.0),
                                                                (3, False, 0.03, 0.0)])
def test_transform_conds_match_per_matrix_updates(refresh, balance, eps_rel, warm_ridge):
    """The transform hoists the warm-start and refresh conds over all buckets (one host sync each on GPU, not one per
    bucket); its directions equal ``core.okls_update`` run leaf by leaf with that leaf's own conds, with some
    matrices warm-starting late and roots kept between refreshes (exact roots: tight)."""
    from experiments.grug.fast_track.okls_kernel import exact_inv_sqrt, okls_directions
    from experiments.grug.fast_track.okls_kernel.core import Factors, okls_update

    params = _tree(jax.random.key(0))
    tx = okls_directions(beta1=B1, beta2=B2, eps=EPS, root="exact", refresh_every=refresh, balance=balance,
                         eps_rel=eps_rel, warm_ridge=warm_ridge)
    state = tx.init(params)
    kw = dict(beta1=B1, beta2=B2, eps=EPS, root=exact_inv_sqrt, refresh_every=refresh, balance=balance,
              eps_rel=eps_rel, warm_ridge=warm_ridge)

    def zeros(x):
        rows, (m, n) = len(_matrices(x)), x.shape[-2:]
        return jnp.zeros((rows, m, n)), Factors(*(jnp.zeros((rows, d, d)) for d in (m, n, m, n)))

    ref = {k: zeros(v) for k, v in params.items()}
    for count in range(1, 8):
        grads = jax.tree.map(lambda p: jax.random.normal(jax.random.key(100 + count), p.shape), params)
        if count < 3:  # "wide" and expert 0 of "bank" warm-start at step 3; the rest at step 1
            grads["wide"] = jnp.zeros_like(grads["wide"])
            grads["bank"] = grads["bank"].at[:, 0].set(0.0)
        dirs, state = jax.jit(tx.update)(grads, state, params)
        for k in params:
            g = jnp.asarray(_matrices(grads[k]), jnp.float32)
            d, mom, f = okls_update(jnp.int32(count), g, *ref[k], **kw)
            ref[k] = (mom, f)
            want, got = np.asarray(d, np.float64), _matrices(dirs[k])
            np.testing.assert_allclose(got, want, rtol=1e-4, atol=1e-4 * max(np.abs(want).max(), 1e-30),
                                       err_msg=f"{k} step {count}")


def test_cans_schedules_converge():
    """Each ``CANS_SCHEDULES`` entry takes every eigenvalue ratio in [delta, 1] to |x - 1| <= 1e-3 (exact arithmetic,
    scalar recursion), with the step counts the README quotes."""
    from experiments.grug.fast_track.okls_kernel.cans import CANS_SCHEDULES

    steps = {}
    for delta, coeffs in CANS_SCHEDULES.items():
        s = np.logspace(np.log10(delta), 0, 4001)
        y, z = s.copy(), np.ones_like(s)
        for a, b in coeffs:
            x = z * y
            y, z = a * y + b * y * x, a * z + b * x * z
        assert np.max(np.abs(z * np.sqrt(s) - 1)) < 1e-3, delta  # the root itself
        steps[delta] = len(coeffs)
    assert steps == {1e-2: 5, 1e-3: 6, 1e-4: 7, 1e-5: 9, 1e-6: 10}


@pytest.mark.parametrize("kappa,delta,tol", [(30, 1e-2, 1e-2), (1e2, 1e-3, 1e-2), (1e3, 1e-4, 1e-2),
                                             (1e4, 1e-5, 1e-2)])
def test_cans_delta_roots(kappa, delta, tol):
    """fp16 GEMMs: a schedule that covers the spectrum (with the bound's overshoot) gives the root to the fp16 floor
    (numpy emulation at 256 dims, 2026-12-06: 5e-4 to 4e-3); eigenvalues far
    below delta get a finite, floored root."""
    from experiments.grug.fast_track.okls_kernel import cans_inv_sqrt

    n = 48
    q, _ = np.linalg.qr(np.random.default_rng(0).standard_normal((n, n)))
    ev = np.logspace(0, -np.log10(kappa), n) * 0.5
    s = jnp.asarray((q * ev) @ q.T, jnp.float32)[None]
    exact = (q / np.sqrt(ev)) @ q.T
    got = np.asarray(jax.jit(lambda x: cans_inv_sqrt(x, delta))(s)[0], np.float64)
    rel = np.linalg.norm(got - exact) / np.linalg.norm(exact)
    assert rel < tol, rel
    # far outside the schedule: finite, and no larger than the exact root (a floor, not a blow-up)
    ev2 = ev.copy()
    ev2[-1] = ev[0] * delta * 1e-3
    s2 = jnp.asarray((q * ev2) @ q.T, jnp.float32)[None]
    got2 = np.asarray(cans_inv_sqrt(s2, delta)[0], np.float64)
    assert np.all(np.isfinite(got2))
    assert np.linalg.eigvalsh(0.5 * (got2 + got2.T)).max() <= 1.05 / np.sqrt(ev2[-1])


def test_cans_delta_in_the_transform():
    from experiments.grug.fast_track.okls_kernel import okls_directions

    params = _tree(jax.random.key(0))
    base = okls_directions(beta1=B1, beta2=B2, eps=EPS, root="exact")
    short = okls_directions(beta1=B1, beta2=B2, eps=EPS, cans_delta=1e-4)
    sb, ss = base.init(params), short.init(params)
    for step in range(3):
        grads = jax.tree.map(lambda p: jax.random.normal(jax.random.key(70 + step), p.shape), params)
        a, sb = jax.jit(base.update)(grads, sb, params)
        b, ss = jax.jit(short.update)(grads, ss, params)
        for k in params:
            x, y = np.asarray(a[k], np.float64), np.asarray(b[k], np.float64)
            assert np.linalg.norm(x - y) / np.linalg.norm(x) < CANS_TOL, (k, step)
    with pytest.raises(ValueError):
        okls_directions(beta1=B1, beta2=B2, eps=EPS, cans_delta=3e-4)  # no such schedule


QUINTIC = ((3.4445, -4.7750, 2.0315),) * 5


def test_post_ns_orthogonalizes_the_okls_direction():
    """``post="ns"`` (variant B2) returns Muon's Newton-Schulz of the OKLS direction: same as applying
    ``core.newton_schulz`` (wide orientation) to the plain directions, with singular values near 1."""
    from experiments.grug.fast_track.okls_kernel import okls_directions
    from experiments.grug.fast_track.okls_kernel.core import newton_schulz

    params = _tree(jax.random.key(0))
    plain = okls_directions(beta1=B1, beta2=B2, eps=EPS, root="exact")
    post = okls_directions(beta1=B1, beta2=B2, eps=EPS, root="exact", post="ns", ns_coeffs=QUINTIC)
    sp, sq = plain.init(params), post.init(params)
    for step in range(2):
        grads = jax.tree.map(lambda p: jax.random.normal(jax.random.key(90 + step), p.shape), params)
        a, sp = jax.jit(plain.update)(grads, sp, params)
        b, sq = jax.jit(post.update)(grads, sq, params)
    for k in params:
        d = jnp.asarray(_matrices(a[k]), jnp.float32)
        tall = d.shape[-2] > d.shape[-1]
        wide = jnp.swapaxes(d, -1, -2) if tall else d
        want = np.asarray(newton_schulz(wide, QUINTIC), np.float64)
        want = np.swapaxes(want, -1, -2) if tall else want
        got = _matrices(b[k])
        np.testing.assert_allclose(got, want, rtol=2e-2, atol=2e-2 * np.abs(want).max(), err_msg=k)
        sv = np.linalg.svd(got, compute_uv=False)
        assert sv.max() < 1.3 and np.median(sv) > 0.6, (k, sv.min(), sv.max())
    with pytest.raises(ValueError):
        okls_directions(beta1=B1, beta2=B2, eps=EPS, post="ns")  # needs coefficients


def _tf32_or_skip(fn, *args):
    try:
        return fn(*args)
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"TF32 dot algorithm unsupported on {jax.default_backend()}: {exc!r}"[:300])


def test_cans_tf32_roots():
    """``gemm="tf32"``: same schedule as plain fp32 matrices with TF32 GEMMs; root to the fp16 path's accuracy
    (numpy TF32 emulation at 256 dims, 2026-12-06: 5e-4 to 5e-3). Where TF32 is unsupported (CPU) the numerics are
    skipped and only the validation runs."""
    from experiments.grug.fast_track.okls_kernel import cans_inv_sqrt

    with pytest.raises(ValueError):
        cans_inv_sqrt(jnp.eye(4)[None], 1e-4, gemm="fp8")
    n = 48
    q, _ = np.linalg.qr(np.random.default_rng(1).standard_normal((n, n)))
    ev = np.logspace(0, -3, n)
    s = jnp.asarray((q * ev) @ q.T, jnp.float32)[None]
    exact = (q / np.sqrt(ev)) @ q.T
    got = np.asarray(_tf32_or_skip(jax.jit(lambda x: cans_inv_sqrt(x, 1e-4, gemm="tf32")), s)[0], np.float64)
    assert np.linalg.norm(got - exact) / np.linalg.norm(exact) < 1e-2


def test_tf32_modes_in_the_transform():
    from experiments.grug.fast_track.okls_kernel import okls_directions

    with pytest.raises(ValueError):
        okls_directions(beta1=B1, beta2=B2, eps=EPS, cans_gemm="fp8")
    params = _tree(jax.random.key(0))
    base = okls_directions(beta1=B1, beta2=B2, eps=EPS, root="exact")
    fast = okls_directions(beta1=B1, beta2=B2, eps=EPS, mm="tf32", cans_delta=1e-4, cans_gemm="tf32")
    sb, sf = base.init(params), fast.init(params)

    def run():
        nonlocal sb, sf
        for step in range(3):
            grads = jax.tree.map(lambda p: jax.random.normal(jax.random.key(110 + step), p.shape), params)
            a, sb = jax.jit(base.update)(grads, sb, params)
            b, sf = jax.jit(fast.update)(grads, sf, params)
        return a, b

    a, b = _tf32_or_skip(run)
    for k in params:
        x, y = np.asarray(a[k], np.float64), np.asarray(b[k], np.float64)
        assert np.linalg.norm(x - y) / np.linalg.norm(x) < CANS_TOL, k


def test_lambda_max_bound():
    """``lambda_max_bound`` bounds the largest eigenvalue from above, within the classical bounds' slack (at most n
    times), across scales from 1e-30 to 1e30; an all-zero matrix gives 0."""
    from experiments.grug.fast_track.okls_kernel import lambda_max_bound

    rng = np.random.default_rng(3)
    for n in (2, 7, 64):
        for scale in (1e-30, 1e-6, 1.0, 1e30):
            a = rng.standard_normal((5, n, 2 * n))
            s = (a @ np.swapaxes(a, -1, -2)) / (2 * n)
            s[1] = np.diag(np.logspace(0, -6, n))  # diagonal: Collatz-Wielandt is exact
            s *= scale
            true = np.linalg.eigvalsh(s)[..., -1]
            got = np.asarray(lambda_max_bound(jnp.asarray(s, jnp.float32)), np.float64)
            assert np.all(np.isfinite(got)) and np.all(got >= true * (1 - 1e-5)), (n, scale)
            assert np.all(got <= n * true * (1 + 1e-5)), (n, scale)
            np.testing.assert_allclose(got[1], true[1], rtol=1e-5)
    assert float(lambda_max_bound(jnp.zeros((1, 4, 4)))[0]) == 0.0
