# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""TEMPORARY (lead 10:13, 2026-12-07): the rewritten ``cans.py`` against the previous, transcribed one
(``_transcribed_cans.py``) on fixed inputs, so the OKLS reads that ran on the old code (r14293: stable bf16x3 with
the 10-step root; r14358 / r14365 / r14373: stable, CANS delta 1e-4, roots every 3rd or 2nd update) stay valid.
Deleted, with ``_transcribed_cans.py``, in the next commit; the measured maxima go into DECISIONS.

The bar is the kernel's own accuracy: the new root is no less accurate than the old one against exact (eigh) roots
(at most 1.5x its error, plus 1e-4), and the two differ by at most twice the old root's error (two independent fp16
roundings), plus 1e-4. Along a trajectory the directions may differ by at most ``CANS_TOL``, the bar the
kernel tests already use for two fp16 roundings of one direction. CPU only; no training.
"""

import json
import os

import jax
import jax.numpy as jnp
import numpy as np
import pytest

pytestmark = pytest.mark.timeout(900)

CANS_TOL = 6e-2
RESULTS: dict = {}


def _report(capsys, key, value):
    RESULTS[key] = float(value)
    with capsys.disabled():
        print(f"\n[okls-rewrite-parity] {key} = {float(value):.3e}")
    run_dir = os.environ.get("LOOP_RUN_DIR")
    if run_dir:
        with open(os.path.join(run_dir, "okls_rewrite_parity.json"), "w") as f:
            json.dump(RESULTS, f, indent=1, sort_keys=True)


def _spd(rng, b, n, kappa, scale):
    q, _ = np.linalg.qr(rng.standard_normal((b, n, n)))
    w = np.logspace(0, -np.log10(kappa), n) * scale
    return (q * w[:, None, :]) @ np.swapaxes(q, -1, -2)


def _rel(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return np.linalg.norm(a - b, axis=(-2, -1)) / np.linalg.norm(b, axis=(-2, -1))


@pytest.mark.parametrize("n", [6, 10, 64, 256])
@pytest.mark.parametrize("kappa", [10.0, 1e3, 1e5])
@pytest.mark.parametrize("delta", [None, 1e-4, 1e-3])
def test_roots_match_transcribed(n, kappa, delta, capsys):
    """New ``cans_inv_sqrt(s, delta)`` vs the old root on fixed SPD inputs: the old 10-step root for delta None
    (the new default 1e-6 schedule replaces it) and the old ``cans_inv_sqrt_delta`` otherwise."""
    from experiments.grug.fast_track.okls_kernel import _transcribed_cans as old
    from experiments.grug.fast_track.okls_kernel import cans as new

    if delta is not None and kappa > 1.0 / delta:
        pytest.skip("eigenvalues below delta are floored by design in both versions")
    rng = np.random.default_rng(n * 7 + int(np.log10(kappa)))
    s64 = _spd(rng, 3, n, kappa, scale=10.0 ** rng.uniform(-8, 2))
    s = jnp.asarray(s64, jnp.float32)
    if delta is None:
        got, ref = jax.jit(lambda x: new.cans_inv_sqrt(x, 1e-6))(s), jax.jit(old.cans_inv_sqrt)(s)
    else:
        got, ref = (jax.jit(lambda x: new.cans_inv_sqrt(x, delta))(s),
                    jax.jit(lambda x: old.cans_inv_sqrt_delta(x, delta))(s))
    w, v = np.linalg.eigh(s64)
    exact = (v / np.sqrt(w)[..., None, :]) @ np.swapaxes(v, -1, -2)
    diff, err_old, err_new = _rel(got, ref).max(), _rel(ref, exact).max(), _rel(got, exact).max()
    _report(capsys, f"root n{n} kappa{kappa:g} delta{delta}: new vs old", diff)
    assert np.all(np.isfinite(np.asarray(got)))
    assert diff <= 2 * err_old + 1e-4, (diff, err_old)
    assert err_new <= 1.5 * err_old + 1e-4, (err_new, err_old)


def test_lambda_bound_matches_transcribed(capsys):
    """The new bound (Wolkowicz-Styan and Collatz-Wielandt of |S|) vs the old estimate: the same two bounds, so only
    float32 rounding (different prescaling) may differ."""
    from experiments.grug.fast_track.okls_kernel import _transcribed_cans as old
    from experiments.grug.fast_track.okls_kernel import cans as new

    rng = np.random.default_rng(11)
    worst = 0.0
    for n in (6, 10, 64, 256):
        for scale in (1e-12, 1e-4, 1.0, 1e6):
            a = rng.standard_normal((4, n, 2 * n))
            s = jnp.asarray(scale * (a @ np.swapaxes(a, -1, -2)) / (2 * n), jnp.float32)
            got = np.asarray(new.lambda_max_bound(s), np.float64)
            ref = np.asarray(old._estimate_max_eigenvalue(s), np.float64)
            worst = max(worst, float(np.max(np.abs(got / ref - 1.0))))
    _report(capsys, "lambda_max bound: new/old - 1", worst)
    assert worst < 1e-5, worst


def _tree(key):
    k = jax.random.split(key, 4)
    return {"wide": jax.random.normal(k[0], (32, 96)), "tall": jax.random.normal(k[1], (128, 48)),
            "stack": jax.random.normal(k[2], (2, 64, 64)), "bank": jax.random.normal(k[3], (2, 2, 24, 64))}


# the read runs' settings (stable options; on CPU mm="tf32" is not available, so those cells use "highest": the GEMM
# precision is code the rewrite does not touch, the roots are what it changes)
SETTINGS = {
    "r14293 (stable, bf16x3, 10-step root)": dict(eps=0.0, eps_rel=0.03, warm_ridge=0.0, mm="bf16x3", cans_delta=None,
                                                  refresh_every=1),
    "r14358 (stable, delta 1e-4, roots every 3rd)": dict(eps=0.0, eps_rel=0.03, warm_ridge=0.0, mm="highest",
                                                         cans_delta=1e-4, refresh_every=3),
    "r14365 (stable, delta 1e-4, roots every 2nd)": dict(eps=0.0, eps_rel=0.03, warm_ridge=0.0, mm="highest",
                                                         cans_delta=1e-4, refresh_every=2),
    "defaults (eps 1e-9, 10-step root)": dict(eps=1e-9, eps_rel=0.0, warm_ridge=1.0, mm="highest", cans_delta=None,
                                              refresh_every=1),
}


@pytest.mark.parametrize("name", list(SETTINGS))
def test_trajectory_matches_transcribed(name, capsys, monkeypatch):
    """24 OKLS updates with the new roots vs the old roots (``transform.cans_inv_sqrt`` swapped for the old code),
    gradients shrinking 20x as in early training: every direction within ``CANS_TOL``."""
    from experiments.grug.fast_track.okls_kernel import _transcribed_cans as old
    from experiments.grug.fast_track.okls_kernel import okls_directions
    from experiments.grug.fast_track.okls_kernel import transform

    kw = dict(SETTINGS[name])
    old_delta = kw.pop("cans_delta")

    def old_root(s, delta=1e-6, gemm="fp16"):
        return old.cans_inv_sqrt(s) if old_delta is None else old.cans_inv_sqrt_delta(s, delta, gemm=gemm)

    new_delta = 1e-6 if old_delta is None else old_delta
    tx_new = okls_directions(beta1=0.9684, beta2=0.9482, norm="sphere", cans_delta=new_delta, **kw)
    monkeypatch.setattr(transform, "cans_inv_sqrt", old_root)
    tx_old = okls_directions(beta1=0.9684, beta2=0.9482, norm="sphere", cans_delta=new_delta, **kw)
    monkeypatch.undo()
    params = _tree(jax.random.key(0))
    st_new, st_old = tx_new.init(params), tx_old.init(params)
    up_new, up_old = jax.jit(tx_new.update), jax.jit(tx_old.update)
    worst = 0.0
    for step in range(24):
        scale = 20.0 ** (-step / 23)
        grads = jax.tree.map(lambda p: scale * jax.random.normal(jax.random.key(100 + step), p.shape), params)
        d_new, st_new = up_new(grads, st_new, params)
        d_old, st_old = up_old(grads, st_old, params)
        for k in params:
            a = np.asarray(d_new[k], np.float64).reshape(-1, *d_new[k].shape[-2:])
            b = np.asarray(d_old[k], np.float64).reshape(-1, *d_old[k].shape[-2:])
            assert np.all(np.isfinite(a)), (step, k)
            worst = max(worst, float(_rel(a, b).max()))
    _report(capsys, f"trajectory {name}: max direction diff", worst)
    assert worst < CANS_TOL, worst
