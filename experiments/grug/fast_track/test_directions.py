# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Operator-optimizer directions (amendment 1 item 2): MuonEq pre-norm with Sparrow, Polar Express, NorMuon and ORCA.
No training: the Muon transform and the MuonH hyperball step alone, on CPU (no mesh, and one 2-device mesh check)."""

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from levanter.optim.muon import ScaleByMuonState
from levanter.optim.util import NEWTON_SCHULZ_COEFFICIENTS

from experiments.grug.fast_track.grugmuon_stacked import (
    POLAR_EXPRESS_COEFFICIENTS,
    ScaleByNorMuonState,
    _grug_scale_with_muon,
    _newton_schulz_coefficients,
    _zeropower_via_newtonschulz_local,
)
from experiments.grug.fast_track.optimizer import OrcaState, orca_shaping, scale_with_grug_muonh
from experiments.grug.fast_track.test_sparrow import _tree

pytestmark = pytest.mark.timeout(600)


def _step(grads, **kw):
    opt = _grug_scale_with_muon(**{"momentum": 0.0, "nesterov": False, "steps": 5, **kw})
    out, state = opt.update(grads, opt.init(grads), grads)
    return out, state


def _leaves(tree):
    return dict(jax.tree_util.tree_flatten_with_path(tree)[0])


# --- MuonEq pre-norm combined with Sparrow -------------------------------------------------------------------------


@pytest.mark.parametrize("pre", ["in", "out"])
def test_pre_norm_with_sparrow_splits_by_leaf(pre):
    """Sparrow leaves are exactly Sparrow's; the Muon leaves are exactly pre-norm Muon's."""
    grads = _tree()
    both, _ = _step(grads, sparrow=True, pre_norm=pre)
    sparrow, _ = _step(grads, sparrow=True)
    pre_only, _ = _step(grads, pre_norm=pre)
    sparrow_leaves = ("['mlp']['expert_mlp']['w_up']", "['attn']['w_g']")
    for (path, x), y_sp, y_pre in zip(_leaves(both).items(), _leaves(sparrow).values(), _leaves(pre_only).values()):
        name = jax.tree_util.keystr(path)
        ref = y_sp if any(name.endswith(s) for s in sparrow_leaves) else y_pre
        assert np.array_equal(np.asarray(x), np.asarray(ref)), name
    # and pre-norm does change the Muon leaves (the check above is not vacuous)
    plain, _ = _step(grads)
    w_o = lambda t: np.asarray(t["stacked_blocks"]["stacked"]["attn"]["w_o"])
    assert not np.allclose(w_o(both), w_o(plain), atol=1e-3)


def test_pre_norm_rejects_unknown_mode():
    with pytest.raises(ValueError, match="pre_norm"):
        _grug_scale_with_muon(pre_norm="row")


# --- Polar Express --------------------------------------------------------------------------------------------------


def test_polar_express_is_the_papers_list():
    """The paper's listing: safety factor 1.01 on all but the last quintic; levanter's table is it to 4 decimals."""
    assert np.allclose(POLAR_EXPRESS_COEFFICIENTS, NEWTON_SCHULZ_COEFFICIENTS["polar_express"], atol=1e-4)
    a, b, c = POLAR_EXPRESS_COEFFICIENTS[0]
    assert np.isclose(a, 8.28721201814563 / 1.01) and np.isclose(c, 17.300387312530933 / 1.01**5)
    assert POLAR_EXPRESS_COEFFICIENTS[-1] == (1.875, -1.25, 0.375)
    five = _newton_schulz_coefficients("polar_express", 5)
    assert five == POLAR_EXPRESS_COEFFICIENTS[:5]
    assert _newton_schulz_coefficients("polar_express", 10)[8:] == [(1.875, -1.25, 0.375)] * 2


def _sigma_error(x):
    s = np.linalg.svd(np.asarray(x, np.float64), compute_uv=False)
    return float(np.max(np.abs(s - 1.0)))


def _constructed(rng, n, m, s):
    u, _ = np.linalg.qr(rng.standard_normal((n, n)))
    v, _ = np.linalg.qr(rng.standard_normal((m, m)))
    k = len(s)
    return u[:, :k], v[:, :k], (u[:, :k] * s) @ v[:, :k].T


def _ns(x, kind):
    return np.asarray(_zeropower_via_newtonschulz_local(jnp.asarray(x, jnp.float32), 5, 1e-7, kind), np.float64)


def test_polar_express_maps_its_design_interval_into_its_band():
    """Five bf16 steps: every input sigma / ||X||_F >= 1e-3 (the paper's l) comes out in about [0.84, 1.12]."""
    rng = np.random.default_rng(0)
    s = np.concatenate([np.geomspace(1.0, 0.01, 60), np.full(4, 0.0)])
    u, v, x = _constructed(rng, 64, 96, s)
    rel = s / np.linalg.norm(s)
    f = np.diag(u.T @ _ns(x, "polar_express") @ v)  # the output's value on each input singular pair
    keep = rel >= 1e-3
    assert keep.sum() > 50
    assert f[keep].min() > 0.80 and f[keep].max() < 1.17, (f[keep].min(), f[keep].max())


@pytest.mark.parametrize("kind", ["square_gaussian", "ill_conditioned_1e3"])
def test_polar_express_beats_quintic_on_small_singular_values(kind):
    """Where the spectrum reaches sigma / ||X||_F ~ 1e-4 (square Gaussian: about n^-1.5; a geometric spectrum to 1e-3),
    Polar Express's worst singular value is no farther from 1 than the default quintic's (exact maps: 0.85 vs 0.92 and
    0.69 vs 0.84)."""
    rng = np.random.default_rng(0)
    for _ in range(3):
        if kind == "square_gaussian":
            x = rng.standard_normal((256, 256))
        else:
            x = _constructed(rng, 128, 192, np.geomspace(1.0, 1e-3, 128))[2]
        err_pe, err_q = _sigma_error(_ns(x, "polar_express")), _sigma_error(_ns(x, "quintic"))
        assert err_pe <= err_q + 0.02, (kind, err_pe, err_q)


def test_quintic_is_tighter_on_rectangular_gaussian():
    """The trade-off, pinned: with no tail below ~1e-2 of ||X||_F, the default (tuned 5-step) quintic is tighter
    (exact maps on a 128 x 512 Gaussian: 0.03 vs 0.13), so Polar Express is not uniformly more orthogonal here."""
    rng = np.random.default_rng(1)
    x = rng.standard_normal((128, 512))
    err_pe, err_q = _sigma_error(_ns(x, "polar_express")), _sigma_error(_ns(x, "quintic"))
    assert err_q < err_pe < 0.2, (err_pe, err_q)


def test_polar_express_runs_in_the_transform():
    grads = _tree()
    out, _ = jax.jit(lambda g: _step(g, coefficient_type="polar_express"))(grads)
    assert all(bool(jnp.all(jnp.isfinite(x))) for x in jax.tree.leaves(out))


# --- NorMuon --------------------------------------------------------------------------------------------------------


def test_normuon_off_is_muon_bitwise():
    grads = _tree()
    off, state = _step(grads)
    assert isinstance(state, ScaleByMuonState)
    ref, _ = _step(grads, normuon_beta2=0.0)
    for a, b in zip(jax.tree.leaves(off), jax.tree.leaves(ref)):
        assert np.array_equal(np.asarray(a), np.asarray(b))


def test_normuon_first_step_equalizes_output_units():
    """From nu = 0, nu_1 = (1 - beta2) mean_col(O^2), so every output unit's column ends with RMS 1 / sqrt(1 - beta2)."""
    grads = _tree()
    muon, _ = _step(grads)
    out, state = _step(grads, normuon_beta2=0.95)
    assert isinstance(state, ScaleByNorMuonState)
    for o, m in zip(jax.tree.leaves(out), jax.tree.leaves(muon)):
        rms = np.sqrt(np.mean(np.square(np.asarray(o)), axis=-2))
        np.testing.assert_allclose(rms, 1.0 / np.sqrt(0.05), rtol=1e-3)
        cos = jnp.sum(o * m, axis=-2) / (jnp.linalg.norm(o, axis=-2) * jnp.linalg.norm(m, axis=-2))
        np.testing.assert_allclose(np.asarray(cos), 1.0, atol=1e-5)  # each column only rescaled
    for v, g in zip(jax.tree.leaves(state.nu), jax.tree.leaves(grads)):
        assert v.shape == g.shape[:-2] + (1, g.shape[-1])


def test_normuon_second_moment_is_an_ema():
    grads = _tree()
    opt = _grug_scale_with_muon(momentum=0.0, nesterov=False, steps=5, normuon_beta2=0.9)
    state = opt.init(grads)
    out1, state = opt.update(grads, state, grads)
    nu1 = state.nu
    _, state = opt.update(grads, state, grads)
    muon, _ = _step(grads)  # momentum 0: the same Muon direction both steps
    for v1, v2, m in zip(jax.tree.leaves(nu1), jax.tree.leaves(state.nu), jax.tree.leaves(muon)):
        msq = np.mean(np.square(np.asarray(m, np.float64)), axis=-2, keepdims=True)
        np.testing.assert_allclose(np.asarray(v1), 0.1 * msq, rtol=1e-4)
        np.testing.assert_allclose(np.asarray(v2), 0.9 * 0.1 * msq + 0.1 * msq, rtol=1e-4)


def test_normuon_jits_with_sparrow():
    grads = _tree()
    opt = _grug_scale_with_muon(sparrow=True, normuon_beta2=0.95)
    out, state = jax.jit(opt.update)(grads, opt.init(grads), grads)
    assert all(bool(jnp.all(jnp.isfinite(x))) for x in jax.tree.leaves(out))


# --- ORCA -----------------------------------------------------------------------------------------------------------


def _explicit_h(w):
    """(p / r^2) W W^T W - W per matrix, by the shorter-side Gram written out, in float64."""
    w = np.asarray(w, np.float64)
    out = np.empty_like(w)
    for idx in np.ndindex(w.shape[:-2]):
        m = w[idx]
        p = min(m.shape)
        z = m if m.shape[0] <= m.shape[1] else m.T
        h = (p / np.sum(z * z)) * (z @ z.T @ z) - z
        out[idx] = h if m.shape[0] <= m.shape[1] else h.T
    return out


@pytest.mark.parametrize("shape", [(24, 40), (40, 24), (3, 16, 32), (2, 3, 32, 16)])
def test_orca_shaping_is_the_tangent_scale_matched_gram_gradient(shape):
    rng = np.random.default_rng(1)
    w = jnp.asarray(rng.standard_normal(shape) * rng.uniform(0.5, 2.0, size=shape[:-1] + (1,)), jnp.float32)
    got = np.asarray(orca_shaping(w), np.float64)
    h = _explicit_h(w)
    wn = np.asarray(w, np.float64)
    axes = (0, 1) if wn.ndim == 2 else tuple(range(1, wn.ndim))
    ref = h - wn * np.sum(wn * h, axis=axes, keepdims=True) / np.sum(wn * wn, axis=axes, keepdims=True)
    np.testing.assert_allclose(got, ref, rtol=2e-4, atol=2e-4 * np.abs(ref).max())
    np.testing.assert_allclose(np.sum(got * wn, axis=axes), 0.0, atol=1e-3 * np.sqrt(np.sum(wn * wn)))  # tangent


def test_orca_shaping_vanishes_on_scaled_orthogonal_and_is_scale_invariant():
    rng = np.random.default_rng(2)
    q, _ = np.linalg.qr(rng.standard_normal((48, 32)))
    w = jnp.asarray(3.7 * q.T, jnp.float32)  # [32, 48], rows orthonormal times 3.7
    assert float(jnp.max(jnp.abs(orca_shaping(w)))) < 1e-4 * 3.7
    x = jnp.asarray(rng.standard_normal((32, 48)), jnp.float32)
    np.testing.assert_allclose(np.asarray(orca_shaping(5.0 * x)), 5.0 * np.asarray(orca_shaping(x)), rtol=1e-4, atol=1e-5)


def _effective_rank(w):
    s = np.linalg.svd(np.asarray(w, np.float64), compute_uv=False)
    return float(np.sum(s**2) / s[0] ** 2)


def test_orca_steps_raise_effective_rank_on_the_sphere():
    rng = np.random.default_rng(3)
    w = jnp.asarray(rng.standard_normal((32, 64)) * np.geomspace(3.0, 0.1, 64), jnp.float32)  # concentrated spectrum
    r = float(jnp.linalg.norm(w))
    before = _effective_rank(w)
    for _ in range(50):
        w = w - 0.02 * orca_shaping(w)
        w = w * r / jnp.linalg.norm(w)
    assert _effective_rank(w) > 1.5 * before


def _hyperball(orca_gamma=0.0, orca_until=0, **kw):
    return scale_with_grug_muonh(
        momentum=0.95, nesterov=True, steps=5, muon_eps=1e-8, learning_rate=0.05, coefficient_type="quintic",
        pre_norm="none", orca_gamma=orca_gamma, orca_until=orca_until, **kw,
    )  # fmt: skip


def _params():
    rng = np.random.default_rng(4)
    return {"w2": jnp.asarray(rng.standard_normal((16, 24)), jnp.float32),
            "w3": jnp.asarray(rng.standard_normal((3, 24, 16)), jnp.float32)}  # fmt: skip


def test_orca_window_then_release_is_muonh():
    params = _params()
    grads = jax.tree.map(lambda p: jnp.sin(3.0 * p), params)
    plain, orca = _hyperball(), _hyperball(orca_gamma=1.0, orca_until=2)
    s_plain, s_orca = plain.init(params), orca.init(params)
    assert isinstance(s_orca, OrcaState) and not isinstance(s_plain, OrcaState)
    for t in range(4):
        u_plain, s_plain = jax.jit(plain.update)(grads, s_plain, params)
        u_orca, s_orca = jax.jit(orca.update)(grads, s_orca, params)
        for k in params:
            a, b = np.asarray(u_plain[k]), np.asarray(u_orca[k])
            if t < 2:
                assert np.abs(a - b).max() > 1e-2, (t, k, np.abs(a - b).max())  # shaping active
            else:  # released: MuonH up to bf16 Newton-Schulz fusion differences (~5e-5)
                np.testing.assert_allclose(a, b, rtol=1e-3, atol=3e-4, err_msg=f"step {t} {k}: released")
            axes = (0, 1) if params[k].ndim == 2 else tuple(range(1, params[k].ndim))
            np.testing.assert_allclose(  # the sphere keeps its radius either way
                np.sqrt(np.sum(np.square(np.asarray(params[k]) + b), axis=axes)),
                np.sqrt(np.sum(np.square(np.asarray(params[k])), axis=axes)), rtol=1e-5)
    assert int(s_orca.count) == 4


def test_orca_step_is_task_step_plus_shaping_before_retraction():
    params = _params()
    grads = jax.tree.map(lambda p: jnp.cos(2.0 * p), params)
    muon = _grug_scale_with_muon(momentum=0.95, nesterov=True, steps=5)
    directions, _ = muon.update(grads, muon.init(params), params)
    updates, _ = _hyperball(orca_gamma=0.7, orca_until=10).update(grads, _hyperball(0.7, 10).init(params), params)
    for k, p in params.items():
        axes = (0, 1) if p.ndim == 2 else tuple(range(1, p.ndim))
        norm = lambda x: jnp.sqrt(jnp.sum(jnp.square(x), axis=axes, keepdims=True))
        d = directions[k]
        moved = p - 0.05 * (d * norm(p) / norm(d) + 0.7 * orca_shaping(p))
        ref = moved / norm(moved) * norm(p) - p
        np.testing.assert_allclose(np.asarray(updates[k]), np.asarray(ref), rtol=1e-4, atol=1e-6)


# --- the arm's knobs ------------------------------------------------------------------------------------------------


def test_direction_extras():
    from experiments.belay_loop.speedrun_arm import direction_extras

    assert direction_extras(("a=1",), env={}) == (("a=1",), "", {})
    extra, label, metrics = direction_extras(
        (), env={"MUON_PRE_NORM": "out", "MUON_COEF": "polar_express", "MUON_NORMUON": "0.95", "ORCA_GAMMA": "1"}
    )
    assert extra == ("muon_pre_norm=out", "coefficient_type=polar_express", "muon_normuon_beta2=0.95",
                     "orca_gamma=1.0", "orca_fraction=0.25")  # fmt: skip
    assert label == "-pnout-pe-nm0.95-orca1f0.25"
    assert metrics == {"muon_pre_norm_in": 0.0, "muon_pre_norm_out": 1.0, "polar_express": 1.0,
                       "normuon_beta2": 0.95, "orca_gamma": 1.0, "orca_fraction": 0.25}  # fmt: skip
    assert direction_extras((), env={"MUON_COEF": "quintic"}) == ((), "", {})
    for bad in ({"MUON_PRE_NORM": "row"}, {"MUON_COEF": "aol"}, {"MUON_NORMUON": "1"}, {"ORCA_FRAC": "0.3"},
                {"ORCA_GAMMA": "-1"}):  # fmt: skip
        with pytest.raises(ValueError):
            direction_extras((), env=bad)


def test_config_fields_reach_the_muonh_groups():
    """The optimizer config parses the overrides as the arm passes them and builds the MuonH groups with them."""
    import dataclasses

    from experiments.grug.fast_track.heuristic import MoeHeuristic
    from experiments.grug.fast_track.launch import _typed_setting

    base = MoeHeuristic().build_optimizer_config(num_train_steps=100, batch_size=8, hidden_dim=64, seq_len=32)
    settings = {"muon_pre_norm": "out", "coefficient_type": "polar_express", "muon_normuon_beta2": "0.95",
                "orca_gamma": "1.0", "orca_fraction": "0.25", "muon_sparrow": "true"}  # fmt: skip
    cfg = dataclasses.replace(base, **{k: _typed_setting(base, k, v) for k, v in settings.items()})
    assert cfg.coefficient_type == "polar_express" and cfg.muon_normuon_beta2 == 0.95 and cfg.orca_gamma == 1.0
    cfg.build(100)  # validation passes (sparrow + pre_norm no longer refused)
    with pytest.raises(ValueError, match="orca"):
        dataclasses.replace(base, orca_gamma=1.0, orca_fraction=0.0).build(100)
    for knob in ({"orca_gamma": 1.0}, {"coefficient_type": "polar_express"}):
        with pytest.raises(ValueError, match="matrix_direction"):  # OKLS has its own direction and step
            dataclasses.replace(base, matrix_direction="okls", **knob)
    for knob in ({"muon_normuon_beta2": 0.95}, {"muon_pre_norm": "out"}):  # OKLS paths (okls stack, 2026-12-07)
        dataclasses.replace(base, matrix_direction="okls", **knob).build(100)
        with pytest.raises(ValueError, match="matrix_direction"):
            dataclasses.replace(base, matrix_direction="kl_shampoo", **knob)


# --- sharded check on a 2-device CPU mesh ---------------------------------------------------------------------------


def check_sharded_matches_unsharded():
    """NorMuon + ORCA + pre-norm in the hyperball step on a 2-device explicit mesh equal the no-mesh result."""
    from jax.sharding import AxisType, Mesh, NamedSharding
    from jax.sharding import PartitionSpec as P

    mesh = Mesh(np.asarray(jax.devices()[:2]).reshape((1, 2, 1, 1)), ("replica_dcn", "data", "expert", "model"),
                axis_types=(AxisType.Explicit,) * 4)  # fmt: skip
    params = _params()
    grads = jax.tree.map(lambda p: jnp.sin(3.0 * p), params)
    tx = _hyperball(orca_gamma=1.0, orca_until=5, normuon_beta2=0.95)
    ref, _ = tx.update(grads, tx.init(params), params)
    specs = {"w2": P("data", None), "w3": P(None, "data", None)}
    with jax.set_mesh(mesh):
        put = lambda t: {k: jax.device_put(v, NamedSharding(mesh, specs[k])) for k, v in t.items()}
        sp, sg = put(params), put(grads)
        got, _ = jax.jit(tx.update)(sg, tx.init(sp), sp)
    for k in params:
        np.testing.assert_allclose(np.asarray(got[k]), np.asarray(ref[k]), rtol=2e-2, atol=2e-4, err_msg=k)
    print("sharded check ok")


def test_sharded_matches_unsharded():
    from pathlib import Path

    from levanter.testing.cpu_devices import run_on_cpu_devices

    run_on_cpu_devices(
        f"import sys; sys.path.insert(0, {str(Path(__file__).parent)!r}); "
        "import test_directions as t; t.check_sharded_matches_unsharded()",
        device_count=2,
    )
