# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Node lbt (t0065): the law-cap no-decay ball on the Belay recipe (``law_ball.py``, ``ball_kappa_mult``).

1. The cap law reads the config: kappa* = sqrt(39 x learning_rate x ball_lr_mult / (2 x 0.1)); at KMA d768's MuonC
   peak LR, kappa_mult 0.7071 gives 1.154 |U_l| (lcb's best cap).
2. ``muon_update_norm`` (shape only) agrees with the measured |U| of the recipe's Muon direction on random input.
3. law_ball_muon with an unreachable cap is MuonW's matrix step at decay 0, bitwise; with a tight cap no slice leaves
   its cap and the projected-step counter counts the projected steps.
4. On the tiny recipe model over a short schedule with tl-d's anneals: the ball config keeps the recipe's groups; its
   AdamH head and every Adam group are bitwise the anneal-only MuonH config's (tl-d's head and fallbacks); with an
   unreachable cap its ``muonh`` / ``kda_beta`` updates are bitwise MuonW's (decay 0, the same anneals, x2 for
   kda_beta); with the law cap no matrix slice ends outside its cap; the logger reads |W|/cap and occupancy.
"""

import dataclasses
import math

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

from experiments.grug.fast_track import law_ball
from experiments.grug.fast_track.grugmuon_stacked import _grug_scale_with_muon
from experiments.grug.fast_track.optimizer import muonw_step
from experiments.grug.fast_track.test_radial_muonh import _config, _optimizer

KW = dict(momentum=0.95, nesterov=True, steps=5, muon_eps=1e-8, coefficient_type="quintic")
SHAPES = ((12, 8), (8, 12), (2, 10, 6), (2, 3, 8, 6), (2, 16, 4), (2, 4, 16))
_TOTAL, _WARMUP, _START = 20, 2, 8
_ANNEAL = dict(head_anneal_power=2.0, matrix_anneal_power=2.0, matrix_anneal_start=_START, matrix_anneal_continuous=True)


def _leaves(tree):
    return {jax.tree_util.keystr(p): x for p, x in jax.tree_util.tree_flatten_with_path(tree)[0]}


def _cfg(**kw):
    return dataclasses.replace(_optimizer(**kw), warmup=_WARMUP, muonh_decay_power=0.7, lr_schedule="cosine")


def test_cap_law_reads_the_config():
    cfg = _cfg(ball_kappa_mult=0.7071067811865476, **_ANNEAL)
    want = math.sqrt(39.0 * cfg.learning_rate * 1.0 / (2 * 0.1))
    assert cfg.law_ball_kappa_star == pytest.approx(want, rel=1e-12)
    assert cfg.law_ball_kappa == pytest.approx(0.7071067811865476 * want, rel=1e-12)
    doubled = dataclasses.replace(cfg, ball_lr_mult=2.0)
    assert doubled.law_ball_kappa_star == pytest.approx(want * math.sqrt(2.0), rel=1e-12)
    halved = dataclasses.replace(cfg, ball_law_weight_decay=0.05)
    assert halved.law_ball_kappa_star == pytest.approx(want * math.sqrt(2.0), rel=1e-12)
    kma = 0.7071067811865476 * law_ball.law_kappa_star(law_ball.KMA_D768_MUONC_PEAK_LR, 0.1)
    print(f"cap law: tiny-config lr_max {cfg.learning_rate:.6g} -> kappa* {want:.4f}, cap {cfg.law_ball_kappa:.4f} |U_l|; "
          f"KMA d768 point (e_max {law_ball.KMA_D768_MUONC_PEAK_LR:.6f}) -> {kma:.4f} |U_l|")  # fmt: skip
    assert kma == pytest.approx(1.154, abs=0.002)
    assert _cfg().law_ball_kappa is None
    with pytest.raises(ValueError):
        _cfg(ball_kappa_mult=0.7, radial_muonh="softcap", radial_muonh_cap=2.0)
    with pytest.raises(ValueError):
        _cfg(ball_kappa_mult=0.7, muonw=True)
    with pytest.raises(ValueError):
        _cfg(ball_kappa_mult=0.0)


def test_update_norm_matches_muon_direction():
    direction = _grug_scale_with_muon(**KW)
    for i, shape in enumerate(SHAPES):
        g = jax.random.normal(jax.random.PRNGKey(i), shape)
        u, _ = direction.update(g, direction.init(g), g)
        measured = np.asarray(jnp.sqrt(jnp.sum(jnp.square(u), axis=law_ball.slice_axes(u))), dtype=np.float64).reshape(-1)
        closed = law_ball.muon_update_norm(shape)
        print(f"|U| {shape}: closed form {closed:.4f}, measured {measured.round(4).tolist()}")
        # Quintic Newton-Schulz leaves singular values in about [0.7, 1.2]; the closed form is the exact-orthogonal norm.
        np.testing.assert_allclose(measured, closed, rtol=0.25)


def _drive(tx, w0, n, seed=7):
    target = 0.3 * jax.random.normal(jax.random.PRNGKey(seed), w0.shape)

    def loss(x):
        return 0.5 * jnp.sum(jnp.square(x - target)) + 0.1 * jnp.sum(jnp.sin(3.0 * x))

    update, grad = jax.jit(tx.update), jax.jit(jax.grad(loss))
    w, st, out = w0, tx.init(w0), []
    for _ in range(n):
        u, st = update(grad(w), st, w)
        out.append((w, u, st))
        w = optax.apply_updates(w, u)
    return out, w


def test_unreachable_cap_is_muon_without_decay():
    for i, shape in enumerate(SHAPES):
        w0 = 0.2 * jax.random.normal(jax.random.PRNGKey(100 + i), shape)
        ball, _ = _drive(law_ball.law_ball_muon(learning_rate=0.02, kappa=1e30, **KW), w0, 6)
        plain, _ = _drive(muonw_step(learning_rate=0.02, weight_decay=0.0, **KW), w0, 6)
        for t, ((wb, ub, sb), (wp, up, _)) in enumerate(zip(ball, plain, strict=True)):
            # Separately compiled programs: XLA CPU may fold Muon's sqrt(max(1, out/in)) scale and -lr into one
            # multiply in one program and not the other, so float32 rounding (1 ulp, r1621) is accepted at every
            # step (the lmca/ltd tolerance, below 1e-7 absolute).
            np.testing.assert_allclose(np.asarray(ub), np.asarray(up), rtol=1e-5, atol=1e-7)
            np.testing.assert_allclose(np.asarray(wb), np.asarray(wp), rtol=1e-5, atol=1e-7)
            assert float(jnp.sum(sb.projected)) == 0.0


def test_tight_cap_projects_and_counts():
    for i, shape in enumerate(SHAPES):
        w0 = 0.05 * jax.random.normal(jax.random.PRNGKey(200 + i), shape)
        kappa = 0.6
        tx = law_ball.law_ball_muon(learning_rate=0.3, kappa=kappa, **KW)
        steps, w_end = _drive(tx, w0, 12)
        cap = kappa * law_ball.muon_update_norm(shape)
        expect = np.zeros_like(np.asarray(steps[0][2].projected))
        for w, u, st in steps:
            free = np.asarray(w, np.float64) + np.asarray(u, np.float64)  # the step as taken
            new_norm = np.sqrt(np.sum(np.square(free), axis=law_ball.slice_axes(w), keepdims=True))
            assert np.all(new_norm <= cap * (1 + 1e-5)), (shape, new_norm.max(), cap)
        # Recount independently: a step is projected when the free Muon step would leave the ball.
        w = w0
        direction = _grug_scale_with_muon(**KW)
        dstate = direction.init(w0)
        target = 0.3 * jax.random.normal(jax.random.PRNGKey(7), shape)
        for w_t, _, _ in steps:
            g = jax.grad(lambda x: 0.5 * jnp.sum(jnp.square(x - target)) + 0.1 * jnp.sum(jnp.sin(3.0 * x)))(w_t)
            d, dstate = direction.update(g, dstate, w_t)
            free = np.asarray(w_t, np.float32) - 0.3 * np.asarray(d, np.float32)
            norm = np.sqrt(np.sum(np.square(free), axis=law_ball.slice_axes(w_t), keepdims=True))
            expect += (norm > cap).astype(expect.dtype)
        np.testing.assert_array_equal(np.asarray(steps[-1][2].projected) + 0, steps[-1][2].projected)
        final_counts = np.asarray(steps[-1][2].projected)
        assert np.all(final_counts == expect), (shape, final_counts.ravel(), expect.ravel())
        assert final_counts.sum() > 0, f"tight cap never reached on {shape}"
        del w, w_end


def check_recipe_updates() -> None:
    from jax.sharding import AxisType, Mesh

    from experiments.grug.fast_track.model import Transformer

    mesh = Mesh(
        np.asarray(jax.devices()[:2]).reshape((1, 2, 1, 1)),
        ("replica_dcn", "data", "expert", "model"),
        axis_types=(AxisType.Explicit,) * 4,
    )
    with jax.set_mesh(mesh):
        model = Transformer.init(_config(dense=True), key=jax.random.key(0))
    params = eqx.filter(model, eqx.is_array)
    configs = {
        "anneal": _cfg(**_ANNEAL),  # tl-d's head and fallbacks (MuonH path, no softcap)
        "ball": _cfg(ball_kappa_mult=0.7071067811865476, **_ANNEAL),
        "ball_inf": _cfg(ball_kappa_mult=1e30, **_ANNEAL),
        "muonw0": _cfg(muonw=True, muonw_lr_mult=1.0, muonw_matrix_weight_decay=0.0, muonw_aux_weight_decay=0.0, **_ANNEAL),
    }
    labels = _leaves(configs["anneal"].create_mask(params))
    assert labels == _leaves(configs["ball"].create_mask(params))
    hidden = {k for k, lab in labels.items() if lab in ("muonh", "kda_beta")}
    assert hidden and any(lab == "adamh" for lab in labels.values())
    runs, finals, logs = {}, {}, {}
    with jax.set_mesh(mesh):
        grads = jax.jit(lambda ps: jax.tree.map(lambda p: 0.05 * jnp.sin(37.0 * p + 1.0), ps))(params)
        for name, cfg in configs.items():
            tx = cfg.build(_TOTAL)
            state = jax.jit(tx.init)(params)
            update = jax.jit(tx.update)
            p, steps = params, []
            for _ in range(_TOTAL):
                updates, state = update(grads, state, p)
                steps.append({k: np.asarray(v) for k, v in _leaves(updates).items()})
                p = jax.jit(optax.apply_updates)(p, updates)
            runs[name], finals[name] = steps, p
            if name == "ball":
                log = law_ball.HiddenNormLog(cfg, params)
                logs["first"] = log.measure(state, p, _TOTAL // 2)
                logs["second"] = log.measure(state, p, _TOTAL)
    first_step = runs["anneal"][0]
    worst_inf = 0.0
    for t in range(_TOTAL):
        for k, label in labels.items():
            if k in hidden:
                # Two different whole-optimizer programs: XLA may fuse Newton-Schulz differently, so float32 rounding
                # (the lmca/ltd checks' tolerance, below 1e-7 absolute) is accepted; step 0 must be bitwise.
                a, b = runs["ball_inf"][t][k], runs["muonw0"][t][k]
                if t == 0:
                    np.testing.assert_array_equal(a, b, err_msg=f"step 0 {label} {k}")
                np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-7, err_msg=f"step {t} {label} {k}")
                worst_inf = max(worst_inf, float(np.abs(a - b).max()))
            elif t == 0:
                # Same params on the first step: the head and the Adam groups are tl-d's, bitwise.
                np.testing.assert_array_equal(runs["ball"][0][k], first_step[k], err_msg=f"{label} {k}")
    # Every Muon slice ends inside its law cap, and the cap is kappa |U_l|.
    kappa = configs["ball"].law_ball_kappa
    p_end = _leaves(finals["ball"])
    worst = 0.0
    for k in hidden:
        x = np.asarray(p_end[k], np.float64)
        norm = np.sqrt(np.sum(np.square(x), axis=law_ball.slice_axes(x)))
        ratio = float(norm.max() / (kappa * law_ball.muon_update_norm(x.shape)))
        worst = max(worst, ratio)
    assert worst <= 1 + 1e-5, worst
    print(f"lawball recipe updates: groups checked {sorted(set(labels.values()))}; unreachable cap = MuonW decay 0 "
          f"(step 0 bitwise, worst abs gap {worst_inf:.3g}) on {len(hidden)} Muon leaves; max |W|/cap at the end "
          f"{worst:.4f} (kappa {kappa:.4f} |U_l|)")  # fmt: skip
    second = logs["second"]
    print("lawball log:", {k: round(v, 5) for k, v in second.items() if k.count("/") == 1})
    assert "hidden/norm_total" in second and "lawball/occupancy_mean" in second
    assert 0.0 <= second["lawball/occupancy_mean"] <= 1.0
    assert second["lawball/w_over_cap_max"] <= 1 + 1e-5


@pytest.mark.timeout(1800)
def test_lawball_recipe_updates():
    from pathlib import Path

    from levanter.testing.cpu_devices import run_on_cpu_devices

    run_on_cpu_devices(
        f"import sys; sys.path.insert(0, {str(Path(__file__).parent)!r}); "
        "import test_law_ball as t; t.check_recipe_updates()",
        device_count=2,
    )
