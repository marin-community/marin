# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""ELR-shape ruling (2026-11-24/25): ``matrix_elr_shape`` replaces the Muon matrices' angular-step path by
peak * g(u) after the recipe's warmup, with peak, warmup and step count unchanged; the head keeps its path unless
``head_elr_shape``. Schedule rule, validation, arm constants, and the real optimizer update on the toy dense model."""

import dataclasses
import math

import numpy as np
import pytest

from experiments.belay_loop import speedrun_arm
from experiments.grug.fast_track import optimizer as opt

F32_TOL = 8 * float(np.finfo(np.float32).eps)
"""Value tolerance relative to float32 (q0279): schedules run in float32, so |value - want| <= F32_TOL * peak."""

_NONSI_TLD = dict(radial_muonh="nonsi", head_anneal_power=2.0, matrix_anneal_power=2.0, matrix_anneal_continuous=True)


def _ladder_like(steps: int, **settings):
    from experiments.grug.fast_track.test_radial_muonh import _optimizer

    # the recipe's schedule settings go in with the shape (d2z's validation needs muonh_decay_power at construction)
    recipe = dict(warmup=0.01, min_lr_ratio=0.05, muonh_decay_power=0.7)
    return _optimizer(**_NONSI_TLD, matrix_anneal_start=speedrun_arm.tld_start(steps), **{**recipe, **settings})


def test_arm_constants_match_optimizer():
    assert speedrun_arm.ELR_SHAPE_NAMES == opt.ELR_ALL_SHAPES
    assert (speedrun_arm.HOLD1T_U0, speedrun_arm.HOLD1T_K) == (opt.HOLD1T_U0, opt.HOLD1T_K)
    assert speedrun_arm.AIR_TAU == opt.AIR_TAU
    assert speedrun_arm.AIR8_TAU == opt.AIR8_TAU
    assert (speedrun_arm.PWL_U_B, speedrun_arm.PWL_V_B) == (opt.PWL_U_B, opt.PWL_V_B)


@pytest.mark.parametrize("shape", opt.ELR_SHAPES)
def test_schedule_rule(shape):
    peak, warm, total = 0.02, 100, 10_000
    sched = opt.elr_shape_schedule(shape, peak, warm, total)
    assert math.isclose(float(sched(0)), 0.0, abs_tol=1e-12)
    assert math.isclose(float(sched(50)), peak * 0.5, rel_tol=1e-6)
    assert math.isclose(float(sched(warm)), peak, rel_tol=1e-6)  # the peak is unchanged
    terminal = peak / (1 + opt.HOLD1T_K) if shape == "hold1t" else 0.0  # hold1t ends at 0.05 x peak (j12158)
    assert abs(float(sched(total)) - terminal) <= F32_TOL * peak  # float32: AIR's end rounds to 5.1e-9 = 2.5e-7 peak
    vals = np.asarray(sched(np.arange(warm, total + 1)))
    assert np.all(np.diff(vals) <= 1e-8)  # monotone decay after warmup
    u = 0.25
    t = warm + u * (total - warm)
    want = {"msqrt": 1 - u**0.5, "pow0.4": 1 - u**0.4, "wsd0.2": 1.0, "wsd0.5": 1.0}.get(shape)
    if want is not None:
        assert math.isclose(float(sched(t)), peak * want, rel_tol=1e-5)
    if shape.startswith("wsd"):
        r = float(shape.removeprefix("wsd"))
        t = warm + (1 - r / 2) * (total - warm)  # halfway down the tail: 0.5**1.5
        assert math.isclose(float(sched(t)), peak * 0.5**1.5, rel_tol=1e-4)
        t = warm + (1 - r) * (total - warm) - 1  # still holding
        assert math.isclose(float(sched(t)), peak, rel_tol=1e-6)
    m = speedrun_arm.elr_shape_metrics(shape, False, total)
    g_mid = float(sched(total // 2)) / peak
    assert math.isclose(m["elr_matrix_factor_mid"], g_mid, rel_tol=1e-4, abs_tol=1e-6)
    assert m["elr_shape_applied"] == 1.0 and m["elr_matrix_factor_final"] < 1e-3 + terminal / peak


def test_hold1t_rule():
    """Node elrw hold1t: the peak held to u0 = 0.7937, then peak / (1 + 19 x), x = (u - u0) / (1 - u0), ending at
    0.05 x peak; continuous at u0, convex in the tail; the arm's pure-Python path matches the optimizer's."""
    peak, steps = 0.02, 3030
    warm = 30
    sched = opt.elr_shape_schedule("hold1t", peak, warm, steps)
    u = lambda t: (t - warm) / (steps - warm)  # noqa: E731
    vals = np.asarray(sched(np.arange(steps + 1)), dtype=np.float64)
    for t in range(warm, steps + 1):
        x = min(max((u(t) - opt.HOLD1T_U0) / (1 - opt.HOLD1T_U0), 0.0), 1.0)
        assert math.isclose(vals[t], peak / (1 + 19 * x), rel_tol=1e-5), t
    assert np.all(np.diff(vals[warm:]) <= 1e-9)
    tail = vals[int(warm + 0.8 * (steps - warm)):]
    assert np.all(np.diff(tail, 2) >= -1e-9)  # convex (inverse time)
    assert float(np.max(-np.diff(vals[warm:]))) < 0.05 * peak  # no jump at u0
    m = speedrun_arm.elr_shape_metrics("hold1t", "g", steps)
    assert math.isclose(m["elr_matrix_mean_factor"], float(np.mean(vals[:steps])) / peak, rel_tol=1e-4)
    assert math.isclose(m["elr_matrix_factor_final"], vals[steps - 1] / peak, rel_tol=1e-4)
    assert m["elr_head_power"] == 1.0 and math.isclose(m["elr_head_mean_factor"], m["elr_matrix_mean_factor"])


def test_d2z_rule():
    """Node elrw d2z: tl-d's own path rebuilt on the recipe's power-0.7 decay with floor 0: before tld_start the matrix
    step is the zero-floor base s0, from it s0 * (s0 / s0(start)); the head (ELR_HEAD=1) is peak * s0**2; it ends at 0;
    learning_rate (the radius rate) and adam_lr stay the recipe's; the arm's pure-Python path matches."""
    for steps in (3030, 10767):
        ctrl = _ladder_like(steps)
        d2z = _ladder_like(steps, matrix_elr_shape="d2z", head_elr_shape=True)
        c, d = ctrl.annealed_schedules(steps), d2z.annealed_schedules(steps)
        peak, start = d2z.learning_rate, speedrun_arm.tld_start(steps)
        warm = opt._convert_frac_or_steps(d2z.warmup, steps)  # the code's own warmup call
        base0 = opt._power_decay_schedule(peak, 0.0, warm, steps, 0.7)
        s_start = float(base0(start)) / peak
        ts = np.arange(steps)
        angle, head = np.asarray(d["angle_lr"](ts), np.float64), np.asarray(d["head_lr"](ts), np.float64)
        for t in (0, 10, warm, 500, start - 1, start, start + 100, steps - 2, steps - 1):
            s0 = float(base0(t)) / peak
            want = peak * s0 * (1.0 if t < start else s0 / s_start)
            assert math.isclose(angle[t], want, rel_tol=1e-5, abs_tol=1e-12), (steps, t)
            assert math.isclose(head[t], peak * s0 * s0, rel_tol=1e-5, abs_tol=1e-12), (steps, t)
        assert float(d["angle_lr"](steps)) < 1e-12 and float(d["head_lr"](steps)) < 1e-12  # decay to zero
        assert np.all(np.diff(angle[warm:]) <= 1e-9) and np.all(np.diff(head[warm:]) <= 1e-9)
        ctrl_angle = np.asarray(c["angle_lr"](ts), np.float64)
        assert np.all(angle[warm:] <= ctrl_angle[warm:] + 1e-8)  # never above the recipe (lower floor)
        assert d2z.muonh_schedule(steps) is not None
        for t in (0, 100, start + 5, steps - 1):  # the radius rate and the fallbacks are the recipe's
            assert float(d2z.muonh_schedule(steps)(t)) == float(ctrl.muonh_schedule(steps)(t))
        m = speedrun_arm.elr_shape_metrics("d2z", "1", steps)
        assert math.isclose(m["elr_matrix_mean_factor"], float(np.mean(angle)) / peak, rel_tol=1e-3)
        assert math.isclose(m["elr_head_mean_factor"], float(np.mean(head)) / peak, rel_tol=1e-3)
    from experiments.grug.fast_track.test_radial_muonh import _optimizer

    with pytest.raises(ValueError):  # d2z's head is tl-d's power on s0, not head_elr_power
        _optimizer(**_NONSI_TLD, matrix_anneal_start=2405, muonh_decay_power=0.7, matrix_elr_shape="d2z",
                   head_elr_shape=True, head_elr_power=1.0)  # fmt: skip
    with pytest.raises(ValueError):  # d2z needs tl-d's start
        _optimizer(**_NONSI_TLD, muonh_decay_power=0.7, matrix_elr_shape="d2z", head_elr_shape=True)


@pytest.mark.parametrize("shape", ("msqrt", "pow0.4", "air8", "pwl"))
def test_elrs_shape_peak_terminal_monotone_continuous(shape):
    """Node elrs: each shape starts at the peak at T_w, ends at 0, never rises after T_w, and joins the warmup
    without a jump (the step from T_w - 1 to T_w is the warmup's own increment, peak / T_w)."""
    for warm, total in ((30, 3030), (108, 10767)):
        peak = 0.02
        sched = opt.elr_shape_schedule(shape, peak, warm, total)
        vals = np.asarray(sched(np.arange(0, total + 1)), dtype=np.float64)
        assert math.isclose(vals[warm], peak, rel_tol=1e-6)
        assert vals[total] <= F32_TOL * peak and vals[total - 1] > 0.0
        assert np.all(np.diff(vals[: warm + 1]) > 0)  # warmup rises
        assert np.all(np.diff(vals[warm:]) <= 1e-9)  # decay never rises
        assert abs(vals[warm] - vals[warm - 1]) <= peak / warm * (1 + 1e-5)  # continuous at T_w
        # the largest post-warmup one-step drop stays a small fraction of the peak (no hidden jump)
        assert float(np.max(-np.diff(vals[warm:]))) < 0.2 * peak
    u = np.linspace(0.0, 1.0, 200_001)
    mean = float(np.mean(np.asarray(opt.elr_shape_value(shape, u))))
    pwl_mean = 0.5 * (1 + opt.PWL_V_B) * opt.PWL_U_B + 0.5 * opt.PWL_V_B * (1 - opt.PWL_U_B)
    assert math.isclose(mean, {"msqrt": 1 / 3, "pow0.4": 1 - 1 / 1.4, "air8": 0.25, "pwl": pwl_mean}[shape], abs_tol=2e-3)
    if shape == "pwl":  # Hunyuan Fig. 12's point (0.318, 0.008/0.030), continuous there, linear on both sides
        for x, want in ((0.0, 1.0), (opt.PWL_U_B, opt.PWL_V_B), (1.0, 0.0), (opt.PWL_U_B / 2, (1 + opt.PWL_V_B) / 2),
                        ((1 + opt.PWL_U_B) / 2, opt.PWL_V_B / 2)):  # fmt: skip
            assert math.isclose(float(opt.elr_shape_value("pwl", x)), want, rel_tol=1e-5, abs_tol=1e-6), x
        assert math.isclose(pwl_mean, 0.2925, abs_tol=5e-4)
    if shape == "air8":
        g = lambda x: ((1 + 8 * x) ** -0.5 - 1 / 3) / (2 / 3)  # noqa: E731  AIR, alpha = K/8, terminal 0
        for x in (0.0, 0.1, 0.5, 0.9, 1.0):
            assert math.isclose(float(opt.elr_shape_value("air8", x)), g(x), rel_tol=1e-5, abs_tol=1e-7)


@pytest.mark.parametrize("shape", ("msqrt", "pow0.4", "air8", "pwl"))
def test_elrs_head_on_shape(shape):
    """ELR_HEAD=g (head_elr_power=1): the head's step is the shape itself, so head_lr == angle_lr at every step;
    ELR_HEAD=1 keeps tl-d's power on the shape (g**2)."""
    steps = 3030
    on_g = _ladder_like(steps, matrix_elr_shape=shape, head_elr_shape=True, head_elr_power=1.0)
    on_2 = _ladder_like(steps, matrix_elr_shape=shape, head_elr_shape=True)
    sg, s2 = on_g.annealed_schedules(steps), on_2.annealed_schedules(steps)
    peak = on_g.learning_rate
    for t in (0, 10, 30, 31, 500, 1515, 2405, 2900, 3029):
        a = float(sg["angle_lr"](t))
        assert float(sg["head_lr"](t)) == a
        assert math.isclose(float(s2["head_lr"](t)), peak * (a / peak) ** 2, rel_tol=1e-5, abs_tol=1e-12)
        assert float(s2["angle_lr"](t)) == a
    m = speedrun_arm.elr_shape_metrics(shape, "g", steps)
    assert m["elr_head_power"] == 1.0 and math.isclose(m["elr_head_mean_factor"], m["elr_matrix_mean_factor"])
    from experiments.grug.fast_track.test_radial_muonh import _optimizer

    with pytest.raises(ValueError):
        _optimizer(**_NONSI_TLD, matrix_elr_shape=shape, head_elr_power=1.0)  # needs head_elr_shape


def test_elrs_read_labels_and_control_path():
    """The read's index labels are what the ladder writes for each cell, and its control path is the optimizer's."""
    from experiments.belay_loop import elrs_read

    steps = speedrun_arm.BASELINE_STEPS
    ctrl, extra = speedrun_arm.ladder_label("nonsi-tld", 1.0, 0.1, 0.1, steps, r0_mult=elrs_read.R0)
    assert elrs_read.CELLS["control_tld"] == ctrl and f"matrix_anneal_start={speedrun_arm.tld_start(steps)}" in extra
    assert elrs_read.CELLS["msqrt-hg"] == ctrl + "-emsqrthg" and elrs_read.CELLS["pwl-hg"] == ctrl + "-epwlhg"
    assert set(elrs_read.CELLS) == {"control_tld", "control_bar", "msqrt-hg", "pow0.4-hg", "air8-hg", "pwl-hg"}
    bar, bar_extra = speedrun_arm.ladder_label("muonc-tld", 1.0, 0.2, 0.05, steps, mc_init_mult=elrs_read.R0)
    assert elrs_read.CELLS["control_bar"] == bar and any("muonw_init_mult" in x for x in bar_extra), bar_extra
    cfg = _ladder_like(steps)
    sched = cfg.annealed_schedules(steps)
    od = {k: getattr(cfg, k) for k in ("warmup", "min_lr_ratio", "muonh_decay_power", "matrix_anneal_start",
                                       "matrix_anneal_power", "head_anneal_power")}  # fmt: skip
    paths = elrs_read.control_paths(od, steps)
    for t in (0, 15, 30, 31, 1000, 2404, 2405, 2600, 3029):
        assert math.isclose(paths["matrix"][t], float(sched["angle_lr"](t)) / cfg.learning_rate, rel_tol=1e-4, abs_tol=1e-6)
        assert math.isclose(paths["head"][t], float(sched["head_lr"](t)) / cfg.learning_rate, rel_tol=1e-4, abs_tol=1e-6)


def test_air_matches_control_mean():
    """AIR_TAU is set so AIR's mean angular step equals nonsi + tl-d's at d512 (and at every rung, within 1%)."""
    for steps in (10767, 30389, 39210, 20023, 3030):
        ctrl = _ladder_like(steps).annealed_schedules(steps)["angle_lr"]
        air = _ladder_like(steps, matrix_elr_shape="air").annealed_schedules(steps)["angle_lr"]
        ts = np.arange(steps)
        c, a = float(np.mean(np.asarray(ctrl(ts)))), float(np.mean(np.asarray(air(ts))))
        assert abs(a / c - 1) < 0.01, (steps, a, c)


def test_validation_and_off_identity():
    from experiments.grug.fast_track.test_radial_muonh import _optimizer

    with pytest.raises(ValueError):
        _optimizer(**_NONSI_TLD, matrix_elr_shape="linear")
    with pytest.raises(ValueError):
        _optimizer(**_NONSI_TLD, head_elr_shape=True)
    steps = 10767
    off, on = _ladder_like(steps).annealed_schedules(steps), _ladder_like(steps, matrix_elr_shape="msqrt")
    on_s = on.annealed_schedules(steps)
    head_h = _ladder_like(steps, matrix_elr_shape="msqrt", head_elr_shape=True).annealed_schedules(steps)
    base = _ladder_like(steps).muonh_schedule(steps)
    peak = on.learning_rate
    s_start = float(base(speedrun_arm.tld_start(steps))) / peak
    for t in (0, 50, 108, 2000, 8545, 9000, 10766):
        s = float(base(t)) / peak
        factor = 1.0 if t < speedrun_arm.tld_start(steps) else s / s_start
        # Off: tl-d's rule exactly as test_tld_anneal states it.
        assert math.isclose(float(off["angle_lr"](t)), float(base(t)) * factor, rel_tol=1e-6, abs_tol=F32_TOL * peak)
        assert math.isclose(float(off["head_lr"](t)), peak * s * s, rel_tol=1e-6, abs_tol=F32_TOL * peak)
        # On: the head is unchanged; the matrices follow the shape; head_elr_shape puts the head on g**2.
        assert float(on_s["head_lr"](t)) == float(off["head_lr"](t))
        warm = opt._convert_frac_or_steps(on.warmup, steps)  # the code's own call (levanter int(1%) = 107, not 108)
        g = float(opt.elr_shape_schedule("msqrt", peak, warm, steps)(t))
        assert math.isclose(float(on_s["angle_lr"](t)), g, rel_tol=1e-6, abs_tol=F32_TOL * peak)
        assert math.isclose(float(head_h["head_lr"](t)), peak * (g / peak) ** 2, rel_tol=1e-5, abs_tol=F32_TOL * peak)


def check_shape_updates() -> None:
    """The real optimizer on the toy dense model (two CPU devices): injected angle_lr follows the shape, the head LR,
    MuonH LR and Adam LR are tl-d's, and the matrix updates are annealed by the shape's factor."""
    import equinox as eqx
    import jax
    import jax.numpy as jnp
    from jax.sharding import AxisType, Mesh

    from experiments.grug.fast_track.model import Transformer
    from experiments.grug.fast_track.test_radial_muonh import _config
    from experiments.grug.fast_track.test_tld_anneal import _leaves

    total, start = 20, 12
    mesh = Mesh(np.asarray(jax.devices()[:2]).reshape((1, 2, 1, 1)), ("replica_dcn", "data", "expert", "model"),
                axis_types=(AxisType.Explicit,) * 4)  # fmt: skip
    with jax.set_mesh(mesh):
        model = Transformer.init(_config(dense=True), key=jax.random.key(0))
    params = eqx.filter(model, eqx.is_array)
    from experiments.grug.fast_track.test_radial_muonh import _optimizer

    base = dataclasses.replace(_optimizer(**_NONSI_TLD, matrix_anneal_start=start), warmup=2)
    shaped = dataclasses.replace(base, matrix_elr_shape="msqrt")
    runs = {}
    with jax.set_mesh(mesh):
        grads = jax.jit(lambda ps: jax.tree.map(lambda p: 0.01 * jnp.sin(37.0 * p + 1.0), ps))(params)
        for name, cfg in (("tld", base), ("msqrt", shaped)):
            tx = cfg.build(total)
            state = jax.jit(tx.init)(params)
            update = jax.jit(tx.update)
            steps = []
            for _ in range(total):
                updates, state = update(grads, state, params)
                steps.append(({k: float(v) for k, v in state.hyperparams.items()}, _leaves(updates)))
            runs[name] = steps
    labels = _leaves(base.create_mask(params))
    want = opt.elr_shape_schedule("msqrt", base.learning_rate, 2, total)
    changed = set()
    for t in range(total):
        (h0, u0), (h1, u1) = runs["tld"][t], runs["msqrt"][t]
        assert h1["head_lr"] == h0["head_lr"] and h1["learning_rate"] == h0["learning_rate"]
        assert h1["adam_lr"] == h0["adam_lr"]
        np.testing.assert_allclose(h1["angle_lr"], float(want(t)), rtol=1e-6, atol=F32_TOL * base.learning_rate)
        for k, label in labels.items():
            if label == "adamh" or label.startswith("adam"):
                np.testing.assert_allclose(np.asarray(u1[k]), np.asarray(u0[k]), rtol=1e-6, atol=1e-7)
            elif label == "muonh" and np.any(np.asarray(u0[k])) and h0["angle_lr"] > 0:
                ratio = np.linalg.norm(np.asarray(u1[k])) / np.linalg.norm(np.asarray(u0[k]))
                expect = h1["angle_lr"] / h0["angle_lr"]
                assert 0.5 * expect - 1e-6 < ratio < 1.5 * expect + 1e-6, (t, k, ratio, expect)
                if abs(expect - 1) > 1e-3:
                    changed.add(t)
    assert changed, "the shape never changed a matrix step"
    print("msqrt shape: matrix steps changed at", sorted(changed))


@pytest.mark.timeout(1800)
def test_shape_updates():
    from pathlib import Path

    from levanter.testing.cpu_devices import run_on_cpu_devices

    run_on_cpu_devices(
        f"import sys; sys.path.insert(0, {str(Path(__file__).parent)!r}); "
        "import test_elr_shape as t; t.check_shape_updates()",
        device_count=2,
    )


@pytest.mark.parametrize("shape", ("fa1.3", "ld3.4"))
def test_matched_area_shapes(shape):
    """j12241: (1 - u**a)**b at the recipe path's area, peak at T_w, terminal 0, monotone, continuous at T_w."""
    assert speedrun_arm.MATCHED_AREA_SHAPES == opt.MATCHED_AREA_SHAPES
    a, b = opt.MATCHED_AREA_SHAPES[shape]
    for warm, total in ((30, 3030), (107, 10767)):
        peak = 0.02
        sched = opt.elr_shape_schedule(shape, peak, warm, total)
        vals = np.asarray(sched(np.arange(0, total + 1)), dtype=np.float64)
        assert math.isclose(vals[warm], peak, rel_tol=1e-6)
        assert vals[total] <= F32_TOL * peak
        assert np.all(np.diff(vals[warm:]) <= 1e-9)
        assert abs(vals[warm] - vals[warm - 1]) <= peak / warm * (1 + 1e-5)
    u = np.linspace(0.0, 1.0, 400_001)
    g = np.asarray(opt.elr_shape_value(shape, u), dtype=np.float64)
    assert np.allclose(g, (1 - u**a) ** b, atol=1e-6)
    want = 1 / 2.3 if shape == "fa1.3" else math.sqrt(math.pi) / 2 * math.gamma(4.4) / math.gamma(4.9)
    assert math.isclose(float(np.mean(g)), want, abs_tol=1e-3)
    assert abs(float(np.mean(g)) - 0.4348) < 2e-3  # matched to the recipe path's area (0.434 with tl-d)
    m = speedrun_arm.elr_shape_metrics(shape, "g", 3030)
    assert m["elr_shape_applied"] == 1.0
    assert math.isclose(m["elr_matrix_factor_mid"], float(opt.elr_shape_value(shape, (1515 - 30) / 3000)), rel_tol=1e-3)



@pytest.mark.parametrize("shape", ("flat0.03", "flat0.3"))
def test_flat_shapes(shape):
    """j12414: area-matched flat shapes. Peak at T_w, terminal 0, monotone non-increasing, mean step = the recipe's
    0.43357 of peak, mean squared step below the recipe's 0.258, continuous at u1 and u2, metrics mirror the optimizer."""
    assert speedrun_arm.FLAT_SHAPES == opt.FLAT_SHAPES
    assert (speedrun_arm.FLAT_AREA, speedrun_arm.FLAT_U2, speedrun_arm.FLAT_Q) == (opt.FLAT_AREA, opt.FLAT_U2, opt.FLAT_Q)
    u1 = opt.FLAT_SHAPES[shape]
    c = opt.flat_level(u1)
    for warm, total in ((30, 3030), (107, 10767)):
        peak = 0.02
        sched = opt.elr_shape_schedule(shape, peak, warm, total)
        vals = np.asarray(sched(np.arange(0, total + 1)), dtype=np.float64)
        assert math.isclose(vals[warm], peak, rel_tol=1e-6)
        assert vals[total] <= F32_TOL * peak
        assert np.all(np.diff(vals[warm:]) <= 1e-9)
    u = np.linspace(0.0, 1.0, 400_001)
    g = np.asarray(opt.elr_shape_value(shape, u), dtype=np.float64)
    assert math.isclose(float(np.mean(g)), opt.FLAT_AREA, abs_tol=2e-4)
    assert float(np.mean(g**2)) < 0.25
    want_sq = {"flat0.03": 0.2138, "flat0.3": 0.2404}[shape]
    assert math.isclose(float(np.mean(g**2)), want_sq, abs_tol=5e-4)
    for knot in (u1, opt.FLAT_U2):
        left = float(opt.elr_shape_value(shape, np.float32(knot - 1e-6)))
        right = float(opt.elr_shape_value(shape, np.float32(knot + 1e-6)))
        assert math.isclose(left, c, abs_tol=1e-4) and math.isclose(right, c, abs_tol=1e-4)
    for steps in (3030, 10767):
        m = speedrun_arm.elr_shape_metrics(shape, "0", steps)
        assert m["elr_shape_applied"] == 1.0
        warm = int(0.01 * steps)
        mid = (steps // 2 - warm) / (steps - warm)
        assert math.isclose(m["elr_matrix_factor_mid"], float(opt.elr_shape_value(shape, mid)), rel_tol=1e-3)
