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

_NONSI_TLD = dict(radial_muonh="nonsi", head_anneal_power=2.0, matrix_anneal_power=2.0, matrix_anneal_continuous=True)


def _ladder_like(steps: int, **settings):
    from experiments.grug.fast_track.test_radial_muonh import _optimizer

    base = _optimizer(**_NONSI_TLD, matrix_anneal_start=speedrun_arm.tld_start(steps), **settings)
    return dataclasses.replace(base, warmup=0.01, min_lr_ratio=0.05, muonh_decay_power=0.7)


def test_arm_constants_match_optimizer():
    assert speedrun_arm.ELR_SHAPE_NAMES == opt.ELR_SHAPES
    assert speedrun_arm.AIR_TAU == opt.AIR_TAU


@pytest.mark.parametrize("shape", opt.ELR_SHAPES)
def test_schedule_rule(shape):
    peak, warm, total = 0.02, 100, 10_000
    sched = opt.elr_shape_schedule(shape, peak, warm, total)
    assert math.isclose(float(sched(0)), 0.0, abs_tol=1e-12)
    assert math.isclose(float(sched(50)), peak * 0.5, rel_tol=1e-6)
    assert math.isclose(float(sched(warm)), peak, rel_tol=1e-6)  # the peak is unchanged
    assert abs(float(sched(total))) < 1e-9  # terminal 0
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
    assert m["elr_shape_applied"] == 1.0 and m["elr_matrix_factor_final"] < 1e-3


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
        assert math.isclose(float(off["angle_lr"](t)), float(base(t)) * factor, rel_tol=1e-6, abs_tol=1e-12)
        assert math.isclose(float(off["head_lr"](t)), peak * s * s, rel_tol=1e-6, abs_tol=1e-12)
        # On: the head is unchanged; the matrices follow the shape; head_elr_shape puts the head on g**2.
        assert float(on_s["head_lr"](t)) == float(off["head_lr"](t))
        g = float(opt.elr_shape_schedule("msqrt", peak, 108, steps)(t))
        assert math.isclose(float(on_s["angle_lr"](t)), g, rel_tol=1e-6, abs_tol=1e-12)
        assert math.isclose(float(head_h["head_lr"](t)), peak * (g / peak) ** 2, rel_tol=1e-5, abs_tol=1e-12)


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
        np.testing.assert_allclose(h1["angle_lr"], float(want(t)), rtol=1e-6, atol=1e-12)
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
