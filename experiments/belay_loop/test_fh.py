# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Node fh: area-matched front-heavy angle path on the nonsi-tld carrier at the d512 ladder rung.

The Muon matrices' angle base holds the peak for post-warmup progress u <= u_h, then decays as
floor + (peak - floor)(1 - x**q), x = (u - u_h) / (1 - u_h); tl-d's continuous s^2 anneal from round(0.7937 N) acts
on it as before. q is solved so the annealed angle's area equals the recipe control's (0.43357 of peak). The head
(tl-d's rule on the recipe base), the log-radius rate and the Adam groups keep the recipe's schedule; off is the
recipe bitwise. Checks: the area match, the hold, the arm mirror, off identity, validation, labels and extras, the
real ladder config (when the caches are readable), the real optimizer update on the toy model, and the read."""

import dataclasses
import math

import numpy as np
import pytest

from experiments.belay_loop import speedrun_arm as sa
from experiments.grug.fast_track import optimizer as opt

F32_TOL = 8 * float(np.finfo(np.float32).eps)
STEPS = 10767  # the d512 rung
R0 = 2.8284271247461903
HOLDS = (0.05, 0.1, 0.2)
_NONSI_TLD = dict(radial_muonh="nonsi", head_anneal_power=2.0, matrix_anneal_power=2.0, matrix_anneal_continuous=True)


def _cfg(fh: float | None, steps: int = STEPS, **extra):
    from experiments.grug.fast_track.test_radial_muonh import _optimizer

    settings = dict(warmup=sa.RECIPE_WARMUP, min_lr_ratio=sa.RECIPE_FLOOR, muonh_decay_power=sa.RECIPE_DECAY_POWER)
    if fh is not None:
        settings.update(elr_hold=fh, elr_hold_power=sa.fh_power(fh, steps))
    return _optimizer(**_NONSI_TLD, matrix_anneal_start=sa.tld_start(steps), **{**settings, **extra})


def _paths(cfg, steps):
    sched = cfg.annealed_schedules(steps)
    peak = cfg.learning_rate
    ts = np.arange(steps)
    angle = np.asarray(sched["angle_lr"](ts), np.float64) / peak
    head = np.asarray(sched["head_lr"](ts), np.float64) / peak
    radius = np.asarray(cfg.muonh_schedule(steps)(ts), np.float64) / peak
    return angle, head, radius


@pytest.mark.parametrize("fh", HOLDS)
@pytest.mark.parametrize("steps", (3030, STEPS))
def test_area_matches_the_recipe(fh, steps):
    """The optimizer's own annealed angle (float32, every update) has the control's post-warmup area to 1e-4, and at
    the d512 rung that area is the recipe's 0.43357 to 1e-4; peak, warmup and the floor-side end are unchanged."""
    warm = int(sa.RECIPE_WARMUP * steps)
    a_fh, h_fh, r_fh = _paths(_cfg(fh, steps), steps)
    a_c, h_c, r_c = _paths(_cfg(None, steps), steps)
    area_fh, area_c = float(a_fh[warm:].mean()), float(a_c[warm:].mean())
    assert abs(area_fh - area_c) < 1e-4, (area_fh, area_c)
    if steps == STEPS:
        assert abs(area_c - sa.FH_AREA) < 1e-4 and abs(area_fh - sa.FH_AREA) < 1e-4
    np.testing.assert_array_equal(a_fh[:warm], a_c[:warm])  # same warmup
    np.testing.assert_array_equal(h_fh, h_c)  # the head stays on tl-d (recipe base)
    np.testing.assert_array_equal(r_fh, r_c)  # the log-radius rate is the recipe's
    hold_end = warm + int(fh * (steps - warm))
    assert np.all(np.abs(a_fh[warm : hold_end + 1] - 1.0) <= F32_TOL)  # the peak is held to u_h
    assert a_fh[hold_end + 2] < 1.0
    assert float(a_fh.max()) <= 1.0 + F32_TOL
    assert np.all(np.diff(a_fh[warm:]) <= F32_TOL)  # monotone after warmup
    # front-heavy: the cumulative angle leads the control's until the end, where they meet (area matched). tl-d's
    # continuous anneal divides by the base at its start, which is lower on fh, so fh's last few hundred updates sit
    # slightly above the control's and the lead dips just below zero there (fh0.2 at d512: -1.05 of ~4620 peak-steps).
    cum_fh, cum_c = np.cumsum(a_fh), np.cumsum(a_c)
    assert np.all(cum_fh[warm:] >= cum_c[warm:] - 2.0)
    assert cum_fh[steps // 2] - cum_c[steps // 2] > 0.01 * steps * fh
    assert a_fh[sa.tld_start(steps)] < a_c[sa.tld_start(steps)]  # it pays for the front with a lower middle
    q = sa.fh_power(fh, steps)
    assert 0.05 < q < sa.RECIPE_DECAY_POWER  # faster than the recipe's power-0.7 decay


def test_power_values():
    """The solved exponents at the d512 rung (the arms' elr_hold_power), recorded for the read."""
    qs = {fh: sa.fh_power(fh, STEPS) for fh in HOLDS}
    assert qs[0.05] > qs[0.1] > qs[0.2]
    for fh, q in qs.items():
        print(f"fh{fh:g}: q = {q:.6f}")


@pytest.mark.parametrize("fh", (None, *HOLDS))
@pytest.mark.parametrize("steps", (3030, STEPS))
def test_schedules_match_the_arm_mirror(fh, steps):
    angle, head, radius = _paths(_cfg(fh, steps), steps)
    pair = None if fh is None else (fh, sa.fh_power(fh, steps))
    p = sa.elr_knob_paths({}, steps, pair)
    np.testing.assert_allclose(angle, p["angle"], rtol=1e-5, atol=F32_TOL)
    np.testing.assert_allclose(head, p["head"], rtol=1e-5, atol=F32_TOL)
    np.testing.assert_allclose(radius, p["radius"], rtol=1e-5, atol=F32_TOL)
    m = sa.elr_knob_metrics({}, steps, fh)
    assert math.isclose(m["elr_matrix_mean_factor"], float(angle.mean()), rel_tol=1e-4)
    assert m["elr_fh_applied"] == float(fh is not None) and m["elr_knob_applied"] == 0.0
    if fh is not None:
        assert m["elr_fh_hold"] == fh and m["elr_fh_power"] == sa.fh_power(fh, steps)


def test_off_is_the_recipe():
    """fh off: the angle schedule is tl-d's power_anneal_schedule on the recipe's muonh_schedule, bitwise."""
    off = _cfg(None)
    assert off.elr_hold is None and off.elr_hold_power is None
    sched = off.annealed_schedules(STEPS)
    base = off.muonh_schedule(STEPS)
    want = opt.power_anneal_schedule(base, off.learning_rate, 2.0, sa.tld_start(STEPS), True)
    ts = np.arange(STEPS + 1)
    np.testing.assert_array_equal(np.asarray(sched["angle_lr"](ts)), np.asarray(want(ts)))
    np.testing.assert_array_equal(np.asarray(sched["head_lr"](ts)),
                                  np.asarray(opt.power_anneal_schedule(base, off.learning_rate, 2.0)(ts)))
    # the default control metrics are d5s's (no new key changes an existing one)
    m = sa.elr_knob_metrics({}, STEPS)
    assert m["elr_fh_applied"] == 0.0 and m["elr_fh_power"] == sa.RECIPE_DECAY_POWER


def test_validation():
    from experiments.grug.fast_track.test_radial_muonh import _optimizer

    with pytest.raises(ValueError):
        _cfg(None, elr_hold=0.1)  # no power
    with pytest.raises(ValueError):
        _cfg(None, elr_hold_power=0.5)  # no hold
    with pytest.raises(ValueError):
        _cfg(None, elr_hold=1.0, elr_hold_power=0.5)
    with pytest.raises(ValueError):
        _cfg(None, elr_hold=0.1, elr_hold_power=0.0)
    with pytest.raises(ValueError):
        _cfg(0.1, elr_floor=0.15)  # not with a d5s knob
    with pytest.raises(ValueError):
        _cfg(0.1, matrix_elr_shape="msqrt")
    with pytest.raises(ValueError):
        _optimizer(**_NONSI_TLD, matrix_anneal_start=100, elr_hold=0.1, elr_hold_power=0.5)  # no muonh_decay_power
    assert sa.fh_from_env({}) is None and sa.fh_from_env({"ELR_FH": ""}) is None
    assert sa.fh_from_env({"ELR_FH": "0.2"}) == 0.2
    for bad in ("0", "0.8", "-0.1"):
        with pytest.raises(ValueError):
            sa.fh_from_env({"ELR_FH": bad})


def test_labels_and_extras():
    label, extra = sa.ladder_label("nonsi-tld", 1.0, 0.1, 0.1, STEPS, r0_mult=R0)
    assert label == "nonsi-tld-m1-r1-i2.82843"
    seen = {label}
    for fh in HOLDS:
        e, suffix = sa.fh_extras(extra, fh, STEPS)
        assert suffix == f"-fh{fh:g}"
        assert e[: len(extra)] == extra
        assert e[len(extra) :] == (f"elr_hold={fh!r}", f"elr_hold_power={sa.fh_power(fh, STEPS)!r}")
        assert float(e[-1].split("=")[1]) == sa.fh_power(fh, STEPS)  # repr round-trips through --opt-set
        seen.add(label + suffix)
    assert len(seen) == 1 + len(HOLDS)  # distinct index tags (same-tag index entries skip training)


def test_real_ladder_configs():
    """The ladder's own config builder: each fh cell differs from the control only in elr_hold / elr_hold_power, and
    its angle schedule matches the mirror at sample steps."""
    label, extra = sa.ladder_label("nonsi-tld", 1.0, 0.1, 0.1, STEPS, r0_mult=R0)
    configs = {}
    for fh in (None, *HOLDS):
        e = extra if fh is None else sa.fh_extras(extra, fh, STEPS)[0]
        try:
            configs[fh], _ = sa.build_config("nonsi-tld", 3, STEPS, f"fh-{fh}", f"/tmp/fh-{fh}", "d512", e)
        except Exception as exc:  # noqa: BLE001 - building reads the eval sets' records from the caches
            pytest.skip(f"config build needs the data caches: {exc!r}")
    base = configs[None].optimizer
    assert (base.warmup, base.min_lr_ratio, base.muonh_decay_power) == (
        sa.RECIPE_WARMUP, sa.RECIPE_FLOOR, sa.RECIPE_DECAY_POWER)  # fmt: skip
    assert base.radial_muonh == "nonsi" and base.radial_r0_mult == R0 and base.matrix_anneal_start == sa.tld_start(STEPS)
    for fh in HOLDS:
        o = configs[fh].optimizer
        diff = {f.name for f in dataclasses.fields(o) if getattr(o, f.name) != getattr(base, f.name)}
        assert diff == {"elr_hold", "elr_hold_power"}, (fh, diff)
        assert configs[fh].model == configs[None].model
        assert configs[fh].trainer.trainer.num_train_steps == STEPS
        p = sa.elr_knob_paths({}, STEPS, (fh, sa.fh_power(fh, STEPS)))
        sched = o.annealed_schedules(STEPS)
        for t in (0, 10, 107, 600, 1200, 2200, 4000, 6460, 8545, 9690, 10766):
            assert math.isclose(float(sched["angle_lr"](t)) / o.learning_rate, p["angle"][t], rel_tol=1e-5,
                                abs_tol=F32_TOL)
            assert math.isclose(float(sched["head_lr"](t)) / o.learning_rate, p["head"][t], rel_tol=1e-5,
                                abs_tol=F32_TOL)


def check_fh_updates() -> None:
    """The real optimizer on the toy dense model (two CPU devices): an fh cell's injected angle_lr follows its path;
    learning_rate (the radius rate), head_lr and adam_lr are the control's bitwise, Adam-group updates are bitwise the
    control's; switching fh off (dataclasses.replace) gives the control's updates bitwise on every leaf."""
    import equinox as eqx
    import jax
    import jax.numpy as jnp
    from jax.sharding import AxisType, Mesh

    from experiments.grug.fast_track.model import Transformer
    from experiments.grug.fast_track.test_radial_muonh import _config
    from experiments.grug.fast_track.test_tld_anneal import _leaves

    total = 40
    mesh = Mesh(np.asarray(jax.devices()[:2]).reshape((1, 2, 1, 1)), ("replica_dcn", "data", "expert", "model"),
                axis_types=(AxisType.Explicit,) * 4)  # fmt: skip
    with jax.set_mesh(mesh):
        model = Transformer.init(_config(dense=True), key=jax.random.key(0))
    params = eqx.filter(model, eqx.is_array)
    cfgs = {"ctrl": _cfg(None, total), "fh0.2": _cfg(0.2, total)}
    cfgs["off"] = dataclasses.replace(cfgs["fh0.2"], elr_hold=None, elr_hold_power=None)
    runs = {}
    with jax.set_mesh(mesh):
        grads = jax.jit(lambda ps: jax.tree.map(lambda p: 0.01 * jnp.sin(37.0 * p + 1.0), ps))(params)
        for name, cfg in cfgs.items():
            tx = cfg.build(total)
            state = jax.jit(tx.init)(params)
            update = jax.jit(tx.update)
            steps = []
            for _ in range(total):
                updates, state = update(grads, state, params)
                steps.append(({k: float(v) for k, v in state.hyperparams.items()}, _leaves(updates)))
            runs[name] = steps
    labels = _leaves(cfgs["ctrl"].create_mask(params))
    peak = cfgs["ctrl"].learning_rate
    p = sa.elr_knob_paths({}, total, (0.2, sa.fh_power(0.2, total)))
    changed = False
    for t in range(total):
        (h0, u0), (h1, u1), (h2, u2) = runs["ctrl"][t], runs["fh0.2"][t], runs["off"][t]
        for k in ("learning_rate", "head_lr", "adam_lr"):
            assert h1[k] == h0[k], (t, k)
        np.testing.assert_allclose(h1["angle_lr"] / peak, p["angle"][t], rtol=1e-5, atol=F32_TOL)
        changed |= abs(h1["angle_lr"] - h0["angle_lr"]) > 1e-6 * peak
        assert h2 == h0
        for k, label in labels.items():
            np.testing.assert_array_equal(np.asarray(u2[k]), np.asarray(u0[k]))
            if label.startswith("adam") and label != "adamh":
                np.testing.assert_array_equal(np.asarray(u1[k]), np.asarray(u0[k]))
    assert changed
    print(f"fh0.2: angle path matches the mirror over {total} steps; off is bitwise the control")


@pytest.mark.timeout(1800)
def test_fh_updates():
    from pathlib import Path

    from levanter.testing.cpu_devices import run_on_cpu_devices

    run_on_cpu_devices(
        f"import sys; sys.path.insert(0, {str(Path(__file__).parent)!r}); "
        "import test_fh as t; t.check_fh_updates()",
        device_count=2,
    )


def test_read_labels_and_arithmetic():
    """The read's labels are what the ladder writes; its paired arithmetic and decision on a synthetic index."""
    from experiments.belay_loop import fh_read as rd

    label, extra = sa.ladder_label("nonsi-tld", 1.0, 0.1, 0.1, STEPS, r0_mult=R0)
    assert rd.LABELS["control-tld"] == label
    assert rd.LABELS["control-bar"] == "muonc-tld-m1-w0.2-a0.05-x2.83"
    for fh in HOLDS:
        assert rd.LABELS[f"fh{fh:g}"] == label + sa.fh_extras(extra, fh, STEPS)[1]
    offsets = {"control-tld": 0.0, "control-bar": 0.004, "fh0.05": -0.001, "fh0.1": -0.0025, "fh0.2": 0.006}
    seeds = rd.ALL_SEEDS
    got = {rd.LABELS[c]: {s: {"paloma_macro_loss": 2.85 + 0.001 * s + off + (0.002 if (c == "fh0.1" and s == 4) else 0)}
                          for s in seeds} for c, off in offsets.items()}  # fmt: skip
    own, metrics = rd.own_read(got)
    # fh0.1 on seeds 3-6: -0.0025 x3 and -0.0005 -> mean -0.002, 4 of 4 lower
    assert math.isclose(metrics["fh01_minus_control"], -0.002, abs_tol=1e-9)
    assert math.isclose(metrics["fh02_minus_control"], 0.006, abs_tol=1e-9)
    assert math.isclose(metrics["best_fh_minus_control"], -0.002, abs_tol=1e-9)
    assert math.isclose(metrics["control_minus_bar"], -0.004, abs_tol=1e-9)
    assert own["decision_cells"] == ["fh0.1"] and own["best_fh"] == "fh0.1" and own["extra_cells_meeting_rule"] == []
    assert metrics["fh01_meets_rule"] == 1.0 and metrics["fh005_meets_rule"] == 0.0
    # the added fh0.05 cell never enters the pre-registered best / decision
    got[rd.LABELS["fh0.05"]] = {s: {"paloma_macro_loss": 2.85 + 0.001 * s - 0.01} for s in seeds}
    own, metrics = rd.own_read(got)
    assert own["best_fh"] == "fh0.1" and own["extra_cells_meeting_rule"] == ["fh0.05"]
    assert own["pre"]["fh0.1"]["vs_control"]["n"] == 4 and own["all"]["fh0.1"]["vs_control"]["n"] == len(seeds)
