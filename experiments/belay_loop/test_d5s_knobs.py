# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Node d5s (ruling 2026-11-25, step 1): fixed-peak ELR axes on the nonsi-tld carrier at the d512 ladder rung.

- ``elr_warmup`` (ELR_WU, percent): the warmup of the base path the matrices' angle and the head step are built on.
- ``matrix_anneal_start`` via ELR_AS: tl-d's late s^2 matrix anneal from round(f N) instead of round(0.7937 N).
- ``elr_floor`` (ELR_FL): the base path's floor (fraction of peak) for the angle and the head.

Peak and step count are unchanged; the log-radius rate and the Adam groups keep the recipe's schedule; off is the
recipe exactly. Checks: schedule values against the arm's pure-Python mirror, off identity, validation, labels and
extras, the real ladder config (when the caches are readable), and the real optimizer update on the toy model."""

import dataclasses
import math

import numpy as np
import pytest

from experiments.belay_loop import speedrun_arm as sa
from experiments.grug.fast_track import optimizer as opt

F32_TOL = 8 * float(np.finfo(np.float32).eps)
STEPS = 10767  # the d512 rung
R0 = 2.8284271247461903
CELLS = {
    "control-tld": {},
    "wu0.25": {"ELR_WU": "0.25"},
    "wu4": {"ELR_WU": "4"},
    "as0.6": {"ELR_AS": "0.6"},
    "as0.9": {"ELR_AS": "0.9"},
    "fl0.15": {"ELR_FL": "0.15"},
}
_NONSI_TLD = dict(radial_muonh="nonsi", head_anneal_power=2.0, matrix_anneal_power=2.0, matrix_anneal_continuous=True)


def _cfg(knobs: dict, steps: int = STEPS, **extra):
    from experiments.grug.fast_track.test_radial_muonh import _optimizer

    settings = dict(warmup=sa.RECIPE_WARMUP, min_lr_ratio=sa.RECIPE_FLOOR, muonh_decay_power=sa.RECIPE_DECAY_POWER)
    if knobs.get("wu") is not None:
        settings["elr_warmup"] = knobs["wu"] / 100.0
    if knobs.get("fl") is not None:
        settings["elr_floor"] = knobs["fl"]
    return _optimizer(**_NONSI_TLD, matrix_anneal_start=sa.knob_anneal_start(knobs, steps), **{**settings, **extra})


@pytest.mark.parametrize("cell", sorted(CELLS))
@pytest.mark.parametrize("steps", (3030, STEPS))
def test_schedules_match_the_arm_mirror(cell, steps):
    knobs = sa.elr_knobs_from_env(CELLS[cell])
    cfg = _cfg(knobs, steps)
    sched = cfg.annealed_schedules(steps)
    peak = cfg.learning_rate
    ts = np.arange(steps)
    angle = np.asarray(sched["angle_lr"](ts), np.float64) / peak
    head = np.asarray(sched["head_lr"](ts), np.float64) / peak
    radius = np.asarray(cfg.muonh_schedule(steps)(ts), np.float64) / peak
    p = sa.elr_knob_paths(knobs, steps)
    np.testing.assert_allclose(angle, p["angle"], rtol=1e-5, atol=F32_TOL)
    np.testing.assert_allclose(head, p["head"], rtol=1e-5, atol=F32_TOL)
    np.testing.assert_allclose(radius, p["radius"], rtol=1e-5, atol=F32_TOL)  # the radius rate is the recipe's
    assert math.isclose(float(np.max(angle)), 1.0, rel_tol=1e-5)  # the peak is unchanged
    m = sa.elr_knob_metrics(knobs, steps)
    assert math.isclose(m["elr_matrix_mean_factor"], float(angle.mean()), rel_tol=1e-4)
    assert math.isclose(m["elr_head_mean_factor"], float(head.mean()), rel_tol=1e-4)
    assert m["elr_knob_applied"] == float(cell != "control-tld")


def test_axes_change_what_they_name():
    ctrl = sa.elr_knob_paths({}, STEPS)
    assert ctrl["warmup_steps"] == 107 and ctrl["start"] == sa.tld_start(STEPS) and ctrl["floor"] == 0.05
    wu = {c: sa.elr_knob_paths(sa.elr_knobs_from_env(CELLS[c]), STEPS) for c in ("wu0.25", "wu4")}
    assert wu["wu0.25"]["warmup_steps"] == 26 and wu["wu4"]["warmup_steps"] == 430
    for c in wu:
        assert wu[c]["start"] == ctrl["start"]
        # the end point in closed form: b(u_end)^2 / b(u_start); u_end and u_start both move with the warmup
        warm = wu[c]["warmup_steps"]
        b = lambda u: 0.05 + 0.95 * (1 - u**0.7)  # noqa: E731
        want = b((STEPS - 1 - warm) / (STEPS - warm)) ** 2 / b((ctrl["start"] - warm) / (STEPS - warm))
        assert math.isclose(wu[c]["angle"][-1], want, rel_tol=1e-9)
        assert wu[c]["head"][wu[c]["warmup_steps"]] == 1.0 and wu[c]["angle"][wu[c]["warmup_steps"]] == 1.0
    as6 = sa.elr_knob_paths(sa.elr_knobs_from_env(CELLS["as0.6"]), STEPS)
    as9 = sa.elr_knob_paths(sa.elr_knobs_from_env(CELLS["as0.9"]), STEPS)
    assert as6["start"] == round(0.6 * STEPS) and as9["start"] == round(0.9 * STEPS)
    assert as6["angle"][: as6["start"]] == ctrl["angle"][: as6["start"]]  # identical before the earlier start
    assert as6["head"] == ctrl["head"] == as9["head"]  # head unchanged
    assert sum(as6["angle"]) < sum(ctrl["angle"]) < sum(as9["angle"])
    fl = sa.elr_knob_paths(sa.elr_knobs_from_env(CELLS["fl0.15"]), STEPS)
    assert fl["angle"][:107] == ctrl["angle"][:107]
    assert all(a >= b - 1e-12 for a, b in zip(fl["angle"], ctrl["angle"], strict=True))
    assert fl["head"][-1] > ctrl["head"][-1]


def test_off_is_the_recipe():
    """Knobs off: the annealed schedules are built exactly as before. Knobs at the recipe's own values: equal values."""
    off = _cfg({})
    assert off.elr_warmup is None and off.elr_floor is None and not off.elr_base_on
    same = _cfg({}, elr_warmup=0.01, elr_floor=0.05)
    a, b = off.annealed_schedules(STEPS), same.annealed_schedules(STEPS)
    ts = np.arange(STEPS + 1)
    for k in ("angle_lr", "head_lr"):
        np.testing.assert_array_equal(np.asarray(a[k](ts)), np.asarray(b[k](ts)))


def test_validation():
    from experiments.grug.fast_track.test_radial_muonh import _optimizer

    with pytest.raises(ValueError):
        _cfg({}, elr_warmup=0.0)
    with pytest.raises(ValueError):
        _cfg({}, elr_floor=1.0)
    with pytest.raises(ValueError):
        _cfg({}, elr_floor=0.15, matrix_elr_shape="msqrt")
    with pytest.raises(ValueError):
        _optimizer(**_NONSI_TLD, matrix_anneal_start=100, elr_floor=0.15)  # no muonh_decay_power
    with pytest.raises(ValueError):
        sa.elr_knobs_from_env({"ELR_AS": "1.2"})
    with pytest.raises(ValueError):
        sa.elr_knobs_from_env({"ELR_WU": "0"})


def test_labels_and_extras():
    label, extra = sa.ladder_label("nonsi-tld", 1.0, 0.1, 0.1, STEPS, r0_mult=R0)
    seen = set()
    for cell, env in CELLS.items():
        knobs = sa.elr_knobs_from_env(env)
        e, suffix = sa.elr_knob_extras(extra, knobs, STEPS)
        if cell == "control-tld":
            assert e == extra and suffix == ""
        else:
            assert suffix == "-" + cell
        assert sum(x.startswith("matrix_anneal_start=") for x in e) == 1
        assert f"matrix_anneal_start={sa.knob_anneal_start(knobs, STEPS)}" in e
        seen.add(label + suffix)
    assert len(seen) == len(CELLS)  # distinct index tags (same-tag index entries skip training)


def test_real_ladder_configs():
    """The ladder's own config builder: each knob cell differs from the control only in its own optimizer fields, and
    the recipe constants the arm's mirror assumes (warmup 1%, floor 0.05, power 0.7) are the config's."""
    label, extra = sa.ladder_label("nonsi-tld", 1.0, 0.1, 0.1, STEPS, r0_mult=R0)
    configs = {}
    for cell, env in CELLS.items():
        e, _ = sa.elr_knob_extras(extra, sa.elr_knobs_from_env(env), STEPS)
        try:
            configs[cell], _ = sa.build_config("nonsi-tld", 3, STEPS, f"d5s-{cell}", f"/tmp/d5s-{cell}", "d512", e)
        except Exception as exc:  # noqa: BLE001 - building reads the eval sets' records from the caches
            pytest.skip(f"config build needs the data caches: {exc!r}")
    base = configs["control-tld"].optimizer
    assert (base.warmup, base.min_lr_ratio, base.muonh_decay_power) == (
        sa.RECIPE_WARMUP, sa.RECIPE_FLOOR, sa.RECIPE_DECAY_POWER)  # fmt: skip
    assert base.radial_muonh == "nonsi" and base.radial_r0_mult == R0 and base.matrix_anneal_start == sa.tld_start(STEPS)
    own = {"wu0.25": {"elr_warmup"}, "wu4": {"elr_warmup"}, "as0.6": {"matrix_anneal_start"},
           "as0.9": {"matrix_anneal_start"}, "fl0.15": {"elr_floor"}}  # fmt: skip
    for cell, fields in own.items():
        o = configs[cell].optimizer
        diff = {f.name for f in dataclasses.fields(o) if getattr(o, f.name) != getattr(base, f.name)}
        assert diff == fields, (cell, diff)
        assert configs[cell].model == configs["control-tld"].model
        assert configs[cell].trainer.trainer.num_train_steps == STEPS
    for cell in configs:
        p = sa.elr_knob_paths(sa.elr_knobs_from_env(CELLS[cell]), STEPS)
        sched = configs[cell].optimizer.annealed_schedules(STEPS)
        peak = configs[cell].optimizer.learning_rate
        for t in (0, 10, 26, 107, 430, 2000, 6460, 8545, 9690, 10766):
            assert math.isclose(float(sched["angle_lr"](t)) / peak, p["angle"][t], rel_tol=1e-5, abs_tol=F32_TOL)
            assert math.isclose(float(sched["head_lr"](t)) / peak, p["head"][t], rel_tol=1e-5, abs_tol=F32_TOL)


def check_knob_updates() -> None:
    """The real optimizer on the toy dense model (two CPU devices): injected angle_lr / head_lr follow the knob's path,
    learning_rate (the radius rate) and adam_lr are the control's, Adam-group updates are unchanged."""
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
    cells = {"ctrl": {}, "wu4": {"wu": 10.0}, "as0.6": {"as": 0.6}, "fl0.15": {"fl": 0.15}}
    cfgs = {k: _cfg(v, total) for k, v in cells.items()}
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
    for name, knobs in cells.items():
        p = sa.elr_knob_paths(knobs, total)
        changed = False
        for t in range(total):
            (h0, u0), (h1, u1) = runs["ctrl"][t], runs[name][t]
            assert h1["learning_rate"] == h0["learning_rate"] and h1["adam_lr"] == h0["adam_lr"]
            np.testing.assert_allclose(h1["angle_lr"] / peak, p["angle"][t], rtol=1e-5, atol=F32_TOL)
            np.testing.assert_allclose(h1["head_lr"] / peak, p["head"][t], rtol=1e-5, atol=F32_TOL)
            changed |= abs(h1["angle_lr"] - h0["angle_lr"]) > 1e-6 * peak
            for k, label in labels.items():
                if label.startswith("adam") and label != "adamh":
                    np.testing.assert_allclose(np.asarray(u1[k]), np.asarray(u0[k]), rtol=1e-6, atol=1e-7)
        assert changed == (name != "ctrl"), name
        print(f"{name}: angle path matches the mirror over {total} steps; changed={changed}")


@pytest.mark.timeout(1800)
def test_knob_updates():
    from pathlib import Path

    from levanter.testing.cpu_devices import run_on_cpu_devices

    run_on_cpu_devices(
        f"import sys; sys.path.insert(0, {str(Path(__file__).parent)!r}); "
        "import test_d5s_knobs as t; t.check_knob_updates()",
        device_count=2,
    )


def test_read_labels_and_arithmetic():
    """The read's labels are what the ladder writes for each d5s cell; its paired arithmetic and selection rule on a
    synthetic index (no I/O)."""
    from experiments.belay_loop import d5s_read as rd

    label, extra = sa.ladder_label("nonsi-tld", 1.0, 0.1, 0.1, STEPS, r0_mult=R0)
    assert rd.D5S_LABELS["control-tld"] == label == "nonsi-tld-m1-r1-i2.82843"
    assert rd.D5S_LABELS["control-bar"] == "muonc-tld-m1-w0.2-a0.05-x2.83"
    for cell, env in CELLS.items():
        if cell != "control-tld":
            assert rd.D5S_LABELS[cell] == label + sa.elr_knob_extras(extra, sa.elr_knobs_from_env(env), STEPS)[1]
    assert rd.CELL_ENV == {c: e for c, e in CELLS.items() if c != "control-tld"}
    offsets = {"control-tld": 0.0, "control-bar": 0.004, "wu0.25": 0.001, "wu4": -0.002, "as0.6": 0.003,
               "as0.9": -0.0005, "fl0.15": 0.0}  # fmt: skip
    got = {}
    for b, (_, seeds) in rd.BLOCKS.items():
        got[b] = {rd.D5S_LABELS[c]: {s: {"paloma_macro_loss": 2.85 + 0.001 * s + off} for s in seeds}
                  for c, off in offsets.items()}  # fmt: skip
    own, metrics = rd.own_read(got)
    assert math.isclose(metrics["best_shape_minus_control"], -0.002, abs_tol=1e-9) and own["best_shape"] == "wu4"
    assert math.isclose(metrics["control_minus_bar"], -0.004, abs_tol=1e-9)
    assert math.isclose(metrics["as06_minus_control"], 0.003, abs_tol=1e-9)
    assert own["pooled"]["wu4"]["vs_control"]["n"] == 6
    picks = rd.select(own, [{"source": "x", "cell": "y", "same_index_control": True,
                             "vs_control": {"n": 3, "mean": -0.003, "wins": 3}}])  # fmt: skip
    assert [p["cell"] for p in picks] == ["y", "wu4"]
