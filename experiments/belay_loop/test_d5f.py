# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Node d5f: fh's front-heavy angle path with longer holds (fh0.3, fh0.4) and with d5s's earlier tl-d anneal start
(fh0.2 + as0.6, q as fh defines it; fh0.2 + as0.6m, q re-solved under the 0.6 N anneal) at the d512 ladder rung.

The optimizer is node fh's (unchanged); the arm now lets ELR_FH go with ELR_AS (only) and adds ELR_FH_MATCH. Checks:
q against an independent bisection, the area match to 1e-4 from the optimizer's own float32 schedule, the optimizer
schedule against the arm mirror, the old behaviour bitwise when the new knobs are off, the guards, labels/extras,
the real ladder configs (when the caches are readable) and the read's arithmetic."""

import dataclasses
import functools
import math

import numpy as np
import pytest

from experiments.belay_loop import speedrun_arm as sa
from experiments.belay_loop.test_fh import _NONSI_TLD, F32_TOL, R0, STEPS

# The pure-Python q bisection (60 x a 10767-update path) takes seconds per call; the default 60 s per-test timeout
# killed test_off_unchanged and test_real_ladder_configs in r8417 (no assertion failed).
pytestmark = pytest.mark.timeout(1800)

AS = 0.6
START6 = int(round(AS * STEPS))
CELLS = {  # cell -> (hold, ELR_AS, match own)
    "fh0.2": (0.2, None, False),
    "fh0.3": (0.3, None, False),
    "fh0.4": (0.4, None, False),
    "fh0.2+as0.6": (0.2, AS, False),
    "fh0.2+as0.6m": (0.2, AS, True),
}


def _knobs(as_):
    return {"wu": None, "as": as_, "fl": None}


@functools.lru_cache(maxsize=None)
def _fh_power(hold, as_=None):
    return sa.fh_power(hold, STEPS, None if as_ is None else _knobs(as_))


def _q(cell):
    hold, as_, own = CELLS[cell]
    return _fh_power(hold, as_ if own else None)


def _cfg(cell, steps=STEPS, **extra):
    from experiments.grug.fast_track.test_radial_muonh import _optimizer

    settings = dict(warmup=sa.RECIPE_WARMUP, min_lr_ratio=sa.RECIPE_FLOOR, muonh_decay_power=sa.RECIPE_DECAY_POWER)
    start = sa.tld_start(steps)
    if cell is not None:
        hold, as_, _ = CELLS[cell]
        settings.update(elr_hold=hold, elr_hold_power=_q(cell))
        if as_ is not None:
            start = int(round(as_ * steps))
    return _optimizer(**_NONSI_TLD, matrix_anneal_start=start, **{**settings, **extra})


def _angle(cfg, steps=STEPS):
    sched = cfg.annealed_schedules(steps)
    return np.asarray(sched["angle_lr"](np.arange(steps)), np.float64) / cfg.learning_rate, sched


def _independent_area(hold, q, start, steps=STEPS):
    """A second, numpy implementation of the annealed angle's post-warmup mean (warmup int(0.01 N), floor 0.05,
    tl-d's continuous s^2 anneal from ``start`` dividing by the base at the start)."""
    warm = int(0.01 * steps)
    t = np.arange(steps, dtype=np.float64)
    u = np.clip((t - warm) / (steps - warm), 0.0, 1.0)
    x = np.clip((u - hold) / (1.0 - hold), 0.0, 1.0) if hold else u
    base = np.where(t < warm, t / warm, 0.05 + 0.95 * (1.0 - x**q))
    b0 = base[start]
    angle = np.where(t < start, base, base * base / b0)
    return float(angle[warm:].mean())


def test_q_and_area_independent():
    """q solves the area equation of an independent implementation, at the recipe start or the cell's own."""
    target = _independent_area(0.0, sa.RECIPE_DECAY_POWER, sa.tld_start(STEPS))
    assert abs(target - sa.FH_AREA) < 1e-4
    for cell, (hold, as_, own) in CELLS.items():
        q = _q(cell)
        start = START6 if as_ is not None else sa.tld_start(STEPS)
        area_q_start = _independent_area(hold, q, sa.tld_start(STEPS) if not own else start)
        assert abs(area_q_start - target) < 1e-6, (cell, area_q_start, target)
        realized = _independent_area(hold, q, start)
        if as_ is not None and not own:
            assert q == _fh_power(0.2)  # fh0.2's own q, the earlier anneal on top
            assert 0.41 < realized < target - 0.01  # the earlier anneal removes area (0.4192)
        else:
            assert abs(realized - target) < 1e-6
        print(f"{cell}: q = {q:.6f}, realized area {realized:.5f} (control {target:.5f})")
    assert _fh_power(0.4) < _fh_power(0.3) < _fh_power(0.2)
    assert _q("fh0.2+as0.6m") > _q("fh0.2")  # the earlier anneal is paid for with a slower decay


@pytest.mark.parametrize("cell", list(CELLS))
def test_optimizer_area_and_mirror(cell):
    """The optimizer's own float32 annealed angle: the area (1e-4), the hold, the anneal start and the arm mirror."""
    hold, as_, own = CELLS[cell]
    warm = int(sa.RECIPE_WARMUP * STEPS)
    a, sched = _angle(_cfg(cell))
    a_c, sched_c = _angle(_cfg(None))
    area, area_c = float(a[warm:].mean()), float(a_c[warm:].mean())
    if as_ is not None and not own:
        assert area < area_c - 0.01
    else:
        assert abs(area - area_c) < 1e-4 and abs(area - sa.FH_AREA) < 1e-4, (area, area_c)
    hold_end = warm + int(hold * (STEPS - warm))
    assert np.all(np.abs(a[warm : hold_end + 1] - 1.0) <= F32_TOL)
    assert a[hold_end + 2] < 1.0 and float(a.max()) <= 1.0 + F32_TOL
    assert np.all(np.diff(a[warm:]) <= F32_TOL)
    knobs = _knobs(as_)
    p = sa.elr_knob_paths(knobs, STEPS, (hold, _q(cell)))
    # rtol 1e-4, not test_fh's 1e-5: fh0.4's q = 0.0068 makes the first updates after the hold a cliff where the f32
    # x = (u - u_h)/(1 - u_h) carries ~4e-4 relative error, i.e. ~3e-5 relative on the angle (one update; harmless)
    np.testing.assert_allclose(a, p["angle"], rtol=1e-4, atol=F32_TOL)
    ts = np.arange(STEPS)
    np.testing.assert_array_equal(np.asarray(sched["head_lr"](ts)), np.asarray(sched_c["head_lr"](ts)))
    m = sa.elr_knob_metrics(knobs, STEPS, hold, own)
    assert m["elr_fh_power"] == _q(cell) and m["elr_fh_hold"] == hold
    assert m["elr_fh_match_own_anneal"] == float(own)
    assert m["elr_anneal_start"] == (START6 if as_ is not None else sa.tld_start(STEPS))
    assert math.isclose(m["elr_matrix_post_warmup_mean_factor"], area, rel_tol=1e-4)


def test_off_unchanged():
    """New knobs off: fh's q, extras, labels and metrics are what node fh's code gave (same function path)."""
    label, extra = sa.ladder_label("nonsi-tld", 1.0, 0.1, 0.1, STEPS, r0_mult=R0)
    for hold in (0.05, 0.1, 0.2):
        assert sa.fh_power(hold, STEPS) == _fh_power(hold)  # _fh_power passes knobs=None
        e, suffix = sa.fh_extras(extra, hold, STEPS)
        assert suffix == f"-fh{hold:g}"
        assert e == extra + (f"elr_hold={hold!r}", f"elr_hold_power={_fh_power(hold)!r}")
        assert sa.fh_cell_extras("nonsi-tld", None, _knobs(None), hold, False, extra, STEPS) == (e, suffix)
    # fh's recorded exponents (commit f535d572e message: 0.614 / 0.528 / 0.356)
    for hold, q in ((0.05, 0.614), (0.1, 0.528), (0.2, 0.356)):
        assert abs(_fh_power(hold) - q) < 6e-4
    m0 = sa.elr_knob_metrics({}, STEPS)
    assert m0["elr_fh_applied"] == 0.0 and m0["elr_fh_match_own_anneal"] == 0.0
    assert sa.fh_match_from_env({}) is False and sa.fh_match_from_env({"ELR_FH_MATCH": ""}) is False
    assert sa.fh_match_from_env({"ELR_FH_MATCH": "recipe"}) is False
    assert sa.fh_match_from_env({"ELR_FH_MATCH": "own"}) is True
    with pytest.raises(ValueError):
        sa.fh_match_from_env({"ELR_FH_MATCH": "yes"})


def test_guards():
    _, extra = sa.ladder_label("nonsi-tld", 1.0, 0.1, 0.1, STEPS, r0_mult=R0)
    with pytest.raises(ValueError):
        sa.fh_cell_extras("nonsi-tld", None, {"wu": 4.0, "as": None, "fl": None}, 0.2, False, extra, STEPS)
    with pytest.raises(ValueError):
        sa.fh_cell_extras("nonsi-tld", None, {"wu": None, "as": None, "fl": 0.15}, 0.2, False, extra, STEPS)
    with pytest.raises(ValueError):
        sa.fh_cell_extras("nonsi-tld", None, _knobs(None), 0.2, True, extra, STEPS)  # own needs ELR_AS
    with pytest.raises(ValueError):
        sa.fh_cell_extras("muonw", None, _knobs(AS), 0.2, False, extra, STEPS)  # d5t allows muonc-tld (side cell)
    with pytest.raises(ValueError):
        sa.fh_cell_extras("nonsi-tld", "msqrt", _knobs(None), 0.2, False, extra, STEPS)


def _cell_extras(cell):
    label, extra = sa.ladder_label("nonsi-tld", 1.0, 0.1, 0.1, STEPS, r0_mult=R0)
    hold, as_, own = CELLS[cell]
    knobs = _knobs(as_)
    if as_ is not None:
        extra, s1 = sa.elr_knob_extras(extra, knobs, STEPS)
        label += s1
    extra, s2 = sa.fh_cell_extras("nonsi-tld", None, knobs, hold, own, extra, STEPS)
    return label + s2, extra


def test_labels_and_extras():
    from experiments.belay_loop import d5f_read as rd

    ctrl_label, ctrl_extra = sa.ladder_label("nonsi-tld", 1.0, 0.1, 0.1, STEPS, r0_mult=R0)
    seen = {ctrl_label}
    for cell, (hold, as_, own) in CELLS.items():
        label, extra = _cell_extras(cell)
        assert rd.LABELS[cell] == label, (cell, label)
        assert f"elr_hold={hold!r}" in extra and f"elr_hold_power={_q(cell)!r}" in extra
        starts = [x for x in extra if x.startswith("matrix_anneal_start=")]
        assert starts == [f"matrix_anneal_start={START6 if as_ is not None else sa.tld_start(STEPS)}"]
        seen.add(label)
    assert len(seen) == 1 + len(CELLS)
    assert rd.LABELS["control-tld"] == ctrl_label and rd.LABELS["control-bar"] == "muonc-tld-m1-w0.2-a0.05-x2.83"


def test_real_ladder_configs():
    """The ladder's own config builder: fh cells differ from the control only in elr_hold / elr_hold_power, the as0.6
    cells also in matrix_anneal_start; schedules match the mirror at sample steps."""
    _, ctrl_extra = sa.ladder_label("nonsi-tld", 1.0, 0.1, 0.1, STEPS, r0_mult=R0)
    configs = {}
    for cell in (None, *CELLS):
        e = ctrl_extra if cell is None else _cell_extras(cell)[1]
        try:
            configs[cell], _ = sa.build_config("nonsi-tld", 9, STEPS, f"d5f-{cell}", f"/tmp/d5f-{cell}", "d512", e)
        except Exception as exc:  # noqa: BLE001 - building reads the eval sets' records from the caches
            pytest.skip(f"config build needs the data caches: {exc!r}")
    base = configs[None].optimizer
    for cell, (hold, as_, _) in CELLS.items():
        o = configs[cell].optimizer
        diff = {f.name for f in dataclasses.fields(o) if getattr(o, f.name) != getattr(base, f.name)}
        want = {"elr_hold", "elr_hold_power"} | ({"matrix_anneal_start"} if as_ is not None else set())
        assert diff == want, (cell, diff)
        assert configs[cell].model == configs[None].model
        p = sa.elr_knob_paths(_knobs(as_), STEPS, (hold, _q(cell)))
        sched = o.annealed_schedules(STEPS)
        for t in (0, 107, 2200, 3300, 4400, 6460, 8545, 10766):
            assert math.isclose(float(sched["angle_lr"](t)) / o.learning_rate, p["angle"][t], rel_tol=1e-4,
                                abs_tol=F32_TOL)


def test_read_arithmetic():
    from experiments.belay_loop import d5f_read as rd

    offsets = {"control-tld": 0.0, "control-bar": -0.001, "fh0.2": -0.0028, "fh0.3": -0.0035, "fh0.4": 0.004,
               "fh0.2+as0.6": -0.001, "fh0.2+as0.6m": -0.005}
    rows = {rd.LABELS[c]: {s: {"paloma_macro_loss": 2.85 + 0.001 * s + off} for s in rd.SEEDS}
            for c, off in offsets.items()}  # fmt: skip
    rep = {rd.CTRL_LABEL: {s: {"paloma_macro_loss": 2.85 + 0.001 * s + 0.002} for s in rd.SEEDS}}
    pool = rd.pooled_controls({rd.INDEX: rows, rd.REP_INDEX: rep})
    assert all(pool[s]["n"] == 2 and math.isclose(pool[s]["mean"], 2.851 + 0.001 * s) for s in rd.SEEDS)
    own, m = rd.own_read(rows, pool)
    # fh0.3: -0.0035 vs same, -0.0045 vs pooled -> meets; fh0.2: -0.0028 / -0.0038 -> meets; best by max = fh0.3
    assert own["best"] == "fh0.3" and math.isclose(m["best_minus_control"], -0.0035, abs_tol=1e-9)
    assert math.isclose(m["best_minus_pooled"], -0.0045, abs_tol=1e-9)
    assert math.isclose(m["best_minus_bar"], -0.0025, abs_tol=1e-9)
    assert own["candidates"] == ["fh0.2", "fh0.3"]
    assert own["lead_candidates"] == ["fh0.3"]  # -0.0025 vs bar on 4 of 4; fh0.2 is -0.0018
    assert own["added_cells_meeting_rule"] == ["fh0.2+as0.6m"]
    assert m["fh02_as06_meets_rule"] == 0.0 and math.isclose(m["control_minus_bar"], 0.001, abs_tol=1e-9)
    assert math.isclose(rd.rerun_spread(rows, rep)["mean"], 0.002, abs_tol=1e-9)
    assert abs(m["path/fh04_area"] - sa.FH_AREA) < 1e-4 and abs(m["path/fh02_as06m_area"] - sa.FH_AREA) < 1e-4
    assert m["path/fh02_as06_area"] < sa.FH_AREA - 0.01
