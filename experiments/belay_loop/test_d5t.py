# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Node d5t: fresh-seed confirmation of the d512 ELR schedule candidates, plus the side cell (outside the goal)
side-c-<shape> = the bar's MuonC + tl-d with the same hold / anneal start on its matrix LR path at its own peak.

The WN cells are d5f's code unchanged (ELR_FH, ELR_AS). The only training-code change: ``elr_hold`` is now allowed on
the MuonC path (muonw + muonc, not the unnormalized hyperball), and the arm lets muonc-tld take ELR_FH / ELR_AS.
Checks: MuonC's matrix schedule with the hold equals the WN fh cell's angle schedule (same q, same anneal start) and
its head stays the bar's; the bar is bitwise unchanged when the knobs are off; plain MuonW and UH still refuse the
hold; labels/extras/tags; the real ladder configs (when the caches are readable); the real optimizer on the toy
dense model (MuonC matrix LR and decay ratio follow the held path, Adam groups and head bitwise the bar's, off
bitwise the bar); and the read's selection and arithmetic on synthetic indexes."""

import dataclasses
import functools
import math

import numpy as np
import pytest

from experiments.belay_loop import speedrun_arm as sa
from experiments.belay_loop.test_fh import _NONSI_TLD, F32_TOL, R0, STEPS

pytestmark = pytest.mark.timeout(1800)  # the pure-Python q bisection takes seconds per call

AS = 0.6
_MUONC_TLD = dict(muonw=True, muonc=True, head_anneal_power=2.0, matrix_anneal_power=2.0,
                  matrix_anneal_continuous=True, muonw_matrix_weight_decay=0.2, muonw_aux_weight_decay=0.05,
                  muonw_init_mult=R0)  # fmt: skip


@functools.lru_cache(maxsize=None)
def _q(hold, steps=STEPS):
    return sa.fh_power(hold, steps)


def _cfg(carrier, hold=None, as_=None, steps=STEPS, **extra):
    from experiments.grug.fast_track.test_radial_muonh import _optimizer

    settings = dict(warmup=sa.RECIPE_WARMUP, min_lr_ratio=sa.RECIPE_FLOOR, muonh_decay_power=sa.RECIPE_DECAY_POWER)
    start = sa.tld_start(steps) if as_ is None else int(round(as_ * steps))
    if hold is not None:
        settings.update(elr_hold=hold, elr_hold_power=_q(hold, steps))
    flags = {"wn": _NONSI_TLD, "c": _MUONC_TLD}[carrier]
    return _optimizer(**{**flags, "matrix_anneal_start": start, **settings, **extra})


def _sched(cfg, steps):
    s = cfg.annealed_schedules(steps)
    ts = np.arange(steps + 1)
    return {k: np.asarray(s[k](ts)) for k in ("angle_lr", "head_lr")}, np.asarray(cfg.muonh_schedule(steps)(ts))


@pytest.mark.parametrize("hold,as_", ((0.2, None), (0.1, None), (0.2, AS), (0.1, AS)))
def test_side_c_matrix_path_is_the_wn_cell_path(hold, as_):
    wn, c = _cfg("wn", hold, as_), _cfg("c", hold, as_)
    bar = _cfg("c")
    assert c.learning_rate == wn.learning_rate
    (sw, _), (sc, base_c), (sb, base_b) = _sched(wn, STEPS), _sched(c, STEPS), _sched(bar, STEPS)
    np.testing.assert_array_equal(sc["angle_lr"], sw["angle_lr"])  # the same held path (same q, same start)
    np.testing.assert_array_equal(sc["head_lr"], sb["head_lr"])  # the AdamW head keeps the bar's tl-d rule
    np.testing.assert_array_equal(base_c, base_b)
    pair = (hold, _q(hold))
    p = sa.elr_knob_paths({"as": as_}, STEPS, pair)
    np.testing.assert_allclose(sc["angle_lr"][:STEPS] / c.learning_rate, p["angle"], rtol=1e-5, atol=F32_TOL)
    assert not np.array_equal(sc["angle_lr"], sb["angle_lr"])


def test_bar_unchanged_when_off():
    bar = _cfg("c")
    assert bar.elr_hold is None
    (sb, _) = _sched(bar, STEPS)
    base = bar.muonh_schedule(STEPS)
    ts = np.arange(STEPS + 1)
    from experiments.grug.fast_track import optimizer as opt

    want = opt.power_anneal_schedule(base, bar.learning_rate, 2.0, sa.tld_start(STEPS), True)
    np.testing.assert_array_equal(sb["angle_lr"], np.asarray(want(ts)))
    off = dataclasses.replace(_cfg("c", 0.2), elr_hold=None, elr_hold_power=None)
    assert off == bar


def test_validation():
    with pytest.raises(ValueError):
        _cfg("c", 0.2, muonc=False)  # plain MuonW refuses the hold
    with pytest.raises(ValueError):
        _cfg("c", 0.2, muonw_uh=True)  # the unnormalized hyperball refuses it
    with pytest.raises(ValueError):
        _cfg("c", 0.2, elr_floor=0.15)  # no d5s base knob
    _cfg("c", 0.2)  # MuonC accepts it


def test_labels_extras_and_tags():
    bar_label, bar_extra = sa.ladder_label("muonc-tld", 1.0, 0.2, 0.05, STEPS, mc_init_mult=R0)
    wn_label, wn_extra = sa.ladder_label("nonsi-tld", 1.0, 0.1, 0.1, STEPS, r0_mult=R0)
    from experiments.belay_loop import d5t_read as rd

    assert rd.LABELS["control-bar"] == bar_label and rd.LABELS["control-tld"] == wn_label
    knobs0 = {"wu": None, "as": None, "fl": None}
    knobs6 = {"wu": None, "as": AS, "fl": None}
    e, suf = sa.fh_cell_extras("muonc-tld", None, knobs0, 0.2, False, bar_extra, STEPS)
    assert e == bar_extra + ("elr_hold=0.2", f"elr_hold_power={_q(0.2)!r}") and suf == "-fh0.2"
    assert rd.LABELS["side-c-fh0.2"] == bar_label + suf
    e6, suf6 = sa.elr_knob_extras(bar_extra, knobs6, STEPS)
    assert f"matrix_anneal_start={int(round(AS * STEPS))}" in e6 and suf6 == "-as0.6"
    e6, suf6b = sa.fh_cell_extras("muonc-tld", None, knobs6, 0.2, False, e6, STEPS)
    assert rd.LABELS["side-c-fhas0.2"] == bar_label + suf6 + suf6b
    for c, env in rd.CELL_ENV.items():
        k = {"wu": None, "as": float(env["ELR_AS"]) if "ELR_AS" in env else None, "fl": None}
        x, s1 = sa.elr_knob_extras(wn_extra, k, STEPS) if k["as"] is not None else (wn_extra, "")
        _, s2 = sa.fh_cell_extras("nonsi-tld", None, k, float(env["ELR_FH"]), False, x, STEPS)
        assert rd.LABELS[c] == wn_label + s1 + s2, c
    assert len(set(rd.LABELS.values())) == len(rd.LABELS)  # distinct index tags
    with pytest.raises(ValueError):
        sa.fh_cell_extras("muonw", None, knobs0, 0.2, False, bar_extra, STEPS)


def test_real_ladder_configs():
    bar_label, bar_extra = sa.ladder_label("muonc-tld", 1.0, 0.2, 0.05, STEPS, mc_init_mult=R0)
    knobs6 = {"wu": None, "as": AS, "fl": None}
    cells = {"bar": bar_extra, "fh0.2": sa.fh_extras(bar_extra, 0.2, STEPS)[0]}
    e6, _ = sa.elr_knob_extras(bar_extra, knobs6, STEPS)
    cells["fhas0.2"] = sa.fh_cell_extras("muonc-tld", None, knobs6, 0.2, False, e6, STEPS)[0]
    cfgs = {}
    for name, e in cells.items():
        try:
            cfgs[name], _ = sa.build_config("muonc-tld", 120, STEPS, f"d5t-{name}", f"/tmp/d5t-{name}", "d512", e)
        except Exception as exc:  # noqa: BLE001 - building reads the eval sets' records from the caches
            pytest.skip(f"config build needs the data caches: {exc!r}")
    base = cfgs["bar"].optimizer
    assert base.muonc and base.muonw and base.muonw_matrix_weight_decay == 0.2 and base.muonw_init_mult == R0
    for name, want in (("fh0.2", {"elr_hold", "elr_hold_power"}),
                       ("fhas0.2", {"elr_hold", "elr_hold_power", "matrix_anneal_start"})):  # fmt: skip
        o = cfgs[name].optimizer
        diff = {f.name for f in dataclasses.fields(o) if getattr(o, f.name) != getattr(base, f.name)}
        assert diff == want, (name, diff)
        assert cfgs[name].model == cfgs["bar"].model


def check_side_c_updates() -> None:
    """The real MuonC optimizer on the toy dense model (two CPU devices): with the hold its injected angle_lr follows
    the held path while learning_rate / head_lr / adam_lr stay the bar's bitwise; Adam-group and head updates are
    bitwise the bar's; switching the hold off gives the bar's updates bitwise on every leaf."""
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
    cfgs = {"bar": _cfg("c", None, None, total), "fh0.2": _cfg("c", 0.2, None, total)}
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
    labels = _leaves(cfgs["bar"].create_mask(params))
    peak = cfgs["bar"].learning_rate
    p = sa.elr_knob_paths({}, total, (0.2, sa.fh_power(0.2, total)))
    changed = matrix_changed = False
    for t in range(total):
        (h0, u0), (h1, u1), (h2, u2) = runs["bar"][t], runs["fh0.2"][t], runs["off"][t]
        for k in ("learning_rate", "head_lr", "adam_lr"):
            assert h1[k] == h0[k], (t, k)
        np.testing.assert_allclose(h1["angle_lr"] / peak, p["angle"][t], rtol=1e-5, atol=F32_TOL)
        changed |= abs(h1["angle_lr"] - h0["angle_lr"]) > 1e-6 * peak
        assert h2 == h0
        for k, label in labels.items():
            np.testing.assert_array_equal(np.asarray(u2[k]), np.asarray(u0[k]))
            if label not in ("muonh", "kda_beta"):
                np.testing.assert_array_equal(np.asarray(u1[k]), np.asarray(u0[k]))
            elif not np.array_equal(np.asarray(u1[k]), np.asarray(u0[k])):
                matrix_changed = True
    assert changed and matrix_changed
    print(f"side-c fh0.2: MuonC angle path matches the mirror over {total} steps; off is bitwise the bar")


@pytest.mark.timeout(1800)
def test_side_c_updates():
    from pathlib import Path

    from levanter.testing.cpu_devices import run_on_cpu_devices

    run_on_cpu_devices(
        f"import sys; sys.path.insert(0, {str(Path(__file__).parent)!r}); "
        "import test_d5t as t; t.check_side_c_updates()",
        device_count=2,
    )


def _entry(v):
    return {"paloma_macro_loss": v, "hardware": "H100"}


def test_read_selection_and_arithmetic():
    from experiments.belay_loop import d5t_read as rd

    L = rd.LABELS
    # Screens: fh (seeds 3-6), d5f (9-12), fhas (3-6). fh0.3 qualifies in d5f; fhas0.2 qualifies in fhas and is the
    # best score overall; fh0.4 does not qualify.
    def block(seeds, offs):
        return {L[c]: {s: _entry(2.85 + 0.0001 * s + o) for s in seeds} for c, o in offs.items()}

    screen_rows = {
        rd.FH_INDEX: block((3, 4, 5, 6), {"control-tld": 0.0, "fh0.1": -0.003, "fh0.2": -0.004}),
        rd.D5F_INDEX: block((9, 10, 11, 12), {"control-tld": 0.0, "fh0.2": -0.004, "fh0.3": -0.0045, "fh0.4": -0.001}),
        rd.FHAS_INDEX: block((3, 4, 5, 6), {"control-tld": 0.0, "fhas0.1": -0.0049, "fhas0.2": -0.006}),
    }
    from experiments.belay_loop.d5f_read import pooled_controls

    pool = pooled_controls(screen_rows)
    sc = rd.screen_read(screen_rows, pool)
    assert sc["screens"]["d5f"]["best"] == "fh0.3" and sc["screens"]["fhas"]["best"] == "fhas0.2"
    assert sc["screens"]["d5f"]["cells"]["fh0.4"]["meets_q0315"] is False
    assert sc["cells"]["fh0.2"]["n_same"] == 8  # pooled over fh and d5f
    cands, best = rd.select(sc)
    assert cands == ["fh0.1", "fh0.2", "fh0.3", "fhas0.2"] and best == "fhas0.2"
    assert rd.select(sc, "fh0.2,fh0.1") == (["fh0.2", "fh0.1"], "fh0.2")
    with pytest.raises(ValueError):
        rd.select(sc, "fh0.9")
    # Fresh block: fhas0.2 is -0.003 vs control on 5 of 6 seeds and the bar is -0.002 vs control -> best vs bar -0.001
    offs = {c: 0.0 for c in L}
    offs.update({"control-bar": -0.002, "fhas0.2": -0.003, "side-c-fhas0.2": -0.0025, "fh0.2": -0.001})
    fresh_rows = {L[c]: {s: _entry(2.853 + 0.0002 * (s - 120) + o + (0.0035 if (c == "fhas0.2" and s == 121) else 0))
                         for s in rd.SEEDS} for c, o in offs.items()}  # fmt: skip
    fresh, metrics = rd.fresh_read(fresh_rows)
    outcome, text, m = rd.decide(fresh, metrics, cands, best)
    assert math.isclose(m["best_minus_control_fresh"], -0.003 + 0.0035 / 6, abs_tol=1e-9)
    assert m["best_minus_control_fresh_wins"] == 5.0
    assert math.isclose(m["best_minus_bar_fresh"], -0.001 + 0.0035 / 6, abs_tol=1e-9)
    assert outcome == 2 and m["control_tld_reproduces_known_level"] == 1.0
    # side cell: MuonC gains -0.0005 from the schedule; WN gain minus C gain = fhas0.2's gain + 0.0005
    g = fresh["side-c-fhas0.2"]["wn_gain_minus_c_gain"]
    assert g["n"] == 6 and math.isclose(g["mean"], -0.003 + 0.0035 / 6 + 0.0005, abs_tol=1e-9)
    # outcome 1 needs the bar beaten by 0.002 on >= 4 of 6 and both controls at their known levels
    fresh_rows[L["fhas0.2"]] = {s: _entry(fresh_rows[L["control-bar"]][s]["paloma_macro_loss"] - 0.0025)
                                for s in rd.SEEDS}  # fmt: skip
    fresh, metrics = rd.fresh_read(fresh_rows)
    assert rd.decide(fresh, metrics, cands, best)[0] == 1
    # missing seed of the best -> outcome 0 (not a result)
    del fresh_rows[L["fhas0.2"]][124]
    fresh, metrics = rd.fresh_read(fresh_rows)
    assert rd.decide(fresh, metrics, cands, best)[0] == 0
