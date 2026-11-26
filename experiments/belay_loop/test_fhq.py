# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Node fhq (ruling 2026-11-26, the q ablation): fh's hold fixed at u_h = 0.2 with the decay exponent q set directly
(ELR_FH_Q) and, for q0.25-fm, the angle base's floor re-solved to the control's area (ELR_FH_FM=1,
optimizer ``elr_hold_floor``). Checks: a direct q equal to fh's solved q is fh0.2 bitwise (extras and schedules);
elr_hold_floor at the recipe floor is fh bitwise; the area of every cell (printed) and the fm match; the arm mirror
against the optimizer's float32 path; head / radius untouched; env validation and labels; the real ladder configs
(when the caches are readable); the real optimizer update on the toy model; and the read's arithmetic."""

import dataclasses
import functools
import math

import numpy as np
import pytest

from experiments.belay_loop import speedrun_arm as sa

pytestmark = pytest.mark.timeout(1800)  # fh_power / fh_floor_match are pure-Python bisections over the path

F32_TOL = 8 * float(np.finfo(np.float32).eps)
STEPS = 10767
R0 = 2.8284271247461903
HOLD = 0.2
QS = (0.25, 0.5, 0.7)
_NONSI_TLD = dict(radial_muonh="nonsi", head_anneal_power=2.0, matrix_anneal_power=2.0, matrix_anneal_continuous=True)


@functools.lru_cache(maxsize=None)
def q_fh(steps: int) -> float:
    return sa.fh_power(HOLD, steps)


@functools.lru_cache(maxsize=None)
def floor_fm(q: float, steps: int) -> float:
    return sa.fh_floor_match(HOLD, q, steps)


def _cfg(steps: int, q: float | None = None, floor: float | None = None, fh: bool = True, **extra):
    from experiments.grug.fast_track.test_radial_muonh import _optimizer

    settings = dict(warmup=sa.RECIPE_WARMUP, min_lr_ratio=sa.RECIPE_FLOOR, muonh_decay_power=sa.RECIPE_DECAY_POWER)
    if fh:
        settings.update(elr_hold=HOLD, elr_hold_power=q_fh(steps) if q is None else q)
        if floor is not None:
            settings.update(elr_hold_floor=floor)
    return _optimizer(**_NONSI_TLD, matrix_anneal_start=sa.tld_start(steps), **{**settings, **extra})


def _paths(cfg, steps):
    sched = cfg.annealed_schedules(steps)
    peak = cfg.learning_rate
    ts = np.arange(steps + 1)
    angle = np.asarray(sched["angle_lr"](ts), np.float64) / peak
    head = np.asarray(sched["head_lr"](ts), np.float64) / peak
    radius = np.asarray(cfg.muonh_schedule(steps)(ts), np.float64) / peak
    return angle, head, radius


def _extras(steps: int, env: dict):
    label, extra = sa.ladder_label("nonsi-tld", 1.0, 0.1, 0.1, steps, r0_mult=R0)
    q, fm = sa.fh_q_from_env(env)
    e, suffix = sa.fh_cell_extras("nonsi-tld", None, sa.elr_knobs_from_env(env), sa.fh_from_env(env),
                                  sa.fh_match_from_env(env), extra, steps, q, fm)  # fmt: skip
    return label, extra, e, suffix


@pytest.mark.parametrize("steps", (3030, STEPS))
def test_direct_q_at_the_solved_q_is_fh02_bitwise(steps):
    """ELR_FH_Q = repr(fh's solved q) gives fh0.2's extras values exactly and its schedules bitwise; an explicit
    elr_hold_floor at the recipe floor is fh bitwise too (the q0.25-fm route off-point)."""
    _, extra, e_fh, s_fh = _extras(steps, {"ELR_FH": "0.2"})
    _, _, e_q, s_q = _extras(steps, {"ELR_FH": "0.2", "ELR_FH_Q": repr(q_fh(steps))})
    assert s_fh == "-fh0.2" and s_q == f"-fh0.2-q{q_fh(steps):g}"
    assert e_q == e_fh  # the same --opt-set strings, so the same config
    if steps == STEPS:
        assert abs(q_fh(steps) - 0.3555245565623525) < 1e-12  # fh's arms' elr_hold_power (r7969-era ledger)
    a0, h0, r0 = _paths(_cfg(steps), steps)
    a1, h1, r1 = _paths(_cfg(steps, q=float(e_q[-1].split("=")[1])), steps)
    a2, h2, r2 = _paths(_cfg(steps, floor=sa.RECIPE_FLOOR), steps)
    for x, y in ((a0, a1), (h0, h1), (r0, r1), (a0, a2), (h0, h2), (r0, r2)):
        np.testing.assert_array_equal(x, y)


@pytest.mark.parametrize("steps", (3030, STEPS))
def test_areas_and_fm_match(steps):
    """Each cell's annealed area (optimizer float32 path, post-warmup mean) against the control's: direct q moves it
    in q's order; q0.25-fm is the control's to 1e-4 with a floor above the recipe's; head and radius unchanged."""
    warm = int(sa.RECIPE_WARMUP * steps)
    a_c, h_c, r_c = _paths(_cfg(steps, fh=False), steps)
    area_c = float(a_c[warm:steps].mean())
    ratios = {}
    for q in QS:
        a, h, r = _paths(_cfg(steps, q=q), steps)
        ratios[q] = float(a[warm:steps].mean()) / area_c
        np.testing.assert_array_equal(h, h_c)
        np.testing.assert_array_equal(r, r_c)
        m = sa.elr_knob_metrics({}, steps, HOLD, False, q, False)
        assert math.isclose(m["elr_fh_area_ratio_vs_control"], ratios[q], rel_tol=2e-4)
        assert m["elr_fh_q_direct"] == 1.0 and m["elr_fh_power"] == q and m["elr_fh_floor"] == sa.RECIPE_FLOOR
    assert ratios[0.25] < 1.0 < ratios[0.5] < ratios[0.7]
    f = floor_fm(0.25, steps)
    assert sa.RECIPE_FLOOR < f < 0.5
    a, h, r = _paths(_cfg(steps, q=0.25, floor=f), steps)
    assert abs(float(a[warm:steps].mean()) - area_c) < 1e-4
    np.testing.assert_array_equal(h, h_c)
    np.testing.assert_array_equal(r, r_c)
    assert np.all(np.abs(a[warm : warm + int(HOLD * (steps - warm)) + 1] - 1.0) <= F32_TOL)  # the hold is kept
    m = sa.elr_knob_metrics({}, steps, HOLD, False, 0.25, True)
    assert abs(m["elr_fh_area_ratio_vs_control"] - 1.0) < 1e-6 and m["elr_fh_floor"] == f
    print(f"N={steps}: fh0.2 q={q_fh(steps):.6f}; area ratios " + ", ".join(f"q{q:g} {v:.4f}" for q, v in ratios.items())
          + f"; q0.25-fm floor {f:.6f} (final angle {a[steps - 1]:.5f} vs control {a_c[steps - 1]:.5f})")


@pytest.mark.parametrize("steps", (3030, STEPS))
def test_mirror_matches_optimizer(steps):
    for q, fm in ((0.25, False), (0.5, False), (0.7, False), (0.25, True)):
        f = floor_fm(q, steps) if fm else None
        a, h, r = _paths(_cfg(steps, q=q, floor=f), steps)
        p = sa.elr_knob_paths({}, steps, (HOLD, q) if f is None else (HOLD, q, f))
        np.testing.assert_allclose(a[:steps], p["angle"], rtol=1e-5, atol=F32_TOL)
        np.testing.assert_allclose(h[:steps], p["head"], rtol=1e-5, atol=F32_TOL)
        np.testing.assert_allclose(r[:steps], p["radius"], rtol=1e-5, atol=F32_TOL)


def test_env_labels_and_validation():
    from experiments.grug.fast_track.test_radial_muonh import _optimizer

    assert sa.fh_q_from_env({}) == (None, False)
    assert sa.fh_q_from_env({"ELR_FH_Q": "0.25", "ELR_FH_FM": "1"}) == (0.25, True)
    for bad in ({"ELR_FH_FM": "1"}, {"ELR_FH_Q": "0"}, {"ELR_FH_Q": "-1"}, {"ELR_FH_Q": "0.5", "ELR_FH_FM": "yes"}):
        with pytest.raises(ValueError):
            sa.fh_q_from_env(bad)
    label, extra = sa.ladder_label("nonsi-tld", 1.0, 0.1, 0.1, STEPS, r0_mult=R0)
    seen = {label}
    for q in QS:
        _, _, e, suffix = _extras(STEPS, {"ELR_FH": "0.2", "ELR_FH_Q": f"{q:g}"})
        assert suffix == f"-fh0.2-q{q:g}" and e == extra + ("elr_hold=0.2", f"elr_hold_power={q!r}")
        seen.add(label + suffix)
    _, _, e, suffix = _extras(STEPS, {"ELR_FH": "0.2", "ELR_FH_Q": "0.25", "ELR_FH_FM": "1"})
    assert suffix == "-fh0.2-q0.25fm"
    assert e == extra + ("elr_hold=0.2", "elr_hold_power=0.25", f"elr_hold_floor={floor_fm(0.25, STEPS)!r}")
    assert float(e[-1].split("=")[1]) == floor_fm(0.25, STEPS)  # repr round-trips through --opt-set
    seen |= {label + suffix, label + "-fh0.2"}
    assert len(seen) == 6  # distinct index tags (same-tag index entries skip training)
    with pytest.raises(ValueError):  # not with ELR_AS (q0.25 etc. are defined on the recipe's anneal start)
        _extras(STEPS, {"ELR_FH": "0.2", "ELR_FH_Q": "0.25", "ELR_AS": "0.6"})
    with pytest.raises(ValueError):  # elr_hold_floor needs elr_hold
        _optimizer(**_NONSI_TLD, matrix_anneal_start=100, warmup=0.01, min_lr_ratio=0.05, muonh_decay_power=0.7,
                   elr_hold_floor=0.1)  # fmt: skip
    with pytest.raises(ValueError):
        _cfg(STEPS, q=0.25, floor=1.0)
    with pytest.raises(ValueError):  # no floor reaches an area below the control's at q = 0.7
        sa.fh_floor_match(HOLD, 0.7, STEPS)


def test_real_ladder_configs():
    """The ladder's own config builder: q cells differ from fh0.2 only in elr_hold_power (and elr_hold_floor for fm)."""
    label, extra = sa.ladder_label("nonsi-tld", 1.0, 0.1, 0.1, STEPS, r0_mult=R0)
    envs = {"fh0.2": {"ELR_FH": "0.2"}, "q0.25": {"ELR_FH": "0.2", "ELR_FH_Q": "0.25"},
            "q0.25-fm": {"ELR_FH": "0.2", "ELR_FH_Q": "0.25", "ELR_FH_FM": "1"}}  # fmt: skip
    configs = {}
    for c, env in envs.items():
        e = _extras(STEPS, env)[2]
        try:
            configs[c], _ = sa.build_config("nonsi-tld", 3, STEPS, f"fhq-{c}", f"/tmp/fhq-{c}", "d512", e)
        except Exception as exc:  # noqa: BLE001 - building reads the eval sets' records from the caches
            pytest.skip(f"config build needs the data caches: {exc!r}")
    base = configs["fh0.2"].optimizer
    for c, want in (("q0.25", {"elr_hold_power"}), ("q0.25-fm", {"elr_hold_power", "elr_hold_floor"})):
        o = configs[c].optimizer
        diff = {f.name for f in dataclasses.fields(o) if getattr(o, f.name) != getattr(base, f.name)}
        assert diff == want, (c, diff)
        assert configs[c].model == configs["fh0.2"].model


def check_fhq_updates() -> None:
    """The real optimizer on the toy dense model (two CPU devices): q0.25-fm's injected angle_lr follows its mirror
    path; learning_rate, head_lr and adam_lr are the control's bitwise; elr_hold_floor=None after replace is fh0.2
    bitwise on every leaf when the floor equals the recipe's."""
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
    f = sa.fh_floor_match(HOLD, 0.25, total)
    cfgs = {"ctrl": _cfg(total, fh=False), "fh0.2": _cfg(total), "fm": _cfg(total, q=0.25, floor=f),
            "fh0.2f": _cfg(total, floor=sa.RECIPE_FLOOR)}  # fmt: skip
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
    peak = cfgs["ctrl"].learning_rate
    p = sa.elr_knob_paths({}, total, (HOLD, 0.25, f))
    for t in range(total):
        (h0, _), (h1, u1), (h2, _), (h3, u3) = (runs[k][t] for k in ("ctrl", "fh0.2", "fm", "fh0.2f"))
        for k in ("learning_rate", "head_lr", "adam_lr"):
            assert h2[k] == h0[k], (t, k)
        np.testing.assert_allclose(h2["angle_lr"] / peak, p["angle"][t], rtol=1e-5, atol=F32_TOL)
        assert h3 == h1
        for k in u1:
            np.testing.assert_array_equal(np.asarray(u3[k]), np.asarray(u1[k]))
    print(f"q0.25-fm (floor {f:.5f}): angle path matches the mirror over {total} steps; explicit recipe floor = fh0.2")


def test_fhq_updates():
    from pathlib import Path

    from levanter.testing.cpu_devices import run_on_cpu_devices

    run_on_cpu_devices(
        f"import sys; sys.path.insert(0, {str(Path(__file__).parent)!r}); "
        "import test_fhq as t; t.check_fhq_updates()",
        device_count=2,
    )


def test_read_labels_and_arithmetic():
    from experiments.belay_loop import fhq_read as rd

    label, extra = sa.ladder_label("nonsi-tld", 1.0, 0.1, 0.1, STEPS, r0_mult=R0)
    assert rd.LABELS["control-tld"] == label and rd.LABELS["control-bar"] == "muonc-tld-m1-w0.2-a0.05-x2.83"
    envs = {"fh0.2": {"ELR_FH": "0.2"}, "q0.25": {"ELR_FH": "0.2", "ELR_FH_Q": "0.25"},
            "q0.5": {"ELR_FH": "0.2", "ELR_FH_Q": "0.5"}, "q0.7": {"ELR_FH": "0.2", "ELR_FH_Q": "0.7"},
            "q0.25-fm": {"ELR_FH": "0.2", "ELR_FH_Q": "0.25", "ELR_FH_FM": "1"}}  # fmt: skip
    for c, env in envs.items():
        assert rd.LABELS[c] == label + _extras(STEPS, env)[3]
    offsets = {"control-tld": 0.0, "control-bar": 0.002, "fh0.2": -0.003, "q0.25": -0.0055, "q0.5": -0.002,
               "q0.7": 0.001, "q0.25-fm": -0.003}  # fmt: skip
    rows = {rd.LABELS[c]: {s: {"paloma_macro_loss": 2.85 + 0.001 * s + off + (0.003 if c == "q0.25" and s == 6 else 0)}
                           for s in rd.SEEDS} for c, off in offsets.items()}  # fmt: skip
    pool = {rd.LABELS[c]: {s: {"paloma_macro_loss": 2.85 + 0.001 * s + off} for s in rd.SEEDS}
            for c, off in (("control-tld", 0.0005), ("fh0.2", -0.003))}  # fmt: skip
    own, m = rd.block_read(rows, STEPS, pool)
    # q0.25 vs fh0.2: -0.0025 x3 and +0.0005 -> mean -0.00175: 3 of 4 lower but short of 0.002
    assert math.isclose(m["q025_minus_fh02_mean"], -0.00175, abs_tol=1e-9) and m["q025_minus_fh02_wins"] == 3
    assert own["best_q"] == "q0.25" and math.isclose(m["best_q_minus_fh02"], -0.00175, abs_tol=1e-9)
    assert own["beats_fh02"] == [] and m["fm_ties_fh02"] == 1.0 and m["complete"] == 1.0
    assert math.isclose(m["control_tld_minus_bar_mean"], -0.002, abs_tol=1e-9)
    rows[rd.LABELS["q0.25"]] = {s: {"paloma_macro_loss": 2.85 + 0.001 * s - 0.0055} for s in rd.SEEDS}
    own, m = rd.block_read(rows, STEPS, pool)
    assert own["beats_fh02"] == ["q0.25"] and m["best_q_beats_fh02"] == 1.0 and m["q025_beats_fh02"] == 1.0
    assert math.isclose(m["path/q025_fm_area_ratio"], 1.0, abs_tol=1e-6)
    fit = rd.fits(own, [{"cell": "x", "hold": 0.1, "area_ratio": 1.0, "q": 0.528, "d": -0.002, "n": 4}])
    assert fit["A"]["n"] == 5 and len(fit["A"]["coef"]) == 3 and fit["B"]["n"] == 6
    # an exact linear model is recovered
    xs = [[1.0, x, x * x] for x in (0.0, 1.0, 2.0, 3.0)]
    got = rd.lstsq(xs, [1.0 + 2.0 * x[1] - 0.5 * x[2] for x in xs])
    assert all(math.isclose(a, b, abs_tol=1e-9) for a, b in zip(got["coef"], (1.0, 2.0, -0.5)))
