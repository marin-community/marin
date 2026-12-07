# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Node air (the person's AIR ruling, 2026-11-26): the check that must pass at the arms' commit before any loss counts.

* the ``air`` path equals the paper's formula (q = (1 + k/alpha)^-1/2, f = (q - q(K)) / (1 - q(K)),
  eta = eta_min + (p - eta_min) f, alpha = K/8), recomputed here independently, to 1e-9;
* the cumulative angle (warmup included) equals the WN recipe control's to 1e-6, in the float64 mirror and in the
  optimizer's realized float32 schedule;
* the warmup values and the terminal (last-update) value are bitwise the recipe's in the realized schedule;
* p / peak is reported (expected about 1.6-1.7) and logged in the arm metrics (elr_air_p_over_peak);
* the head and the log-radius rate are bitwise the recipe's;
* ``air-tld``: AIR's base before tl-d's anneal start, tl-d's continuous rule after it, matched the same way;
* MuonC + tl-d (the labelled side cell): its recipe matrix path is the WN control's bitwise, so the same AIR table is
  matched to MuonC's own recipe sum; the realized MuonC AIR path equals WN's; head and radius bitwise its recipe;
* the default path is bitwise (no ELR_AIR: no table; test_elt.py's checks also run in the same arm);
* the real optimizer on the toy model follows the mirror on both carriers.
"""

import dataclasses
import math

import numpy as np
import pytest

from experiments.belay_loop import air_paths as ap
from experiments.belay_loop import speedrun_arm as sa

pytestmark = pytest.mark.timeout(1800)

STEPS_ALL = (3030, 10767)
_TLD = dict(head_anneal_power=2.0, matrix_anneal_power=2.0, matrix_anneal_continuous=True)
CARRIERS = {"wn": dict(radial_muonh="nonsi", **_TLD), "muonc": dict(muonw=True, muonc=True, **_TLD)}


def _cfg(steps: int, carrier: str = "wn", table: dict | None = None, **extra):
    from experiments.grug.fast_track.test_radial_muonh import _optimizer

    settings = dict(warmup=sa.RECIPE_WARMUP, min_lr_ratio=sa.RECIPE_FLOOR, muonh_decay_power=sa.RECIPE_DECAY_POWER)
    if table is not None:
        settings.update(elr_table=table["path"], elr_table_seq=table["seq"])
    return _optimizer(**CARRIERS[carrier], matrix_anneal_start=sa.tld_start(steps), **{**settings, **extra})


def _paths(cfg, steps):
    import jax

    sched = cfg.annealed_schedules(steps)
    ts = np.arange(steps + 1)
    ev = lambda f: np.asarray(jax.jit(f)(ts), np.float32)  # noqa: E731
    return ev(sched["angle_lr"]), ev(sched["head_lr"]), ev(cfg.muonh_schedule(steps))


def _formula(n_post: int, eta_min: float, p: float) -> np.ndarray:
    """The paper's AIR, written out again (not air_paths' code): K = n_post - 1, alpha = K/8."""
    big_k = n_post - 1
    alpha = big_k / 8.0
    out = np.empty(n_post)
    q_end = 1.0 / math.sqrt(1.0 + big_k / alpha)  # = 1/3
    for k in range(n_post):
        q = 1.0 / math.sqrt(1.0 + k / alpha)
        out[k] = eta_min + (p - eta_min) * (q - q_end) / (1.0 - q_end)
    return out


@pytest.mark.parametrize("steps", STEPS_ALL)
def test_air_formula_sum_and_peak(steps):
    ctrl = sa.elr_knob_paths({}, steps)
    warm = ctrl["warmup_steps"]
    c = np.asarray(ctrl["angle"])
    path, info = ap.air_path(ctrl["angle"], warm)
    path = np.asarray(path)
    assert len(path) == steps and warm == int(0.01 * steps)
    n = steps - warm
    want = _formula(n, c[-1], info["air_p_over_peak"])
    assert np.abs(path[warm:] - want).max() < 1e-9
    assert path[warm] == pytest.approx(info["air_p_over_peak"], abs=1e-12)
    assert path[-1] == c[-1]  # terminal: the control's last update
    np.testing.assert_array_equal(path[:warm], c[:warm])  # warmup: the control's
    assert abs(path.sum() - c.sum()) / c.sum() < 1e-9  # cumulative, warmup included
    assert info["air_alpha"] == (n - 1) / 8.0 and info["air_K"] == n - 1
    p = info["air_p_over_peak"]
    # the closed form for p: sum over post-warmup = n eta_min + (p - eta_min) sum f
    f = (want - c[-1]) / (p - c[-1])
    assert p == pytest.approx(c[-1] + (c[warm:].sum() - n * c[-1]) / f.sum(), rel=1e-12)
    assert 1.5 < p < 1.8, p
    print(f"N={steps}: air p/peak {p:.6f}, alpha {info['air_alpha']:.3f}, eta_min {c[-1]:.6f}, control post-warmup "
          f"mean {c[warm:].mean():.6f}, AIR f mean {f.mean():.6f}, cum rel diff {info['air_cum_rel_diff']:.2e}")


@pytest.mark.parametrize("steps", STEPS_ALL)
def test_air_tld_matched(steps):
    ctrl = sa.elr_knob_paths({}, steps)
    warm, start = ctrl["warmup_steps"], ctrl["start"]
    assert start == sa.tld_start(steps)
    c = np.asarray(ctrl["angle"])
    path, info = ap.air_tld_path(ctrl["angle"], warm, start)
    path = np.asarray(path)
    m, p = info["air_base_floor"], info["air_p_over_peak"]
    base = np.concatenate([np.zeros(warm), _formula(steps - warm, m, p)])
    assert np.abs(path[warm:start] - base[warm:start]).max() < 1e-9  # AIR's own base before the anneal
    want_late = base[start:] ** 2 / base[start]  # tl-d's continuous s^2 rule on it
    assert np.abs(path[start:-1] - want_late[:-1]).max() < 1e-9
    assert abs(want_late[-1] - c[-1]) < 1e-9  # the solved terminal is the control's (the path stores it exactly)
    assert path[-1] == c[-1]
    np.testing.assert_array_equal(path[:warm], c[:warm])
    assert abs(path.sum() - c.sum()) / c.sum() < 1e-9
    assert p > 1.0 and 0.0 < m < c[warm:].mean()
    print(f"N={steps}: air-tld p/peak {p:.6f}, base floor {m:.6f}, base at start {info['air_base_at_start']:.6f}, "
          f"control base at start {c[start]:.6f}, cum rel diff {info['air_cum_rel_diff']:.2e}")


@pytest.mark.parametrize("steps", STEPS_ALL)
@pytest.mark.parametrize("kind", ap.AIR_KINDS)
def test_realized_schedule_bitwise_and_matched(steps, kind):
    """The optimizer's realized float32 schedules on both carriers."""
    table = sa.air_table(kind, steps)
    warm = int(sa.RECIPE_WARMUP * steps)
    mirror = sa.elt_table_paths(table, steps)
    got = {}
    for carrier in CARRIERS:
        a0, h0, r0 = _paths(_cfg(steps, carrier), steps)
        a1, h1, r1 = _paths(_cfg(steps, carrier, table), steps)
        np.testing.assert_array_equal(a1[:warm], a0[:warm])  # warmup bitwise
        assert a1[steps - 1] == a0[steps - 1] and a1[steps] == a0[steps]  # terminal bitwise
        np.testing.assert_array_equal(h1, h0)  # head bitwise
        np.testing.assert_array_equal(r1, r0)  # log-radius rate / the shared schedule bitwise
        peak = _cfg(steps, carrier).learning_rate
        rel = abs(a1[:steps].astype(np.float64).sum() - a0[:steps].astype(np.float64).sum()) / a0[:steps].sum()
        assert rel < 1e-6, rel  # cumulative angle, realized float32
        frac = a1[:steps].astype(np.float64) / peak
        mir = np.asarray(mirror["angle"])
        # post-warmup: float32(peak x the float64 path), one rounding; warmup and last: the recipe's own float32 values
        np.testing.assert_allclose(frac[warm:steps - 1], mir[warm:steps - 1], rtol=1.2e-7, atol=0)
        np.testing.assert_allclose(frac, mir, rtol=1e-5, atol=8 * float(np.finfo(np.float32).eps))
        got[carrier] = (a0, a1)
        print(f"N={steps} {kind} {carrier}: realized cum rel diff {rel:.2e}, peak step {a1.max() / peak:.6f}")
    # MuonC's recipe matrix path is the WN control's, so the AIR table is matched to MuonC's own recipe sum
    np.testing.assert_array_equal(got["muonc"][0], got["wn"][0])
    np.testing.assert_array_equal(got["muonc"][1], got["wn"][1])


@pytest.mark.parametrize("steps", STEPS_ALL)
def test_metrics_labels_env(steps):
    assert sa.air_table_from_env(steps, {}) is None
    with pytest.raises(ValueError):
        sa.air_table_from_env(steps, {"ELR_AIR": "air8"})
    t1, t2 = sa.air_table("air", steps), sa.air_table("air", steps)
    assert t1["digest"] == t2["digest"] and t1["path"] == t2["path"]  # deterministic (preempted reruns)
    tt = sa.air_table("air-tld", steps)
    assert tt["digest"] != t1["digest"]
    label, extra = sa.ladder_label("nonsi-tld", 1.0, 0.1, 0.1, steps, r0_mult=2.8284271247461903)
    e, suffix = sa.elt_table_extras(extra, t1, steps)
    assert e == extra + (f"elr_table={t1['path']}", "elr_table_seq=air")
    assert suffix == f"-tair-{t1['digest']}"
    assert sa.elt_table_extras(extra, tt, steps)[1] == f"-tair-tld-{tt['digest']}"
    m = sa.elt_table_metrics(t1, steps)
    assert 1.5 < m["elr_air_p_over_peak"] < 1.8
    assert abs(m["elt_area_ratio_whole_run_vs_control"] - 1.0) < 1e-9
    assert abs(m["elt_area_ratio_vs_control"] - 1.0) < 1e-9
    assert m["elt_matrix_factor_final_minus_control"] == 0.0 and m["elt_table_recipe_last"] == 1.0
    mt = sa.elt_table_metrics(tt, steps)
    assert abs(mt["elt_area_ratio_whole_run_vs_control"] - 1.0) < 1e-9
    assert mt["elt_matrix_factor_final_minus_control"] == 0.0
    print(f"N={steps}: air label {label}{suffix}, air-tld p/peak {mt['elr_air_p_over_peak']:.6f}")


def test_air_env_names_from_either_branch():
    """AIR_ALPHA_DIV / AIR_CUM_MULT (operator-ladder-pin) and ELR_AIR_ALPHA_DIV / ELR_AIR_CUM_MULT (operator-center,
    operator-wn-default) set the same table; a conflict raises; a shape setting without ELR_AIR still raises."""
    steps = 3030
    base = {"ELR_AIR": "air"}
    a = sa.air_table_from_env(steps, {**base, "AIR_ALPHA_DIV": "4", "AIR_CUM_MULT": "1.05"})
    b = sa.air_table_from_env(steps, {**base, "ELR_AIR_ALPHA_DIV": "4", "ELR_AIR_CUM_MULT": "1.05"})
    c = sa.air_table_from_env(steps, {**base, "AIR_ALPHA_DIV": "4", "ELR_AIR_ALPHA_DIV": "4.0",
                                      "ELR_AIR_CUM_MULT": "1.05"})
    assert a["digest"] == b["digest"] == c["digest"] and a["path"] == b["path"]
    assert a["digest"] != sa.air_table_from_env(steps, base)["digest"]
    with pytest.raises(ValueError, match="disagree"):
        sa.air_table_from_env(steps, {**base, "AIR_ALPHA_DIV": "4", "ELR_AIR_ALPHA_DIV": "8"})
    with pytest.raises(ValueError, match="require ELR_AIR"):
        sa.air_table_from_env(steps, {"ELR_AIR_CUM_MULT": "1.05"})


def test_recipe_last_validation(tmp_path):
    import json

    from experiments.grug.fast_track.elr_table import load_elr_table

    t = tmp_path / "bad.json"
    t.write_text(json.dumps({"N": 100, "sequences": {"s": {"matrix": [0.5] * 100, "recipe_last": "yes"},
                                                     "r": {"matrix": "recipe", "recipe_last": True},
                                                     "ok": {"matrix": [0.5] * 100}}}))
    for seq in ("s", "r"):
        with pytest.raises(ValueError):
            load_elr_table(str(t), seq, 100, 1)
    assert load_elr_table(str(t), "ok", 100, 1)["recipe_last"] is False


def test_plain_muonw_and_uh_still_refused():
    table = sa.air_table("air", 3030)
    from experiments.grug.fast_track.test_radial_muonh import _optimizer

    common = dict(warmup=0.01, min_lr_ratio=0.05, muonh_decay_power=0.7, elr_table=table["path"], elr_table_seq="air")
    with pytest.raises(ValueError):
        _optimizer(muonw=True, **_TLD, matrix_anneal_start=2405, **common)  # plain MuonW
    with pytest.raises(ValueError):
        _optimizer(muonw=True, muonc=True, muonw_uh=True, **_TLD, matrix_anneal_start=2405, **common)


@pytest.mark.parametrize("variant", ("nonsi-tld", "muonc-tld"))
def test_real_ladder_configs(variant):
    """The ladder's config builder: an AIR cell differs from its control only in elr_table / elr_table_seq."""
    steps = 10767
    table = sa.air_table("air", steps)
    if variant == "nonsi-tld":
        label, extra = sa.ladder_label(variant, 1.0, 0.1, 0.1, steps, r0_mult=2.8284271247461903)
    else:
        label, extra = sa.ladder_label(variant, 1.0, 0.2, 0.05, steps, mc_init_mult=2.8284271247461903)
    e = sa.elt_table_extras(extra, table, steps)[0]
    try:
        c0, _ = sa.build_config(variant, 350, steps, "air-c", "/tmp/air-c", "d512", extra)
        c1, _ = sa.build_config(variant, 350, steps, "air-t", "/tmp/air-t", "d512", e)
    except Exception as exc:  # noqa: BLE001 - building reads the eval sets' records from the caches
        pytest.skip(f"config build needs the data caches: {exc!r}")
    diff = {f.name for f in dataclasses.fields(c1.optimizer) if getattr(c1.optimizer, f.name) != getattr(c0.optimizer, f.name)}
    assert diff == {"elr_table", "elr_table_seq"}
    assert c1.model == c0.model
    c1.optimizer.annealed_schedules(steps)  # the real config accepts the table (MuonC: the side cell)


def check_air_updates() -> None:
    """The real optimizer on the toy dense model (two CPU devices), both carriers: the AIR table's hyperparameters
    follow the mirror for angle_lr and equal the control's for every other schedule; the updates differ from the
    control's only through angle_lr (step 0 is warmup-free at 40 updates, so the first update already differs)."""
    import equinox as eqx
    import jax
    import jax.numpy as jnp
    from jax.sharding import AxisType, Mesh

    from experiments.grug.fast_track.model import Transformer
    from experiments.grug.fast_track.test_radial_muonh import _config

    total = 40
    mesh = Mesh(np.asarray(jax.devices()[:2]).reshape((1, 2, 1, 1)), ("replica_dcn", "data", "expert", "model"),
                axis_types=(AxisType.Explicit,) * 4)  # fmt: skip
    with jax.set_mesh(mesh):
        model = Transformer.init(_config(dense=True), key=jax.random.key(0))
    params = eqx.filter(model, eqx.is_array)
    for kind in ap.AIR_KINDS:
        table = sa.air_table(kind, total)
        mirror = sa.elt_table_paths(table, total)
        for carrier in CARRIERS:
            cfgs = {"ctrl": _cfg(total, carrier), "air": _cfg(total, carrier, table)}
            runs = {}
            with jax.set_mesh(mesh):
                grads = jax.jit(lambda ps: jax.tree.map(lambda p: 0.01 * jnp.sin(37.0 * p + 1.0), ps))(params)
                for name, cfg in cfgs.items():
                    tx = cfg.build(total)
                    state = jax.jit(tx.init)(params)
                    update = jax.jit(tx.update)
                    hs = []
                    for _ in range(total):
                        _, state = update(grads, state, params)
                        hs.append({k: float(v) for k, v in state.hyperparams.items()})
                    runs[name] = hs
            peak = cfgs["ctrl"].learning_rate
            for t in range(total):
                h0, h1 = runs["ctrl"][t], runs["air"][t]
                for k in h0:
                    if k != "angle_lr":
                        assert h1[k] == h0[k], (kind, carrier, t, k)
                np.testing.assert_allclose(h1["angle_lr"] / peak, mirror["angle"][t], rtol=1e-6, atol=1e-9)
            assert runs["air"][total - 1]["angle_lr"] == runs["ctrl"][total - 1]["angle_lr"]
            print(f"toy {kind} {carrier}: angle_lr follows the mirror over {total} updates, terminal bitwise")


def test_air_updates():
    from pathlib import Path

    from levanter.testing.cpu_devices import run_on_cpu_devices

    run_on_cpu_devices(
        f"import sys; sys.path.insert(0, {str(Path(__file__).parent)!r}); import test_air as t; t.check_air_updates()",
        device_count=2,
    )
