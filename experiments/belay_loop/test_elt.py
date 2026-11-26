# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Node elt (ruling 2026-11-26, step (1) of the d512 ELR study): an arbitrary per-update angle sequence read from a
table at start (optimizer ``elr_table`` / ``elr_table_seq``; arm env ELR_TABLE / ELR_TABLE_SEQ). Checks: the table
holding the recipe path is the recipe bitwise (schedules and the real optimizer update on the toy model); elm's
piecewise-constant bins map to updates exactly as elm.bins_to_path; fh0.2's closed form given as a per-update list
reproduces the ELR_FH path to float32 rounding; the arm's numpy mirror matches the optimizer; env validation, labels
and metrics."""

import functools
import json
import math

import numpy as np
import pytest

from experiments.belay_loop import speedrun_arm as sa

pytestmark = pytest.mark.timeout(1800)  # fh_power is a pure-Python bisection over the path

F32_TOL = 8 * float(np.finfo(np.float32).eps)
STEPS = 10767
R0 = 2.8284271247461903
_NONSI_TLD = dict(radial_muonh="nonsi", head_anneal_power=2.0, matrix_anneal_power=2.0, matrix_anneal_continuous=True)
M = 40
BINS = [float(x) for x in np.round(np.clip(1.05 - np.linspace(0, 1, M) ** 0.6, 0.0, 1.0), 6)]  # a made-up shape


@functools.lru_cache(maxsize=None)
def q_fh(steps: int) -> float:
    return sa.fh_power(0.2, steps)


def write_table(path, steps: int) -> str:
    """recipe (matrix and head), bins (elm format, head recipe), binsh (bins on both groups), fh02 (fh0.2's mirror
    path as a per-update list), flat (a constant 0.4336 after the warmup)."""
    fh = sa.elr_knob_paths({}, steps, (0.2, q_fh(steps)))
    warm = fh["warmup_steps"]
    seqs = {
        "recipe": {"matrix": "recipe", "head": "recipe"},
        "bins": {"matrix_bins": BINS, "gain": -0.001},
        "binsh": {"matrix_bins": BINS, "head_bins": BINS[::2]},
        "fh02": {"matrix": [0.0] * warm + fh["angle"][warm:]},
        "flat": {"matrix": [0.0] * warm + [0.43357] * (steps - warm)},
    }
    p = path / f"elt-{steps}.json"
    p.write_text(json.dumps({"N": steps, "M": M, "sequences": seqs}))
    return str(p)


def _cfg(steps: int, table: str | None = None, seq: str | None = None, **extra):
    from experiments.grug.fast_track.test_radial_muonh import _optimizer

    settings = dict(warmup=sa.RECIPE_WARMUP, min_lr_ratio=sa.RECIPE_FLOOR, muonh_decay_power=sa.RECIPE_DECAY_POWER)
    if table is not None:
        settings.update(elr_table=table, elr_table_seq=seq)
    return _optimizer(**_NONSI_TLD, matrix_anneal_start=sa.tld_start(steps), **{**settings, **extra})


def _paths(cfg, steps, jit=True):
    import jax

    sched = cfg.annealed_schedules(steps)
    peak = cfg.learning_rate
    ts = np.arange(steps + 1)
    ev = (lambda f: jax.jit(f)(ts)) if jit else (lambda f: f(ts))
    angle = np.asarray(ev(sched["angle_lr"]), np.float64) / peak
    head = np.asarray(ev(sched["head_lr"]), np.float64) / peak
    radius = np.asarray(ev(cfg.muonh_schedule(steps)), np.float64) / peak
    return angle, head, radius


@pytest.mark.parametrize("steps", (3030, STEPS))
def test_recipe_table_is_recipe_bitwise(steps, tmp_path):
    t = write_table(tmp_path, steps)
    a0, h0, r0 = _paths(_cfg(steps), steps)
    a1, h1, r1 = _paths(_cfg(steps, t, "recipe"), steps)
    for x, y in ((a0, a1), (h0, h1), (r0, r1)):
        np.testing.assert_array_equal(x, y)
    # also against the un-jitted (eager) recipe schedule, as the d512 runs' logged factors were made
    a2, h2, _ = _paths(_cfg(steps), steps, jit=False)
    print(f"N={steps}: recipe table vs eager recipe: max |diff| angle {np.abs(a1 - a2).max():.3g}, head "
          f"{np.abs(h1 - h2).max():.3g}")


@pytest.mark.parametrize("steps", (3030, STEPS))
def test_bins_follow_elm_mapping(steps, tmp_path):
    t = write_table(tmp_path, steps)
    a0, h0, r0 = _paths(_cfg(steps), steps)
    a, h, r = _paths(_cfg(steps, t, "bins"), steps)
    warm = int(sa.RECIPE_WARMUP * steps)
    s = np.arange(steps, dtype=np.float64)
    idx = np.minimum(((s[warm:] - warm) / (steps - warm) * M).astype(int), M - 1)  # elm.bins_to_path
    want = np.asarray(BINS)[idx]
    np.testing.assert_allclose(a[warm:steps], want, rtol=2e-7, atol=0)
    np.testing.assert_array_equal(a[:warm], a0[:warm])  # the recipe's own warmup values
    assert a[steps] == a[steps - 1]
    np.testing.assert_array_equal(h, h0)  # head absent: the recipe's s^2 head, bitwise
    np.testing.assert_array_equal(r, r0)
    _, hb, _ = _paths(_cfg(steps, t, "binsh"), steps)
    hidx = np.minimum(((s[warm:] - warm) / (steps - warm) * (M // 2)).astype(int), M // 2 - 1)
    np.testing.assert_allclose(hb[warm:steps], np.asarray(BINS[::2])[hidx], rtol=2e-7, atol=0)


@pytest.mark.parametrize("steps", (3030, STEPS))
def test_fh_as_list_matches_fh(steps, tmp_path):
    """fh0.2's mirror path (float64) as a per-update list against the optimizer's own ELR_FH path (float32)."""
    from experiments.grug.fast_track.test_radial_muonh import _optimizer  # noqa: F401 (import check)

    t = write_table(tmp_path, steps)
    a_fh, h_fh, _ = _paths(_cfg(steps, elr_hold=0.2, elr_hold_power=q_fh(steps)), steps)
    a, h, _ = _paths(_cfg(steps, t, "fh02"), steps)
    np.testing.assert_allclose(a[:steps], a_fh[:steps], rtol=1e-5, atol=F32_TOL)
    np.testing.assert_array_equal(h, h_fh)


@pytest.mark.parametrize("steps", (3030, STEPS))
def test_mirror_and_metrics(steps, tmp_path, monkeypatch):
    t = write_table(tmp_path, steps)
    for seq in ("recipe", "bins", "binsh", "fh02", "flat"):
        table = sa.elt_table_from_env({"ELR_TABLE": t, "ELR_TABLE_SEQ": seq})
        p = sa.elt_table_paths(table, steps)
        a, h, _ = _paths(_cfg(steps, t, seq), steps)
        np.testing.assert_allclose(a[:steps], p["angle"], rtol=1e-5, atol=F32_TOL)
        np.testing.assert_allclose(h[:steps], p["head"], rtol=1e-5, atol=F32_TOL)
        m = sa.elt_table_metrics(table, steps)
        if seq == "recipe":
            assert m["elt_area_ratio_vs_control"] == 1.0 and m["elt_matrix_max_abs_diff_vs_control"] == 0.0
            assert m["elt_table_matrix_from_table"] == 0.0
        if seq == "fh02":
            assert abs(m["elt_area_ratio_vs_control"] - 1.0) < 1e-6  # fh0.2 is area-matched
        if seq == "flat":
            assert abs(m["elr_matrix_post_warmup_mean_factor"] - 0.43357) < 1e-12
        print(f"N={steps} {seq}: area ratio {m['elt_area_ratio_vs_control']:.5f}, head area ratio "
              f"{m['elt_head_area_ratio_vs_control']:.5f}")


def test_env_labels_and_validation(tmp_path):
    from experiments.grug.fast_track.test_radial_muonh import _optimizer

    t = write_table(tmp_path, STEPS)
    assert sa.elt_table_from_env({}) is None
    for bad in ({"ELR_TABLE": t}, {"ELR_TABLE_SEQ": "bins"}, {"ELR_TABLE": t, "ELR_TABLE_SEQ": "nope"},
                {"ELR_TABLE": t, "ELR_TABLE_SEQ": "a b"}):  # fmt: skip
        with pytest.raises((ValueError, KeyError)):
            sa.elt_table_from_env(bad)
    label, extra = sa.ladder_label("nonsi-tld", 1.0, 0.1, 0.1, STEPS, r0_mult=R0)
    seen = {label}
    for seq in ("recipe", "bins", "binsh", "fh02", "flat"):
        table = sa.elt_table_from_env({"ELR_TABLE": t, "ELR_TABLE_SEQ": seq})
        e, suffix = sa.elt_table_extras(extra, table, STEPS)
        assert e == extra + (f"elr_table={t}", f"elr_table_seq={seq}")
        assert suffix.startswith(f"-t{seq}-") and len(suffix) == len(f"-t{seq}-") + 8
        seen.add(label + suffix)
    assert len(seen) == 6
    # the digest covers the path content, not the bookkeeping (gain) keys
    d1 = sa.elt_table_from_env({"ELR_TABLE": t, "ELR_TABLE_SEQ": "bins"})["digest"]
    data = json.loads(open(t).read())
    data["sequences"]["bins"]["gain"] = 5.0
    t2 = tmp_path / "elt-g.json"
    t2.write_text(json.dumps(data))
    assert sa.elt_table_from_env({"ELR_TABLE": str(t2), "ELR_TABLE_SEQ": "bins"})["digest"] == d1
    data["sequences"]["bins"]["matrix_bins"][3] += 0.01
    t2.write_text(json.dumps(data))
    assert sa.elt_table_from_env({"ELR_TABLE": str(t2), "ELR_TABLE_SEQ": "bins"})["digest"] != d1
    # bad tables and combinations the optimizer refuses
    data = {"N": STEPS, "sequences": {"hi": {"matrix_bins": [1.2, 0.5]}, "short": {"matrix": [0.5] * 10},
                                      "both": {"matrix": "recipe", "matrix_bins": [0.5]}, "nomat": {"head": "recipe"}}}
    t3 = tmp_path / "bad.json"
    t3.write_text(json.dumps(data))
    for seq in ("hi", "short", "both", "nomat"):
        with pytest.raises(ValueError):
            _cfg(STEPS, str(t3), seq).annealed_schedules(STEPS)
        with pytest.raises(ValueError):
            sa.elt_table_extras(extra, sa.elt_table_from_env({"ELR_TABLE": str(t3), "ELR_TABLE_SEQ": seq}), STEPS)
    with pytest.raises(ValueError):
        _cfg(STEPS, t, None)
    with pytest.raises(ValueError):
        _cfg(STEPS, t, "bins", elr_hold=0.2, elr_hold_power=0.35)
    with pytest.raises(ValueError):
        _optimizer(**_NONSI_TLD, matrix_anneal_start=100, warmup=0.01, min_lr_ratio=0.05, muonh_decay_power=0.7,
                   matrix_elr_shape="msqrt", elr_table=t, elr_table_seq="bins")  # fmt: skip


def test_real_ladder_configs(tmp_path):
    """The ladder's config builder: a table cell differs from the control only in elr_table / elr_table_seq."""
    t = write_table(tmp_path, STEPS)
    label, extra = sa.ladder_label("nonsi-tld", 1.0, 0.1, 0.1, STEPS, r0_mult=R0)
    e = sa.elt_table_extras(extra, sa.elt_table_from_env({"ELR_TABLE": t, "ELR_TABLE_SEQ": "bins"}), STEPS)[0]
    try:
        c0, _ = sa.build_config("nonsi-tld", 172, STEPS, "elt-c", "/tmp/elt-c", "d512", extra)
        c1, _ = sa.build_config("nonsi-tld", 172, STEPS, "elt-t", "/tmp/elt-t", "d512", e)
    except Exception as exc:  # noqa: BLE001 - building reads the eval sets' records from the caches
        pytest.skip(f"config build needs the data caches: {exc!r}")
    import dataclasses

    diff = {f.name for f in dataclasses.fields(c1.optimizer) if getattr(c1.optimizer, f.name) != getattr(c0.optimizer, f.name)}
    assert diff == {"elr_table", "elr_table_seq"}
    assert c1.model == c0.model


def check_elt_updates(table: str) -> None:
    """The real optimizer on the toy dense model (two CPU devices): the recipe table is the control bitwise on every
    leaf and hyperparameter; the bins table's angle_lr follows the mirror, its other hyperparameters the control's."""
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
    cfgs = {"ctrl": _cfg(total), "recipe": _cfg(total, table, "recipe"), "bins": _cfg(total, table, "bins")}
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
    p = sa.elt_table_paths(sa.elt_table_from_env({"ELR_TABLE": table, "ELR_TABLE_SEQ": "bins"}), total)
    for t in range(total):
        (h0, u0), (h1, u1), (h2, _) = (runs[k][t] for k in ("ctrl", "recipe", "bins"))
        assert h1 == h0, t
        for k in u0:
            np.testing.assert_array_equal(np.asarray(u1[k]), np.asarray(u0[k]))
        for k in ("learning_rate", "head_lr", "adam_lr"):
            assert h2[k] == h0[k], (t, k)
        np.testing.assert_allclose(h2["angle_lr"] / peak, p["angle"][t], rtol=1e-6, atol=F32_TOL)
    print(f"recipe table = control bitwise over {total} toy updates; bins table angle_lr follows the mirror")


def test_elt_updates(tmp_path):
    from pathlib import Path

    from levanter.testing.cpu_devices import run_on_cpu_devices

    t = write_table(tmp_path, 40)
    run_on_cpu_devices(
        f"import sys; sys.path.insert(0, {str(Path(__file__).parent)!r}); "
        f"import test_elt as t; t.check_elt_updates({t!r})",
        device_count=2,
    )


def test_area_helper_sanity():
    assert math.isclose(sa.post_warmup_mean([0.0, 1.0, 0.5], 1), 0.75)


# ---------------------------------------------------------------- rewritten elt (j13199): overshoot and wn-max

C_HLW_D512 = 1.6955231892511016  # plan j13199's d512 hlw head constant


def _os_table(path, steps):
    bins = [1.2] * 3 + [1.1] * 3 + BINS[6:]
    p = path / f"elt-os-{steps}.json"
    p.write_text(json.dumps({"N": 10767, "sequences": {"os": {"matrix_bins": bins, "head": "recipe"},
                                                       "toohigh": {"matrix_bins": [2.5] + BINS[1:]}}}))
    return str(p), bins


@pytest.mark.parametrize("steps", (3030, STEPS))
def test_overshoot_table(steps, tmp_path):
    """Steps above the peak (the ruling's early overshoot) are taken as given; the head and radius stay the recipe's;
    the mirror matches; a table beyond ELR_TABLE_MAX is refused."""
    t, bins = _os_table(tmp_path, steps)
    a0, h0, r0 = _paths(_cfg(steps), steps)
    a, h, r = _paths(_cfg(steps, t, "os"), steps)
    warm = int(sa.RECIPE_WARMUP * steps)
    s = np.arange(steps, dtype=np.float64)
    idx = np.minimum(((s[warm:] - warm) / (steps - warm) * M).astype(int), M - 1)
    np.testing.assert_allclose(a[warm:steps], np.asarray(bins)[idx], rtol=2e-7, atol=0)
    assert a[warm:steps].max() > 1.19
    np.testing.assert_array_equal(h, h0)
    np.testing.assert_array_equal(r, r0)
    table = sa.elt_table_from_env({"ELR_TABLE": t, "ELR_TABLE_SEQ": "os"})
    m = sa.elt_table_metrics(table, steps)
    np.testing.assert_allclose(a[:steps], sa.elt_table_paths(table, steps)["angle"], rtol=1e-5, atol=F32_TOL)
    assert m["elr_matrix_factor_at_0.05"] > 1.0
    with pytest.raises(ValueError):
        _cfg(steps, t, "toohigh").annealed_schedules(steps)


def test_wnmax_variant_labels_and_extras(tmp_path):
    from experiments.belay_loop import hlw_law

    assert hlw_law.training_c("d512") == C_HLW_D512
    opt, model = sa.VARIANTS["hyb-an-hlw-d512"]
    assert opt == sa.VARIANTS["hyb-an"][0] and model == (f"logit_mult={C_HLW_D512!r}",)
    assert model == sa.VARIANTS["nonsi-tld-hlw-d512"][1]
    assert "hyb-an-hlw-d512" in sa.HYB_WN_VARIANTS and sa.HLW_RUNG_VARIANTS["hyb-an-hlw-d512"] == "d512"
    label, extra = sa.ladder_label("hyb-an-hlw-d512", 1.0, 0.1, 0.05, STEPS, r0_mult=R0)
    l_an, e_an = sa.ladder_label("hyb-an", 1.0, 0.1, 0.05, STEPS, r0_mult=R0)
    assert extra == e_an and label == l_an.replace("hyb-an", "hyb-an-hlw-d512", 1)
    t, _ = _os_table(tmp_path, STEPS)
    e, suffix = sa.elt_table_extras(extra, sa.elt_table_from_env({"ELR_TABLE": t, "ELR_TABLE_SEQ": "os"}), STEPS)
    assert e == extra + (f"elr_table={t}", "elr_table_seq=os")


def test_wnmax_real_config(tmp_path):
    """hyb-an-hlw-d512 + a table differs from hyb-an only in logit_mult (model) and the table (optimizer)."""
    import dataclasses

    t, _ = _os_table(tmp_path, STEPS)
    label, extra = sa.ladder_label("hyb-an-hlw-d512", 1.0, 0.1, 0.05, STEPS, r0_mult=R0)
    e = sa.elt_table_extras(extra, sa.elt_table_from_env({"ELR_TABLE": t, "ELR_TABLE_SEQ": "os"}), STEPS)[0]
    try:
        c0, _ = sa.build_config("hyb-an", 172, STEPS, "elt-an", "/tmp/elt-an", "d512", extra)
        c1, _ = sa.build_config("hyb-an-hlw-d512", 172, STEPS, "elt-max", "/tmp/elt-max", "d512", e)
    except Exception as exc:  # noqa: BLE001 - building reads the eval sets' records from the caches
        pytest.skip(f"config build needs the data caches: {exc!r}")
    diff = {f.name for f in dataclasses.fields(c1.optimizer) if getattr(c1.optimizer, f.name) != getattr(c0.optimizer, f.name)}
    assert diff == {"elr_table", "elr_table_seq"}
    assert c1.optimizer.hyb_group2 == "swap_fallback"
    mdiff = {f.name for f in dataclasses.fields(c1.model) if getattr(c1.model, f.name) != getattr(c0.model, f.name)}
    assert mdiff == {"logit_mult"} and c1.model.logit_mult == C_HLW_D512


def check_wnmax_updates(table: str) -> None:
    """hyb-an's optimizer (swap_fallback) with the recipe table is hyb-an bitwise on the toy model; with the overshoot
    table its angle_lr follows the mirror and its learning_rate / head_lr / adam_lr are hyb-an's."""
    import equinox as eqx
    import jax
    import jax.numpy as jnp
    from jax.sharding import AxisType, Mesh

    from experiments.belay_loop.test_hyb import _HYB_A
    from experiments.grug.fast_track.model import Transformer
    from experiments.grug.fast_track.test_radial_muonh import _config, _optimizer
    from experiments.grug.fast_track.test_tld_anneal import _leaves

    total = 40
    an = {**_HYB_A, "hyb_group2": "swap_fallback", "warmup": sa.RECIPE_WARMUP, "min_lr_ratio": sa.RECIPE_FLOOR,
          "muonh_decay_power": sa.RECIPE_DECAY_POWER, "matrix_anneal_start": sa.tld_start(total)}  # fmt: skip
    mesh = Mesh(np.asarray(jax.devices()[:2]).reshape((1, 2, 1, 1)), ("replica_dcn", "data", "expert", "model"),
                axis_types=(AxisType.Explicit,) * 4)  # fmt: skip
    with jax.set_mesh(mesh):
        model = Transformer.init(_config(dense=True), key=jax.random.key(0))
    params = eqx.filter(model, eqx.is_array)
    cfgs = {"an": _optimizer(**an), "rec": _optimizer(**an, elr_table=table, elr_table_seq="recipe"),
            "os": _optimizer(**an, elr_table=table, elr_table_seq="os")}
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
    peak = cfgs["an"].learning_rate
    p = sa.elt_table_paths(sa.elt_table_from_env({"ELR_TABLE": table, "ELR_TABLE_SEQ": "os"}), total)
    for t in range(total):
        (h0, u0), (h1, u1), (h2, _) = (runs[k][t] for k in ("an", "rec", "os"))
        assert h1 == h0, t
        for k in u0:
            np.testing.assert_array_equal(np.asarray(u1[k]), np.asarray(u0[k]))
        for k in ("learning_rate", "head_lr", "adam_lr"):
            if k in h0:
                assert h2[k] == h0[k], (t, k)
        np.testing.assert_allclose(h2["angle_lr"] / peak, p["angle"][t], rtol=1e-6, atol=F32_TOL)
    print(f"hyb-an + recipe table = hyb-an bitwise over {total} toy updates; overshoot table angle follows the mirror")


def test_wnmax_updates(tmp_path):
    from pathlib import Path

    from levanter.testing.cpu_devices import run_on_cpu_devices

    t = tmp_path / "elt-wnmax-40.json"
    t.write_text(json.dumps({"N": 40, "sequences": {"recipe": {"matrix": "recipe", "head": "recipe"},
                                                    "os": {"matrix_bins": [1.2] * 3 + [1.1] * 3 + BINS[6:]}}}))
    run_on_cpu_devices(
        f"import sys; sys.path.insert(0, {str(Path(__file__).parent)!r}); "
        f"import test_elt as t; t.check_wnmax_updates({str(t)!r})",
        device_count=2,
    )
