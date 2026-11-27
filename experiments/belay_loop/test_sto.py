# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Node sto: the c-bar hook (experiments/grug/fast_track/update_cos.py) equals its float64 definition and logs on the
real toy optimizer; the overshoot tables are the registered family (s = 1 is elt's opt-fp exactly, first bin = s) and
the optimizer realizes them; the spike rule, the per-arm report and the registered edge rule on synthetic data."""

import json
import math
from pathlib import Path

import numpy as np
import pytest

from experiments.belay_loop import sto

pytestmark = pytest.mark.timeout(1800)
ROOT = Path(__file__).resolve().parents[2]


def test_cosines_match_definition():
    from experiments.grug.fast_track.update_cos import _cosines, slice_cosines_numpy

    rng = np.random.default_rng(0)
    for shape in ((64, 32), (4, 64, 32)):
        w0 = rng.standard_normal(shape).astype(np.float32)
        d = rng.standard_normal(shape).astype(np.float32)
        for rho in (0.9, 0.0, -0.5):  # second step correlated with the first by rho
            e = rho * d + math.sqrt(1 - rho * rho) * rng.standard_normal(shape).astype(np.float32)
            w1 = w0 + 3e-3 * d
            w2 = (w1 + 3e-3 * e) * 1.3  # a radius change does not count
            (cos, n1), = [tuple(np.asarray(x).reshape(-1) for x in pair) for pair in _cosines([w0], [w1], [w2])]
            want = slice_cosines_numpy(w0, w1, w2)
            np.testing.assert_allclose(cos, want, atol=2e-3)
            assert cos.size == (1 if len(shape) == 2 else shape[0])
            assert np.all(np.abs(np.mean(cos) - rho) < 0.15), (rho, cos)
            assert np.all(n1 > 0)


def check_cbar_hook() -> None:
    """Toy dense model, nonsi + tl-d optimizer, 25 real updates on two CPU devices."""
    from types import SimpleNamespace

    import equinox as eqx
    import jax
    import jax.numpy as jnp
    import levanter.tracker
    from jax.sharding import AxisType, Mesh

    from experiments.grug.fast_track import update_cos
    from experiments.grug.fast_track.model import Transformer
    from experiments.grug.fast_track.test_radial_muonh import _config, _optimizer
    from experiments.grug.fast_track.test_tld_anneal import _leaves

    logged: list = []
    levanter.tracker.log = lambda metrics, step=None, **kw: logged.append((step, dict(metrics)))
    total, every = 25, 10
    mesh = Mesh(np.asarray(jax.devices()[:2]).reshape((1, 2, 1, 1)), ("replica_dcn", "data", "expert", "model"),
                axis_types=(AxisType.Explicit,) * 4)  # fmt: skip
    cfg = _optimizer(radial_muonh="nonsi", head_anneal_power=2.0, matrix_anneal_power=2.0, matrix_anneal_start=15)
    with jax.set_mesh(mesh):
        model = Transformer.init(_config(dense=True), key=jax.random.key(0))
        params = eqx.filter(model, eqx.is_array)
        tx = cfg.build(total)
        state = jax.jit(tx.init)(params)
        update = jax.jit(tx.update)
        grad_of = jax.jit(lambda ps, t: jax.tree.map(lambda p: 0.01 * jnp.sin(37.0 * p + 0.1 * t), ps))
        hook = update_cos.make_update_cos_hook(cfg, every)
        history = {0: _leaves(params)}
        for t in range(total):
            updates, state = update(grad_of(params, float(t)), state, params)
            params = eqx.apply_updates(params, updates)
            history[t + 1] = _leaves(params)
            hook(SimpleNamespace(state=SimpleNamespace(model=params, opt_state=state), next_step=t + 1, step=t))
    rows = [(s, m) for s, m in logged if "cbar/hidden" in m]
    assert [s for s, _ in rows] == [11, 21], [s for s, _ in rows]
    labels = _leaves(cfg.create_mask(params))
    keys = [k for k, lab in labels.items() if lab in update_cos.ANGLE_LABELS and lab != update_cos.HEAD_LABEL]
    assert keys
    want = np.concatenate([update_cos.slice_cosines_numpy(*(np.asarray(history[t][k]) for t in (20, 21, 22)))
                           for k in keys])  # fmt: skip
    got = rows[1][1]
    np.testing.assert_allclose(got["cbar/hidden"], float(np.mean(want)), atol=5e-3)
    assert -1.0 <= got["cbar/hidden"] <= 1.0 and "cbar/head" in got and got["cbar/step_angle_hidden"] > 0
    assert any(k.startswith("cbar/fam/") for k in got)
    print("cbar hook rows:", rows)


def test_cbar_hook():
    from levanter.testing.cpu_devices import run_on_cpu_devices

    run_on_cpu_devices(
        f"import sys; sys.path.insert(0, {str(Path(__file__).parent)!r}); "
        "import test_sto as t; t.check_cbar_hook()",
        device_count=2,
    )


def test_recorder_keeps_cbar():
    from experiments.belay_loop import speedrun_arm as sa

    r = sa.Recorder()

    class T:
        run = None

    r.record(T(), {"cbar/hidden": 0.8, "cbar/fam/x.w": 0.7}, 11)
    assert r.series["cbar/hidden"] == {11: 0.8} and r.series["cbar/fam/x.w"] == {11: 0.7}
    assert not r.eval


def test_table_is_registered_family():
    from experiments.belay_loop import speedrun_arm as sa

    table = json.loads((ROOT / sto.STO_TABLE).read_text())
    assert table == json.loads(json.dumps(sto.build_table(ROOT)))
    elt = json.loads((ROOT / sto.ELT_TABLE).read_text())["sequences"]
    assert table["sequences"]["sto-s1.00"]["matrix_bins"] == elt["opt-fp"]["matrix_bins"]
    np.testing.assert_allclose(table["sequences"]["sto-s2.00"]["matrix_bins"], elt["opt-os"]["matrix_bins"], atol=1e-15)
    for s in sto.GRID:
        name = sto.seq_name(s)
        assert table["sequences"][name]["matrix_bins"][0] == pytest.approx(s, abs=1e-12)
        env = {"ELR_TABLE": sto.STO_TABLE, "ELR_TABLE_SEQ": name}
        t = sa.elt_table_from_env(env)
        extra, suffix = sa.elt_table_extras((), t, sto.N_STEPS)
        assert f"elr_table_seq={name}" in extra and suffix.startswith(f"-t{name}-")
        p = sa.elt_table_paths(t, sto.N_STEPS)
        w = p["warmup_steps"]
        assert w == sto.warmup_steps() == 107
        assert p["angle"][w] == pytest.approx(s) and p["angle"][329] == pytest.approx(s)
        assert sto.s_of({"opt_extra": list(extra)}) == s


@pytest.mark.parametrize("s", (1.0, 2.28, 4.0))
def test_optimizer_realizes_table(s):
    from experiments.belay_loop.test_elt import _cfg, _paths

    a, h, r = _paths(_cfg(sto.N_STEPS, sto.STO_TABLE, sto.seq_name(s)), sto.N_STEPS)
    a0, h0, r0 = _paths(_cfg(sto.N_STEPS), sto.N_STEPS)
    np.testing.assert_allclose(a[107:330], s, rtol=1e-6)
    np.testing.assert_array_equal(a[:107], a0[:107])
    np.testing.assert_array_equal(h, h0)
    np.testing.assert_array_equal(r, r0)


def _summary(s, seed, cbar_bin0, spikes=(), val=3.2, hw="H100", rng=None):
    rng = rng or np.random.default_rng(seed)
    loss = {t: 4.0 * math.exp(-t / 400) + 2.3 + 0.01 * rng.standard_normal() for t in range(sto.STOP)}
    for t in spikes:
        loss[t] += 0.5
    cbar = {}
    for t in range(1, sto.STOP, 10):
        b = sto.bin_of(t)
        cbar[t] = 0.9 if b is None else (cbar_bin0 if b == 0 else 0.8)
    extra = [] if s is None else [f"elr_table_seq={sto.seq_name(s)}"]
    return {"series_full": {"cbar/hidden": {str(k): v for k, v in cbar.items()},
                            "cbar/step_angle_hidden": {str(k): 0.002 * (s or 1) for k in cbar}},
            "train_loss_by_step": {str(k): v for k, v in loss.items()}, "stop_after_steps": sto.STOP,
            "paloma_macro_loss": val, "opt_extra": extra, "seed": seed, "hardware": hw, "tokens_per_second": 1.0}


def test_spike_rule():
    rng = np.random.default_rng(1)
    loss = {t: 3.0 - 1e-4 * t + 0.01 * rng.standard_normal() for t in range(1000)}
    base, _ = sto.spike_steps(loss, 157, 1000)
    loss[600] += 0.3
    got, z = sto.spike_steps(loss, 157, 1000)
    assert 600 in got and z > 10 and len(got) <= len(base) + 1
    loss[700] = float("nan")
    assert 700 in sto.spike_steps(loss, 157, 1000)[0]


def test_arm_report_and_edge():
    m, st = sto.arm_report(_summary(1.52, 3, 0.7, spikes=(900,)))
    assert m["cbar_bin0"] == pytest.approx(0.7) and m["cbar_bin1"] == pytest.approx(0.8)
    assert m["spike_count"] >= 1 and 900 in st["spike_steps"] and m["sto_s"] == 1.52
    assert "train_loss_1500_1599" in m and m["validation_loss_at_stop"] == 3.2
    with pytest.raises(RuntimeError):
        sto.arm_report({**_summary(1.0, 3, 0.7), "series_full": {}})
    # c-bar(s): 0.80 at s = 1 (c* = 0.70), crosses between 1.52 (0.74) and 2.0 (0.66): edge = 1.52 + 0.48 * 0.5
    levels = {1.0: 0.80, 1.25: 0.78, 1.52: 0.74, 2.0: 0.66, 2.28: 0.6}
    arms = []
    for s, c in levels.items():
        for seed in (3, 4):
            summ = _summary(s, seed, c, spikes=(1200,) if s >= 2.0 else ())
            mm, ss = sto.arm_report(summ)
            arms.append({"s": s, "seed": seed, "m": mm, "spikes": ss["spike_steps"]})
    res = sto.block_read(arms)
    assert res["c_star"] == pytest.approx(0.70)
    assert res["edge_s"] == pytest.approx(1.76)
    assert res["spike_onset_s"] == 2.0 and res["edge_in_range"] == 0.0
    assert res["step_angle_ratio_vs_s1/s2.28"] == pytest.approx(2.28)
    flat = [{**a, "m": {**a["m"], "cbar_bin0": 0.8}} for a in arms]
    assert sto.block_read(flat)["edge_s"] == sto.NOT_FOUND
    low = {1.0: 0.80, 1.25: 0.75, 1.52: 0.65}
    arms2 = [a for a in arms if a["s"] in low]
    for a in arms2:
        a["m"] = {**a["m"], "cbar_bin0": low[a["s"]]}
    r2 = sto.block_read(arms2)
    assert r2["edge_s"] == pytest.approx(1.25 + 0.27 * 0.5) and r2["edge_in_range"] == 1.0
