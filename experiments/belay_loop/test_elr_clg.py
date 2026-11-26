# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Node clg (elr_clg.py): the read-only logger is bitwise the control (nonsi-tld and MuonC + tl-d), the measured
hypergradient and its statistics match a float64 reference, the closed loop's z follows its rule inside its clips and
scales every Muon matrix's angle (or MuonC's update) by exp(z), a replay of that z path is bitwise the closed loop,
and the labels, gate statistic and read tags are consistent."""

import dataclasses
import json
import math

import numpy as np
import pytest

from experiments.belay_loop import clg
from experiments.belay_loop import speedrun_arm

_NONSI_TLD = dict(radial_muonh="nonsi", head_anneal_power=2.0, matrix_anneal_power=2.0, matrix_anneal_continuous=True)
_MUONC_TLD = dict(muonw=True, muonc=True, muonw_lr_mult=1.0, muonw_matrix_weight_decay=0.2,
                  muonw_aux_weight_decay=0.05, head_anneal_power=2.0, matrix_anneal_power=2.0,
                  matrix_anneal_continuous=True)  # fmt: skip


def test_labels_and_sources():
    assert clg.clg_label_suffix("log") == "-clglog"
    assert clg.clg_label_suffix("clg") == "-clg"
    assert clg.clg_label_suffix("replay", 4) == "-clgrep4"
    with pytest.raises(ValueError):
        clg.clg_label_suffix("replay")
    assert [clg.source_seed(s) for s in clg.SEEDS] == [4, 5, 6, 3]
    assert clg.CLG_ENV_MODES == ("log", "clg", "replay")
    tags = clg.cell_tags()
    assert tags["control"][3] == "d512-nonsi-tld-m1-r1-i2.82843-clglog-s3-n3030"
    assert tags["perm"][3] == "d512-nonsi-tld-m1-r1-i2.82843-clgrep4-s3-n3030"
    assert tags["bar"][5] == "d512-muonc-tld-m1-w0.2-a0.05-x2.83-clglog-s5-n3030"
    assert tags["cclg"][6] == "d512-muonc-tld-m1-w0.2-a0.05-x2.83-clg-s6-n3030"


def _history(zse, n):
    return {"mode": "clg", "count": n, "num_steps": n, "n_measured": n, "h": [0.01] * n, "zse": zse,
            "s": [z / 20 for z in zse], "z": [0.0] * n, "frac": [1.0] * n}  # fmt: skip


def test_gate_statistic():
    n = 100
    # u = (k + 1) / n; the window 0.1-0.5 is k = 9..49
    zse = [0.0] * n
    for k in range(9, 50):
        zse[k] = 1.5
    g, sign, frac = clg.gate_statistic(_history(zse, n), n)
    assert g == pytest.approx(1.5) and sign == 1.0 and frac == 1.0
    zse[30] = 0.5  # one update below 1: the sustained minimum fails
    g, _, frac = clg.gate_statistic(_history(zse, n), n)
    assert g == pytest.approx(0.5) and frac < 1.0
    neg = [-v for v in zse]
    neg[30] = -1.2
    g, sign, _ = clg.gate_statistic(_history(neg, n), n)
    assert sign == -1.0 and g == pytest.approx(1.2)
    zse[20] = -2.0  # a sign change inside the window
    g, _, _ = clg.gate_statistic(_history(zse, n), n)
    assert g < 0
    metrics, state = clg.clg_metrics(_history([1.5] * n, n), n)
    assert metrics["clg_history_complete"] == 1.0 and metrics["clg_angle_area_ratio"] == pytest.approx(1.0)
    assert state["gradient_alignment"] == pytest.approx(0.01)
    assert clg.clg_metrics(None, n)[0] == {"clg_history_complete": 0.0}


def _slice_list(x):
    x = np.asarray(x, np.float64)
    return [x] if x.ndim == 2 else [x[i] for i in range(x.shape[0])]


def _reference_h(params, grads, prev_updates, labels, keys, tangent=True):
    """Float64: H = sum_i n_i h_i / sum_i n_i, h_i = -<g_i, e_i,prev> / |g_i| (tangent parts when ``tangent``)."""
    from experiments.grug.fast_track import elr_clg as ec

    num = den = 0.0
    for k in keys:
        if labels[k] not in ec.CLG_LABELS:
            continue
        for p, g, u in zip(_slice_list(params[k]), _slice_list(grads[k]), _slice_list(prev_updates[k]), strict=True):
            if tangent:
                ph = p / np.linalg.norm(p)
                g = g - np.sum(g * ph) * ph
                u = u - np.sum(u * ph) * ph
            if np.linalg.norm(u) <= ec.STEP_PRESENT * np.linalg.norm(p) or np.linalg.norm(g) == 0:
                continue
            h = -np.sum(g * u) / (np.linalg.norm(g) * np.linalg.norm(u))
            num += p.size * h
            den += p.size
    return num / den if den else None


def check_optimizer() -> None:
    import equinox as eqx
    import jax
    import jax.numpy as jnp
    from jax.sharding import AxisType, Mesh

    from experiments.grug.fast_track import elr_clg as ec
    from experiments.grug.fast_track.model import Transformer
    from experiments.grug.fast_track.test_radial_muonh import _config, _optimizer
    from experiments.grug.fast_track.test_tld_anneal import _leaves

    total, start = 24, 14
    ec.CLG_WARM, ec.CLG_GAIN = 3, 1.0  # the test's controller moves at once and hard, so the clips are exercised
    mesh = Mesh(np.asarray(jax.devices()[:2]).reshape((1, 2, 1, 1)), ("replica_dcn", "data", "expert", "model"),
                axis_types=(AxisType.Explicit,) * 4)  # fmt: skip
    with jax.set_mesh(mesh):
        model = Transformer.init(_config(dense=True), key=jax.random.key(0))
    params = eqx.filter(model, eqx.is_array)
    pleaves = {k: np.asarray(v) for k, v in _leaves(params).items()}

    for carrier, settings in (("wn", _NONSI_TLD), ("muonc", _MUONC_TLD)):
        base = dataclasses.replace(_optimizer(**settings, matrix_anneal_start=start), warmup=2)
        labels = _leaves(base.create_mask(params))
        keys = sorted(labels)
        muon = [k for k in keys if labels[k] in ec.CLG_LABELS]
        assert muon, carrier
        signal = {k: (i % 5) / 4.0 for i, k in enumerate(keys)}

        def grads_at(t, keys=keys, signal=signal):
            def g(path, p):
                k = jax.tree_util.keystr(path)
                noise = jax.random.normal(jax.random.fold_in(jax.random.key(7), t * 1000 + keys.index(k)), p.shape)
                return 0.01 * (signal[k] * jnp.sin(37.0 * p + 1.0) + noise.astype(p.dtype))

            return jax.tree_util.tree_map_with_path(g, params)

        def run(cfg):
            tx = cfg.build(total)
            with jax.set_mesh(mesh):
                state = jax.jit(tx.init)(params)
                update = jax.jit(tx.update)
                steps = []
                for t in range(total):
                    updates, state = update(grads[t], state, params)
                    steps.append(({k: float(v) for k, v in state.hyperparams.items()},
                                  {k: np.asarray(v) for k, v in _leaves(updates).items()}))  # fmt: skip
            return steps, state

        with jax.set_mesh(mesh):
            grads = [jax.jit(lambda t=t: grads_at(t))() for t in range(total)]
        gleaves = [{k: np.asarray(v) for k, v in _leaves(g).items()} for g in grads]
        control, _ = run(base)
        logged, log_state = run(dataclasses.replace(base, elr_clg="log"))
        closed, clg_state = run(dataclasses.replace(base, elr_clg="clg"))
        tangent = carrier == "wn"
        # (1) the logger is bitwise the control: every update and every hyperparameter
        for t in range(total):
            assert control[t][0] == logged[t][0], (carrier, t)
            for k in keys:
                assert np.array_equal(control[t][1][k], logged[t][1][k]), (carrier, t, k)
        # (2) the measured H against the float64 reference; the EMA statistics against their recursion
        st = ec.find_clg_states(log_state)[0]
        hist = np.asarray(jax.device_get(st.hist), np.float64)
        h_row, zse_row, s_row = (hist[ec.HIST_FIELDS.index(f)] for f in ("h", "zse", "s"))
        meas = hist[ec.HIST_FIELDS.index("measured")]
        assert meas[0] == 0.0 and np.sum(meas) >= total - 3, meas  # the lr = 0 warmup step leaves no direction
        a, m1, m2, w1, w2 = ec.CLG_ALPHA, 0.0, 0.0, 0.0, 0.0
        for t in range(1, total):
            ref = _reference_h(pleaves, gleaves[t], control[t - 1][1], labels, keys, tangent)
            if ref is None:
                assert meas[t] == 0.0, (carrier, t)
                continue
            assert meas[t] == 1.0 and abs(h_row[t] - ref) < 2e-5 + 1e-3 * abs(ref), (carrier, t, h_row[t], ref)
            hv = h_row[t]
            m1, m2, w1, w2 = (1 - a) * m1 + a * hv, (1 - a) * m2 + a * hv * hv, (1 - a) * w1 + a, (1 - a) ** 2 * w2 + a * a
            mean = m1 / w1
            sd = math.sqrt(max(m2 / w1 - mean * mean, 0.0))
            if sd > 1e-6:
                assert abs(s_row[t] - mean / sd) < 1e-3 * max(1.0, abs(mean / sd)), (carrier, t)
                assert abs(zse_row[t] - mean / (sd * math.sqrt(w2) / w1)) < 1e-3 * max(1.0, abs(zse_row[t])), (carrier, t)
        print(carrier, "H", h_row[1:6].tolist(), "zse", zse_row[-3:].tolist(), flush=True)
        # (3) the closed loop: z follows clip(z + gain s, -ln 2, -ln frac) from the warm count, and scales the angle
        cst = ec.find_clg_states(clg_state)[0]
        ch = np.asarray(jax.device_get(cst.hist), np.float64)
        zc, sc, fc = (ch[ec.HIST_FIELDS.index(f)] for f in ("z", "s", "frac"))
        np.testing.assert_array_equal(ch[ec.HIST_FIELDS.index("measured")], meas)
        z_prev, moved = 0.0, False
        for t in range(total):
            hi = max(-math.log(fc[t]), 0.0) if fc[t] > 0 else ec.CLG_Z_BIG
            n_meas = int(np.sum(meas[: t + 1]))
            expect = z_prev if n_meas < ec.CLG_WARM else min(max(z_prev + ec.CLG_GAIN * sc[t], ec.CLG_Z_MIN), hi)
            assert abs(zc[t] - expect) < 1e-5, (carrier, t, zc[t], expect)
            assert ec.CLG_Z_MIN - 1e-6 <= zc[t] <= hi + 1e-6
            z_prev = zc[t]
            moved |= abs(zc[t]) > 1e-3
            w = math.exp(zc[t])
            for k in keys:
                uc, ua = control[t][1][k], closed[t][1][k]
                if labels[k] not in ec.CLG_LABELS:
                    assert np.array_equal(uc, ua), (carrier, t, k)
                    continue
                if not tangent:
                    np.testing.assert_allclose(ua, uc.astype(np.float64) * w, rtol=2e-2, atol=1e-7)
                    continue
                for p, u0, u1 in zip(_slice_list(pleaves[k]), _slice_list(uc), _slice_list(ua), strict=True):
                    ang = []
                    for u in (u0, u1):
                        q = p + u
                        ph = p / np.linalg.norm(p)
                        along = float(np.sum(q * ph))
                        ang.append(math.atan2(float(np.linalg.norm(q - along * ph)), along))
                    if ang[0] > 1e-4:
                        assert abs(ang[1] / ang[0] - w) < 2e-2 * w, (carrier, t, k, ang, w)
        assert moved, f"{carrier}: the closed loop never moved z"
        assert np.any(np.abs(zc - ec.CLG_Z_MIN) < 1e-6) or np.any(np.abs(zc) > 0.05), zc
        # (4) the replay of that z path (through its history file) is bitwise the closed loop
        import tempfile

        data = ec.history_dict(cst, "clg", "tangent" if tangent else "full")
        assert data["count"] == total and len(data["z"]) == total
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
            json.dump(data, f)
        np.testing.assert_array_equal(ec.load_replay(f.name, total), np.asarray(data["z"], np.float32))
        replayed, rep_state = run(dataclasses.replace(base, elr_clg="replay", elr_clg_replay=f.name))
        bitwise = True
        for t in range(total):
            for k in keys:
                np.testing.assert_allclose(replayed[t][1][k], closed[t][1][k], rtol=1e-6, atol=1e-9)
                bitwise &= bool(np.array_equal(closed[t][1][k], replayed[t][1][k]))
        print(carrier, "replay bitwise the closed loop:", bitwise, flush=True)
        rz = np.asarray(jax.device_get(ec.find_clg_states(rep_state)[0].hist))[ec.HIST_FIELDS.index("z")]
        np.testing.assert_array_equal(rz, ch[ec.HIST_FIELDS.index("z")].astype(np.float32))
        with pytest.raises(ValueError):
            ec.load_replay(f.name, total + 1)
        metrics, _ = clg.clg_metrics(json.loads(json.dumps(data)), total)
        assert metrics["clg_history_complete"] == 1.0
        print(carrier, "z path", np.round(zc, 4).tolist(), "area", metrics.get("clg_angle_area_ratio"), flush=True)


@pytest.mark.timeout(3600)
def test_optimizer():
    from pathlib import Path

    from levanter.testing.cpu_devices import run_on_cpu_devices

    run_on_cpu_devices(
        f"import sys; sys.path.insert(0, {str(Path(__file__).parent)!r}); "
        "import test_elr_clg as t; t.check_optimizer()",
        device_count=2,
    )


def test_validation():
    from experiments.grug.fast_track.test_radial_muonh import _optimizer

    with pytest.raises(ValueError):
        _optimizer(**_NONSI_TLD, elr_clg="bogus")
    with pytest.raises(ValueError):
        _optimizer(**_NONSI_TLD, elr_clg="replay")  # no source
    with pytest.raises(ValueError):
        _optimizer(**_NONSI_TLD, elr_clg_replay="x.json")  # source without replay
    with pytest.raises(ValueError):
        _optimizer(**_NONSI_TLD, elr_clg="clg", angle_alloc="sig")
    assert _optimizer(**_NONSI_TLD).elr_clg is None
    assert _optimizer(**_NONSI_TLD, elr_clg="log").elr_clg_geometry == "tangent"
    assert _optimizer(**_MUONC_TLD, elr_clg="log").elr_clg_geometry == "full"
    assert "nonsi-tld" in speedrun_arm.NONSI_TLD_VARIANTS and "muonc-tld" in speedrun_arm.LMCA_VARIANTS
