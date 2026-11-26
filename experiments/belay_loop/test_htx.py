# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Node htx (angle_path.py): the logger is bitwise the run it logs (MuonC + tl-d and nonsi-tld) and keeps each Muon
slice's exact per-update geometric angle; its history file round-trips; a nonsi-tld replay of a MuonC log puts every
slice on the logged angle (measured from the parameters before and after each real update, float64) with the radius
change of its own step; mismatched or incomplete sources are refused; the rotation keeps |W + u| exactly."""

import dataclasses
import math

import numpy as np
import pytest

_NONSI_TLD = dict(radial_muonh="nonsi", head_anneal_power=2.0, matrix_anneal_power=2.0, matrix_anneal_continuous=True)
_MUONC_TLD = dict(muonw=True, muonc=True, muonw_lr_mult=1.0, muonw_matrix_weight_decay=0.2,
                  muonw_aux_weight_decay=0.05, head_anneal_power=2.0, matrix_anneal_power=2.0,
                  matrix_anneal_continuous=True)  # fmt: skip
FLOOR = 1e-5


def _slices(x):
    x = np.asarray(x, np.float64)
    return [x] if x.ndim == 2 else [x[i] for i in range(x.shape[0])]


def _angle64(a, b) -> float:
    ph = a / np.linalg.norm(a)
    along = float(np.sum(b * ph))
    return math.atan2(float(np.linalg.norm(b - along * ph)), along)


def test_rotation_keeps_radius_and_hits_angle():
    import jax.numpy as jnp

    from experiments.grug.fast_track.angle_alloc import tangent_parts
    from experiments.grug.fast_track.angle_path import rotate_to

    rng = np.random.default_rng(3)
    for shape in ((24, 16), (3, 8, 12)):
        p = rng.standard_normal(shape).astype(np.float32)
        u = (0.02 * rng.standard_normal(shape) - 0.01 * p).astype(np.float32)  # tangent part plus an inward pull
        n = 1 if len(shape) == 2 else shape[0]
        phi = np.linspace(1e-4, 0.05, n).astype(np.float32).reshape((n, 1, 1)[: len(shape)] if n > 1 else (1, 1))
        q = tangent_parts(jnp.asarray(p), jnp.asarray(u))
        out = np.asarray(rotate_to(jnp.asarray(p), jnp.asarray(u), jnp.asarray(phi), q), np.float64)
        for i, (a, du, dn) in enumerate(zip(_slices(p), _slices(u), _slices(out), strict=True)):
            want = float(np.asarray(phi).reshape(-1)[i])
            assert abs(_angle64(a, a + dn) - want) < 1e-4 * want + 2e-7, (shape, i)
            assert abs(np.linalg.norm(a + dn) / np.linalg.norm(a + du) - 1) < 2e-6, (shape, i)
            # direction in the tangent plane is the step's own
            ph = a / np.linalg.norm(a)
            t_in, t_out = du - np.sum(du * ph) * ph, dn - np.sum(dn * ph) * ph
            cos = np.sum(t_in * t_out) / (np.linalg.norm(t_in) * np.linalg.norm(t_out))
            assert cos > 1 - 1e-5, (shape, i, cos)


def check_optimizer(tmp: str) -> None:
    from types import SimpleNamespace

    import equinox as eqx
    import jax
    import jax.numpy as jnp
    import levanter.tracker
    from jax.sharding import AxisType, Mesh

    from experiments.grug.fast_track import angle_path as ap
    from experiments.grug.fast_track import angle_path_io as io
    from experiments.grug.fast_track.model import Transformer
    from experiments.grug.fast_track.test_radial_muonh import _config, _optimizer
    from experiments.grug.fast_track.test_tld_anneal import _leaves

    levanter.tracker.log = lambda metrics, step=None, **kw: None
    total, start = 24, 14
    mesh = Mesh(np.asarray(jax.devices()[:2]).reshape((1, 2, 1, 1)), ("replica_dcn", "data", "expert", "model"),
                axis_types=(AxisType.Explicit,) * 4)  # fmt: skip
    with jax.set_mesh(mesh):
        model = Transformer.init(_config(dense=True), key=jax.random.key(0))
    params0 = eqx.filter(model, eqx.is_array)

    def run(cfg, url=None):
        """``total`` real updates (params move); per update the updates and params before/after; optional hook."""
        tx = cfg.build(total)
        hook = None if url is None else ap.make_path_hook(cfg, url, total, every=5, write_every=10)
        steps = []
        with jax.set_mesh(mesh):
            params = params0
            state = jax.jit(tx.init)(params)
            update = jax.jit(tx.update)
            grad_of = jax.jit(lambda ps, t: jax.tree.map(lambda p: 0.01 * jnp.sin(37.0 * p + t) + 0.002 * p, ps))
            for t in range(total):
                updates, state = update(grad_of(params, float(t)), state, params)
                before = {k: np.asarray(v) for k, v in _leaves(params).items()}
                params = eqx.apply_updates(params, updates)
                steps.append(({k: np.asarray(v) for k, v in _leaves(updates).items()}, before,
                              {k: np.asarray(v) for k, v in _leaves(params).items()}))  # fmt: skip
                if hook is not None:
                    hook(SimpleNamespace(state=SimpleNamespace(model=params, opt_state=state), next_step=t + 1, step=t))
        return steps, state

    sources = {}
    for carrier, settings in (("muonc", _MUONC_TLD), ("wn", _NONSI_TLD)):
        base = dataclasses.replace(_optimizer(**settings, matrix_anneal_start=start), warmup=2)
        labels = _leaves(base.create_mask(params0))
        muon = [k for k, lab in labels.items() if lab in io.PATH_LABELS]
        assert muon, carrier
        control, _ = run(base)
        url = f"{tmp}/apath-{carrier}.npz,{tmp}/mirror-{carrier}.npz"
        logged, log_state = run(dataclasses.replace(base, angle_path="log"), url)
        # (1) the logger is bitwise the control: every update and every parameter
        for t in range(total):
            for k in labels:
                assert np.array_equal(control[t][0][k], logged[t][0][k]), (carrier, t, k)
                assert np.array_equal(control[t][2][k], logged[t][2][k]), (carrier, t, k)
        # (2) the history: each slice's logged angle against the float64 angle between W_t and W_t+1
        st = ap.find_path_states(log_state)[0]
        assert int(st.count) == total
        hist = np.asarray(jax.device_get(st.hist), np.float64)
        layout = ap.slice_layout(params0, base.create_mask(params0))
        assert [k for k, _ in layout] == muon, (carrier, [k for k, _ in layout], muon)
        worst, n = 0.0, 0
        for t in range(total):
            col = 0
            for k, ns in layout:
                for i, (a, b) in enumerate(zip(_slices(logged[t][1][k]), _slices(logged[t][2][k]), strict=True)):
                    want, got = _angle64(a, b), hist[0, t, col + i]
                    if want > FLOOR:  # float32 parameters: allow ~3e-7 rad of rounding on top of 2e-3 relative
                        worst = max(worst, max(abs(got - want) - 3e-7, 0.0) / want)
                        n += 1
                    else:
                        assert got < 10 * FLOOR, (carrier, t, k, got, want)
                col += ns
        assert n > total * len(muon) // 2 and worst < 2e-3, (carrier, n, worst)
        np.testing.assert_array_equal(hist[0], hist[1])  # log: applied = inner
        # (3) the history file round-trips (both copies) and is a valid source
        for one in url.split(","):
            data = io.read_npz(one)
            assert str(data["mode"]) == "log" and int(data["count"]) == total
            np.testing.assert_array_equal(data["angle"], hist[0].astype(np.float32))
            assert [str(k) for k in data["keys"]] == muon and int(np.sum(data["nslices"])) == hist.shape[2]
        sources[carrier] = url.split(",")[1]
        table = ap.load_source(sources[carrier], total)
        assert sorted(table) == sorted(muon)
        with pytest.raises(ValueError):
            io.read_source(sources[carrier], total + 1)
        print(carrier, "log ok: worst rel", worst, "over", n, "slice-updates; slices", hist.shape[2], flush=True)
    # the two carriers log the same slices in the same order
    a, b = io.read_npz(sources["muonc"]), io.read_npz(sources["wn"])
    assert a["keys"].tolist() == b["keys"].tolist() and a["nslices"].tolist() == b["nslices"].tolist()

    # (4) replay: nonsi-tld on MuonC's logged angles, measured from the parameters (float64)
    wn = dataclasses.replace(_optimizer(**_NONSI_TLD, matrix_anneal_start=start), warmup=2)
    rep_url = f"{tmp}/apath-replay.npz"
    replayed, rep_state = run(dataclasses.replace(wn, angle_path="replay", angle_path_source=sources["muonc"]), rep_url)
    src = io.per_leaf(io.read_npz(sources["muonc"]), "angle")
    labels = _leaves(wn.create_mask(params0))
    worst, n, radius_worst = 0.0, 0, 0.0
    for t in range(total):
        for k, lab in labels.items():
            if lab not in io.PATH_LABELS:
                continue
            for i, (a, b) in enumerate(zip(_slices(replayed[t][1][k]), _slices(replayed[t][2][k]), strict=True)):
                want = float(src[k][t, i])
                got = _angle64(a, b)
                if want > FLOOR:
                    worst = max(worst, max(abs(got - want) - 3e-7, 0.0) / want)
                    n += 1
                if lab == "muonh":  # frozen-radius (scale-invariant) slices stay on their sphere
                    radius_worst = max(radius_worst, abs(np.linalg.norm(b) / np.linalg.norm(a) - 1))
    assert n > 0 and worst < 2e-3, (n, worst)
    assert radius_worst < 1e-5, radius_worst
    rst = ap.find_path_states(rep_state)[0]
    rh = np.asarray(jax.device_get(rst.hist), np.float64)
    assert int(rst.nodir) > 0  # the lr = 0 first update has no tangent direction: kept as is, and counted
    rdata = io.read_npz(rep_url)
    assert str(rdata["mode"]) == "replay" and str(rdata["source"]) == sources["muonc"]
    # in-state applied angle equals the source angle; the inner (WN's own) angle differs from it
    s_all = io.read_npz(sources["muonc"])["angle"].astype(np.float64)
    m = s_all > FLOOR
    assert np.max(np.abs(rh[0][m] / s_all[m] - 1)) < 2e-3
    assert np.max(np.abs(rh[1][m] / s_all[m] - 1)) > 0.05
    print("replay ok: worst rel", worst, "over", n, "; sphere radius drift", radius_worst, "; nodir", int(rst.nodir),
          flush=True)
    # (5) a source whose slices differ is refused
    bad = io.read_npz(sources["muonc"])
    keep = np.asarray([0] * int(bad["nslices"][0]) + [1] * int(np.sum(bad["nslices"][1:])), bool)
    bad = {**bad, "keys": bad["keys"][1:], "nslices": bad["nslices"][1:], "names": bad["names"][1:],
           "angle": bad["angle"][:, keep], "inner_angle": bad["inner_angle"][:, keep], "radial": bad["radial"][:, keep]}
    io.write_npz([f"{tmp}/bad.npz"], bad)
    with pytest.raises(ValueError):
        cfg = dataclasses.replace(wn, angle_path="replay", angle_path_source=f"{tmp}/bad.npz")
        with jax.set_mesh(mesh):
            tx = cfg.build(total)
            jax.jit(tx.update)(params0, jax.jit(tx.init)(params0), params0)


@pytest.mark.timeout(3600)
def test_optimizer(tmp_path):
    from pathlib import Path

    from levanter.testing.cpu_devices import run_on_cpu_devices

    run_on_cpu_devices(
        f"import sys; sys.path.insert(0, {str(Path(__file__).parent)!r}); "
        f"import test_htx as t; t.check_optimizer({str(tmp_path)!r})",
        device_count=2,
    )


def test_validation():
    from experiments.grug.fast_track.test_radial_muonh import _optimizer

    with pytest.raises(ValueError):
        _optimizer(**_NONSI_TLD, angle_path="bogus")
    with pytest.raises(ValueError):
        _optimizer(**_NONSI_TLD, angle_path="replay")  # no source
    with pytest.raises(ValueError):
        _optimizer(**_NONSI_TLD, angle_path_source="x.npz")  # source without replay
    with pytest.raises(ValueError):
        _optimizer(**_MUONC_TLD, angle_path="replay", angle_path_source="x.npz")  # MuonC has no sphere step
    with pytest.raises(ValueError):
        _optimizer(**_NONSI_TLD, angle_path="log", elr_clg="log")
    with pytest.raises(ValueError):
        _optimizer(**_NONSI_TLD, angle_path="log", angle_alloc="one")
    assert _optimizer(**_MUONC_TLD, angle_path="log").angle_path == "log"
    assert _optimizer(**_NONSI_TLD).angle_path is None


def test_tags():
    from experiments.belay_loop import htx

    tags = htx.cell_tags((0, 3))
    assert tags["bar"][0] == "d512-muonc-tld-m1-w0.2-a0.05-x2.83-aplog-s0-n3030"
    assert tags["replay"][3] == "d512-nonsi-tld-m1-r1-i2.82843-aprep-s3-n3030"
    assert tags["control"][3] == "d512-nonsi-tld-m1-r1-i2.82843-aplog-s3-n3030"
    assert htx.source_url(3).endswith("-apath/apath-d512-muonc-tld-m1-w0.2-a0.05-x2.83-aplog-s3-n3030.npz")
    assert htx.plain_tags((1,))["bar"][1] == "d512-muonc-tld-m1-w0.2-a0.05-x2.83-s1-n3030"
