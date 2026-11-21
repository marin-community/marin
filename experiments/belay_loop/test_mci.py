# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Node mci: MuonC's starting-size flags (validation, the init path through train.py's ``initial_state``), the arms'
tags and commands, the norm-path timing and the read on synthetic index entries (no training, no store)."""

import json
import math
import sys
from pathlib import Path

import pytest

from experiments.belay_loop import mci

_MUONC = dict(muonw=True, muonc=True, muonw_matrix_weight_decay=0.2, muonw_aux_weight_decay=0.05)


def test_validation_and_identity():
    from experiments.grug.fast_track.test_radial_muonh import _optimizer

    with pytest.raises(ValueError):
        _optimizer(muonw_init_mult=2.0)  # needs muonw
    with pytest.raises(ValueError):
        _optimizer(muonw_init_law=True)  # needs muonw
    with pytest.raises(ValueError):
        _optimizer(**_MUONC, muonw_init_mult=0.0)
    with pytest.raises(ValueError):
        _optimizer(**_MUONC, muonw_init_mult=2.0, muonw_init_law=True)
    with pytest.raises(ValueError):
        _optimizer(**{**_MUONC, "muonw_matrix_weight_decay": 0.0}, muonw_init_law=True)
    marker = object()
    assert _optimizer(**_MUONC).scale_initial_params(marker) is marker  # identity at the defaults
    cfg = _optimizer(**_MUONC, muonw_init_law=True)
    want = math.sqrt(39.0 * cfg.learning_rate * cfg.muonw_lr_mult / (2 * 0.2))
    assert math.isclose(cfg.muonw_law_kappa, want, rel_tol=1e-12)
    assert math.isclose(cfg.muonw_law_r0((64, 32)), want * math.sqrt(32 * 1.0), rel_tol=1e-12)
    assert math.isclose(cfg.muonw_law_r0((3, 32, 64)), want * math.sqrt(32 * 2.0), rel_tol=1e-12)


def check_mci_init() -> None:
    """Through ``initial_state`` (a training arm's path): x m multiplies every ``muonh`` / ``kda_beta`` leaf by m, the
    law rescales each of their slices to kappa |U_slice|_typ, and every other leaf (head, Adam groups) is bit for bit
    the default's; explicit m = 1 is the default bit for bit; routing unchanged."""
    import dataclasses

    import equinox as eqx
    import jax
    import jmp
    import numpy as np
    from jax.sharding import AxisType, Mesh

    from experiments.grug.fast_track.test_radial_muonh import _config, _optimizer
    from experiments.grug.fast_track.test_tld_anneal import _leaves
    from experiments.grug.fast_track.train import initial_state

    mesh = Mesh(np.asarray(jax.devices()[:2]).reshape((1, 2, 1, 1)), ("replica_dcn", "data", "expert", "model"),
                axis_types=(AxisType.Explicit,) * 4)  # fmt: skip
    cfg = _config(dense=True)
    mp = jmp.get_policy("params=float32,compute=float32,output=float32")
    base = dataclasses.replace(_optimizer(**_MUONC), head_anneal_power=2.0, matrix_anneal_power=2.0,
                               matrix_anneal_start=8)  # fmt: skip
    cells = {"default": base, "x1": dataclasses.replace(base, muonw_init_mult=1.0),
             "x2.83": dataclasses.replace(base, muonw_init_mult=mci.R0),
             "law": dataclasses.replace(base, muonw_init_law=True)}  # fmt: skip
    params, shapes = {}, {}
    with jax.set_mesh(mesh):
        for name, opt in cells.items():
            tx = opt.build(100)
            state = jax.jit(lambda key, tx=tx, opt=opt: initial_state(
                cfg, optimizer=tx, mp=mp, key=key, param_transform=opt.scale_initial_params))(jax.random.key(0))
            p = eqx.filter(state.params, eqx.is_array)
            if name == "default":
                labels = _leaves(opt.create_mask(p))
            assert _leaves(opt.create_mask(p)) == labels, f"routing changed in {name}"
            params[name] = {k: np.asarray(v) for k, v in _leaves(p).items()}
            shapes = {k: v.shape for k, v in params[name].items()}
    groups = set(labels.values())
    assert {"muonh", "kda_beta", "adamh", "adam"} <= groups or {"muonh", "adamh", "adam"} <= groups, sorted(groups)
    seen: dict = {}
    for name in ("x1", "x2.83", "law"):
        for k, label in labels.items():
            old, new = params["default"][k], params[name][k]
            if name != "x1" and label in ("muonh", "kda_beta"):
                if name == "x2.83":
                    np.testing.assert_allclose(new, old * np.float32(mci.R0), rtol=2e-7, atol=0, err_msg=k)
                else:
                    axes = (0, 1) if new.ndim == 2 else tuple(range(1, new.ndim))
                    norms = np.sqrt(np.sum(np.square(new.astype(np.float64)), axis=axes)).reshape(-1)
                    want = cells["law"].muonw_law_r0(shapes[k])
                    assert np.max(np.abs(norms / want - 1)) < 1e-5, (k, norms[:3], want)
                    # direction kept: the rescaled slice is parallel to the default slice
                    rows = 1 if new.ndim == 2 else new.shape[0]  # one slice per layer of a stack
                    o = old.astype(np.float64).reshape(rows, -1)
                    n = new.astype(np.float64).reshape(rows, -1)
                    cos = np.sum(o * n, axis=1) / (np.linalg.norm(o, axis=1) * np.linalg.norm(n, axis=1))
                    assert np.min(cos) > 1 - 1e-6, (k, cos)
                seen.setdefault(f"{name}:scaled:{label}", set()).add(k)
            else:
                np.testing.assert_array_equal(new, old, err_msg=f"{name} changed {label} leaf {k}")
                seen.setdefault(f"{name}:kept:{label}", set()).add(k)
    print("mci init: leaves per group:", {k: len(v) for k, v in sorted(seen.items())})
    for key in ("x2.83:scaled:muonh", "law:scaled:muonh", "x2.83:kept:adamh", "law:kept:adam", "x1:kept:muonh"):
        assert seen.get(key), (key, sorted(seen))


@pytest.mark.timeout(1800)
def test_mci_init_path():
    from levanter.testing.cpu_devices import run_on_cpu_devices

    run_on_cpu_devices(
        f"import sys; sys.path.insert(0, {str(Path(__file__).parent)!r}); import test_mci as t; t.check_mci_init()",
        device_count=2,
    )


def test_tags_and_commands():
    assert mci.own_tag("speedrun", "mc_x1", 0) == "d512-muonc-tld-m1-w0.2-a0.05-s0-n3030"
    assert mci.own_tag("speedrun", "mc_x1", 0) == mci.lst_tag("speedrun", "mc_c1", 0)
    assert mci.own_tag("speedrun", "mc_x283", 2) == "d512-muonc-tld-m1-w0.2-a0.05-x2.83-s2-n3030"
    assert mci.own_tag("speedrun", "mc_xlaw", 5) == "d512-muonc-tld-m1-w0.2-a0.05-xlaw-s5-n3030"
    assert mci.own_tag("d512", "mc_x283", 7) == "d512-muonc-tld-m1-w0.2-a0.05-x2.83-s7"
    assert mci.lst_tag("d512", "wn_s", 3) == "d512-nonsi-tld-lgt-m1-r1-i2.82843-s3"
    cmd = mci.arm_command("speedrun", "mc_x283", 4)
    assert "index-mci-gb200" in cmd and "--num-steps 3030" in cmd and "--mc-init-mult 2.8284271247461903" in cmd
    assert "--matrix-wd 0.2" in cmd and "--aux-wd 0.05" in cmd and "--seed 4" in cmd and "PSN_SLICE_NORMS=1" in cmd
    cmd = mci.arm_command("d512", "mc_x1", 8)
    assert "index-mci-h100" in cmd and "--num-steps" not in cmd and "--mc-init" not in cmd
    assert mci.arm_command("speedrun", "mc_xlaw", 0).endswith("--mc-init-law")
    _, extra = mci.own_label("speedrun", "mc_xlaw")
    assert "muonw_init_law=true" in extra
    _, extra = mci.own_label("speedrun", "mc_x283")
    assert f"muonw_init_mult={mci.R0!r}" in extra


def test_path_timing():
    path = [[0, 1.0], [100, 2.0], [200, 2.9], [300, 3.0], [400, 3.0]]
    t = mci.path_timing(path, 400)
    assert math.isclose(t["t90_fraction"], 200 / 400)  # 2.9 >= 2.7
    assert math.isclose(t["settle10_fraction"], 100 / 400)  # 2.0 is the last read outside +-10%
    assert math.isclose(t["end_over_start"], 3.0)
    t = mci.path_timing([[0, 3.0], [100, 2.5], [200, 2.6]], 200)  # starts above its end: reaches 90% at once
    assert t["t90_fraction"] == 0.0


def _entry(loss, steps, hw, paths=None):
    e = {"paloma_macro_loss": loss, "num_steps": steps, "hardware": hw, "train_loss_last50": loss - 1.0,
         "tracking_url": "https://wandb.ai/x", "tokens_per_second": 1.0,
         "hidden_series": {"final": {"hidden/norm_total": 30.0},
                           "marks": {"0.1000": {"read_step": 300, "hidden/norm_total": 20.0},
                                     "1.0000": {"read_step": 3000, "hidden/norm_total": 30.0}}}}  # fmt: skip
    if paths:
        e["hidden_series"]["paths"] = paths
    return e


@pytest.mark.parametrize("set_name", ["speedrun", "d512"])
def test_read_on_synthetic_entries(set_name, tmp_path, monkeypatch):
    rung, steps, seeds, hw, own_index, lst_index = mci.SETS[set_name]
    base = {"wn_s": 2.840, "wn_c1": 2.846, "mc_c1": 2.845, "mc_s": 2.8455, "mc_x1": 2.845, "mc_x283": 2.843,
            "mc_xlaw": 2.844}  # fmt: skip
    paths = {"hidden/norm_total": [[0, 10.0], [100, 25.0], [200, 30.0]], "hidden/norm/attn.w_o": [[0, 1.0], [200, 2.0]]}
    store = {}
    for c, ss in mci.OWN_SEEDS[set_name].items():
        for i, s in enumerate(ss):
            store[f"{mci.INDEX_ROOT}/{own_index}/{mci.own_tag(set_name, c, s)}.json"] = _entry(base[c] + 0.001 * i, steps, hw, paths)
    lst_seeds = seeds if set_name == "speedrun" else (3, 4, 5, 6)
    for c in mci.LST_VARIANT:
        for i, s in enumerate(lst_seeds):
            store[f"{mci.INDEX_ROOT}/{lst_index}/{mci.lst_tag(set_name, c, s)}.json"] = _entry(base[c] + 0.001 * i, steps, hw)
    monkeypatch.setattr(mci, "read_json", lambda url: store.get(url))
    monkeypatch.setenv("LOOP_RUN_DIR", str(tmp_path))
    monkeypatch.setenv("LAD_WAIT_H", "0")
    monkeypatch.setattr(sys, "argv", ["mci", "read", set_name])
    mci.read()
    r = json.loads((tmp_path / "result.json").read_text())
    m = r["metrics"]
    key = f"mci_{set_name}_muonc_x283_minus_default_{len(seeds)}seed"
    if set_name == "speedrun":
        assert math.isclose(m[key], -0.002, abs_tol=1e-9)
        assert math.isclose(m["mci_speedrun_muonc_xlaw_minus_default_6seed"], -0.001, abs_tol=1e-9)
        assert r["state"]["best_muonc_after"] == "mc_x283" and r["state"]["best_muonc_before"] == "mc_c1"
        assert math.isclose(m["mci_speedrun_wn_s_minus_best_muonc_before"], -0.005, abs_tol=1e-9)
        assert math.isclose(m["mci_speedrun_wn_s_minus_best_muonc_after"], -0.003, abs_tol=1e-9)
        assert m["entries_missing"] == 0
        assert math.isclose(m["norm_path/mc_x283/total_t90_fraction"], 200 / steps)  # 25 < 0.9 x 30
        assert math.isclose(m["norm_path/mc_c1/total_t90_fraction"], 300 / steps)  # lst: marks only
    else:
        # default: lst mc_c1 (2.845 + 0.001 i, i = 0..3) on s3-6, own mc_x1 (2.845 + 0.001 i, i = 0..3) on s7-10;
        # x2.83: 2.843 + 0.001 i, i = 0..7
        d = [(2.843 + 0.001 * i) - (2.845 + 0.001 * (i % 4)) for i in range(8)]
        assert math.isclose(m[key], sum(d) / 8, abs_tol=1e-9)
        assert m["wn_compare_seeds"] == 4.0  # lst's WN cells on s3-6 only
        assert m["entries_missing"] == 16  # lst's four cells on seeds 7-10
