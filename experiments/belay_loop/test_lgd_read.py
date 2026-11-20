# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Node lgd's read on synthetic index entries with planted per-cell Paloma (a seed-shared jitter keeps paired
differences exact). The known answers: WN pick wn_k2 (-0.006 vs wn_k0), MuonC pick mc1_k0 (-0.001 vs mc2_k0), MuonC best
c mc2_k1 (-0.0005), WN pick - MuonC pick -0.004 -> outcome 0, law head - c2.2 -0.001; and the variants' configs differ only in logit_mult."""

import json

import pytest

from experiments.belay_loop import lgd, speedrun_arm

ROOT = "s3://bucket/research-loop"
PAL = {"wn_k0": 3.030, "wn_k1": 3.026, "wn_k2": 3.024, "wn_k3": 3.027,
       "mc2_km1": 3.0305, "mc2_k0": 3.029, "mc2_k1": 3.0285, "mc2_k2": 3.031, "mc1_k0": 3.028, "wn_law": 3.025}  # fmt: skip


def entry(cell, seed, pal=None):
    jitter = 0.002 * (seed % 3)
    p = (PAL[cell] if pal is None else pal) + jitter
    series = {lgd.HEAD: {"0": 63.0, "1500": 63.0, "3020": 63.0}, lgd.GAIN: {"0": 25.0, "1500": 20.0, "3020": 18.0}}
    return {"paloma_macro_loss": p, "train_loss_last50": p - 1.03, "num_steps": lgd.BASELINE_STEPS, "hardware": "GB200",
            "logit_mult": lgd.cell_mult(cell), "lgs_series": series, "tracking_url": f"https://wandb/{cell}{seed}"}


def run_read(monkeypatch, tmp_path, pal=None):
    pal = pal or {}
    store = {f"{ROOT}/index-lgd/d512-{lgd.CELLS[c][0]}-s{s}-n{lgd.BASELINE_STEPS}.json": entry(c, s, pal.get(c))
             for c in lgd.CELLS for s in lgd.SEEDS}
    monkeypatch.setattr(lgd, "LAD_INDEX", f"{ROOT}/index-lgd")
    monkeypatch.setattr(lgd, "read_json", lambda url: store.get(url))
    monkeypatch.setattr(lgd, "run_dir", lambda: tmp_path)
    monkeypatch.setattr(lgd, "progress", lambda *a, **k: None)
    monkeypatch.setenv("LAD_WAIT_H", "0")
    lgd.read()
    return json.loads((tmp_path / "result.json").read_text())


def test_cells_and_doses():
    assert len(lgd.CELLS) == 10 and len(set(l for l, _ in lgd.CELLS.values())) == 10
    assert lgd.CELLS["wn_law"][0] == "nonsi-tld-lawhead-m1-r1-i2.82843"
    assert lgd.CELLS["wn_k1"][0] == "nonsi-tld-lgs-m1-r1-i2.82843"
    assert lgd.CELLS["mc2_k0"][0] == "muonc-tld-m1-w0.2-a0.05" and lgd.CELLS["mc1_k0"][0] == "muonc-tld-m1-w0.1-a0.05"
    assert lgd.cell_mult("wn_k1") == speedrun_arm.LGS_LOGIT_MULT
    assert [round(lgd.cell_mult(c), 3) for c in ("mc2_km1", "mc2_k0", "wn_k2", "wn_k3")] == [0.454, 1.0, 4.859, 10.711]
    for name in (*speedrun_arm.LGD_NONSI.values(), *speedrun_arm.LGD_MUONC.values()):
        opt, model = speedrun_arm.VARIANTS[name]
        base = "nonsi-tld" if name.startswith("nonsi") else "muonc-tld"
        assert opt == speedrun_arm.VARIANTS[base][0] and len(model) == 1 and model[0].startswith("logit_mult=")
    opt, model = speedrun_arm.VARIANTS["nonsi-tld-lawhead"]
    assert opt == (*speedrun_arm.VARIANTS["nonsi-tld"][0], "head_law_decay=0.05") and model == ()


def test_commands_match_lgs_and_pss():
    assert lgd.arm_command("wn_k1", 3).endswith("--variant nonsi-tld-lgs --seed 3 --r0-mult 2.8284271247461903")
    assert lgd.arm_command("mc2_k0", 0).endswith("--variant muonc-tld --seed 0 --lr-mult 1.0 --matrix-wd 0.2 --aux-wd 0.05")


def test_read_lead(monkeypatch, tmp_path):
    out = run_read(monkeypatch, tmp_path)
    m, st = out["metrics"], out["state"]
    assert st["picks"] == {"wn": "wn_k2", "mc": "mc1_k0", "mc_best_c": "mc2_k1"}
    assert m["lgd_wn_pick_minus_wn_c1_6seed"] == pytest.approx(-0.006, abs=1e-9)
    assert m["lgd_wn_pick_minus_best_muonc_s3_5"] == pytest.approx(-0.004, abs=1e-9)
    assert m["lgd_muonc_best_c_minus_c1_6seed"] == pytest.approx(-0.0005, abs=1e-9)
    assert m["lgd_lawhead_minus_wn_c22_6seed"] == pytest.approx(-0.001, abs=1e-9)
    assert m["lgd_outcome_code"] == 0.0 and m["entries_found"] == 60 and m["entries_off_set_hardware"] == 0
    assert m["gain_giveback_fraction_of_log_c/wn_k2"] == pytest.approx(0.0)


def test_read_joint(monkeypatch, tmp_path):
    # MuonC gains as much from c (mc2_k1 at 3.024): WN pick - MuonC pick 0 and joint gain -> outcome 1.
    out = run_read(monkeypatch, tmp_path, {"mc2_k1": 3.024})
    m = out["metrics"]
    assert out["state"]["picks"]["mc"] == "mc2_k1"
    assert m["lgd_muonc_best_c_minus_c1_6seed"] == pytest.approx(-0.005, abs=1e-9)
    assert m["lgd_outcome_code"] == 1.0


def test_read_refuses_other_indexes(monkeypatch):
    monkeypatch.setattr(lgd, "LAD_INDEX", f"{ROOT}/index-lgs")
    with pytest.raises(SystemExit, match="LAD_INDEX must be one of"):
        lgd.read()
