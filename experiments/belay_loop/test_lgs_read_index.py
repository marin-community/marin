# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Infra j7906: lgs's read takes the 8xH100 copy set's index (index-lgs-h100) as well as the GB200 set's (index-lgs).
Before, read() refused any index but index-lgs, so the H100 copy set (planner j7904, L136: scored only within its own
hardware) could not be read. The known-good result: synthetic entries with a planted offset that c closes by exactly half
give closed fraction 0.5 and int - bar Paloma -0.004, on either index."""

import json

import pytest

from experiments.belay_loop import lgs

ROOT = "s3://bucket/research-loop"
BAR_PAL, BAR_T50 = 3.020, 3.100
# offset(X) = (t50_X - t50_bar) - (pal_X - pal_bar): ctrl +0.010, int +0.005 (half closed)
CELL = {"bar": (BAR_PAL, BAR_T50, 1.0), "ctrl": (3.022, 3.112, 1.0), "int": (3.016, 3.101, lgs.LGS_LOGIT_MULT)}


def entry(cell, seed, hardware):
    pal, t50, c = CELL[cell]
    jitter = 0.001 * (seed % 3)  # shared by every cell of a seed (same batches), so paired diffs are exact
    series = {lgs.HEAD: {"10": 10.0, "1500": 20.0, "3020": 30.0}, lgs.GAIN: {"10": 1.0, "1500": 1.0, "3020": 1.0}}
    return {"paloma_macro_loss": pal + jitter, "train_loss_last50": t50 + jitter, "num_steps": lgs.BASELINE_STEPS,
            "hardware": hardware, "logit_mult": c, "lgs_series": series, "tracking_url": f"https://wandb/{cell}{seed}"}


def run_read(monkeypatch, tmp_path, index, hardware):
    store = {f"{ROOT}/{index}/d512-{lgs.CELLS[c][0]}-s{s}-n{lgs.BASELINE_STEPS}.json": entry(c, s, hardware)
             for c in lgs.CELLS for s in lgs.SEEDS}
    monkeypatch.setattr(lgs, "LAD_INDEX", f"{ROOT}/{index}")
    monkeypatch.setattr(lgs, "read_json", lambda url: store.get(url))
    monkeypatch.setattr(lgs, "run_dir", lambda: tmp_path)
    monkeypatch.setattr(lgs, "progress", lambda *a, **k: None)
    monkeypatch.setenv("LAD_WAIT_H", "0")
    lgs.read()
    return json.loads((tmp_path / "result.json").read_text())


@pytest.mark.parametrize("index,hardware", [("index-lgs", "GB200"), ("index-lgs-h100", "H100")])
def test_read_scores_each_hardware_set(monkeypatch, tmp_path, index, hardware):
    out = run_read(monkeypatch, tmp_path, index, hardware)
    m = out["metrics"]
    assert m["entries_found"] == 18 and m["entries_missing"] == 0
    assert m["lgs_train_offset_closed_fraction"] == pytest.approx(0.5, abs=1e-9)
    assert m["lgs_intervention_minus_bar_paloma_6seed"] == pytest.approx(-0.004, abs=1e-9)
    assert m["entries_off_set_hardware"] == 0
    assert out["state"]["hardware_set"] == hardware and out["state"]["index"] == index


def test_read_flags_entries_from_the_other_hardware(monkeypatch, tmp_path):
    out = run_read(monkeypatch, tmp_path, "index-lgs-h100", "GB200")
    assert out["metrics"]["entries_off_set_hardware"] == 18


def test_read_refuses_other_indexes(monkeypatch, tmp_path):
    monkeypatch.setattr(lgs, "LAD_INDEX", f"{ROOT}/index-lad")
    with pytest.raises(SystemExit, match="LAD_INDEX must be one of"):
        lgs.read()
