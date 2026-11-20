# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Node lst: tags, commands and the per-set read on synthetic index entries (no training, no store)."""

import json
import math
import sys

import pytest

from experiments.belay_loop import lst


def test_tags_and_commands():
    assert lst.tag("d512", "wn_s", 3) == "d512-nonsi-tld-lgt-m1-r1-i2.82843-s3"
    assert lst.tag("d768", "mc_c1", 1) == "d768-muonc-tld-m1-w0.1-a0.05-s1"
    assert lst.tag("d512", "mc_s", 4) == "d512-muonc-tld-lgt-m1-w0.2-a0.05-s4"
    assert lst.tag("speedrun", "wn_c1", 0) == "d512-nonsi-tld-m1-r1-i2.82843-s0-n3030"
    cmd = lst.arm_command("speedrun", "mc_s", 5)
    assert "index-lst-gb200" in cmd and "--num-steps 3030" in cmd and "--matrix-wd 0.2" in cmd and "--seed 5" in cmd
    cmd = lst.arm_command("d768", "wn_s", 2)
    assert "index-lst-h100" in cmd and "--num-steps" not in cmd and "--r0-mult 2.8284271247461903" in cmd
    assert "--rung d768" in cmd and "PSN_SLICE_NORMS=1" in cmd
    assert "--matrix-wd 0.1 " in lst.arm_command("d768", "mc_c1", 1) + " "
    tags = {lst.tag(s, c, seed) for s in lst.SETS for c in lst.CELLS for seed in lst.SETS[s][2]}
    assert len(tags) == 16 + 8 + 24


def test_upper95():
    p = {"n": 4, "mean": -0.004, "sd": 0.002}
    assert math.isclose(lst.upper95(p), -0.004 + 2.353 * 0.002 / 2)


@pytest.mark.parametrize("set_name", ["d512", "d768"])
def test_read_on_synthetic_entries(set_name, tmp_path, monkeypatch):
    rung, steps, seeds, *_ = lst.SETS[set_name]
    base = {"wn_s": 2.840, "wn_c1": 2.846, "mc_c1": 2.845, "mc_s": 2.8455}
    store = {}
    for c in lst.CELLS:
        for i, s in enumerate(seeds):
            loss = base[c] + 0.001 * i + (0.0005 * (i % 2) if c == "wn_s" else 0.0)
            store[f"IDX/index-lst-h100/{lst.tag(set_name, c, s)}.json"] = {
                "paloma_macro_loss": loss, "num_steps": steps, "hardware": "H100", "train_loss_last50": loss - 1.0,
                "tracking_url": "https://wandb.ai/x", "family_radius_ratio": {"attn.w_q": 1.5},
                "param_norms_first": {"a": 1.0, "b": 2.0}, "param_norms_last": {"a": 3.0, "b": 2.0},
                "tokens_per_second": 1.0}  # fmt: skip
    monkeypatch.setattr(lst, "LAD_INDEX", "IDX/index-lst-h100")
    monkeypatch.setattr(lst, "read_json", lambda url: store.get(url))
    monkeypatch.setenv("LOOP_RUN_DIR", str(tmp_path))
    monkeypatch.setattr(sys, "argv", ["lst", "read", set_name])
    lst.read()
    r = json.loads((tmp_path / "result.json").read_text())
    m = r["metrics"]
    assert r["state"]["best_muonc"] == "mc_c1"
    expect = statistics_mean([0.0005 * (i % 2) for i in range(len(seeds))]) - 0.005
    assert math.isclose(m[lst.METRIC[set_name]], expect, abs_tol=1e-9)
    assert m["entries_missing"] == 0 and m["entries_off_set_hardware"] == 0
    assert math.isclose(m["wn_s/max_abs_log_slice_norm_ratio"], math.log(3.0))
    if set_name == "d512":
        assert m["lst_d512_pass"] == 1.0


def statistics_mean(xs):
    return sum(xs) / len(xs)
