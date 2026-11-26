# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Node elt's read on synthetic index entries: labels match the arm's own ladder labels, gapr classifies the arm
commands (control, bar, candidates), the certification / prospective / bar arithmetic, and the exit rule."""

import json

import numpy as np
import pytest

from experiments.belay_loop import elt_read as er
from experiments.belay_loop import gapr_read as G
from experiments.belay_loop import speedrun_arm as sa

pytestmark = pytest.mark.timeout(1800)


def _table(tmp_path):
    bins = list(np.linspace(1.0, 0.05, 48))
    preds = {c: {"gain": g, "se": 0.0003, "minus_fh02": g + 0.005, "minus_fh02_se": 0.0002}
             for c, g in (("recipe", 0.0), ("fh0.2", -0.005), ("fh0.1", -0.003), ("opt-fp", -0.006),
                          ("opt-os", -0.0065), ("dis1", -0.002), ("dis2", -0.004))}  # fmt: skip
    seqs = {c: {"matrix_bins": [min(1.2, b * (1.1 if c == "opt-os" else 1.0)) for b in bins], "head": "recipe"}
            for c in er.TABLE_CELLS}  # fmt: skip
    p = tmp_path / "elt_sequences.json"
    p.write_text(json.dumps({"N": 10767, "sequences": seqs, "predictions": {"FHPMB": preds, "FHMB": preds}}))
    return str(p)


def test_labels_match_ladder(tmp_path, monkeypatch):
    monkeypatch.setattr(er, "TABLE", _table(tmp_path))
    lab = er.labels()
    for c in er.TABLE_CELLS:
        label, extra = sa.ladder_label("nonsi-tld", 1.0, 0.1, 0.1, er.STEPS, r0_mult=er.R0)
        _, suffix = sa.elt_table_extras(extra, sa.elt_table_from_env(er.cell_env(c)), er.STEPS)
        assert lab[c] == label + suffix
    label, extra = sa.ladder_label("hyb-an-hlw-d512", 1.0, 0.1, 0.05, er.STEPS, r0_mult=er.R0)
    _, suffix = sa.elt_table_extras(extra, sa.elt_table_from_env(er.cell_env("wn-max")), er.STEPS)
    assert lab["wn-max"] == label + suffix
    assert len(set(lab.values())) == len(er.CELLS)


def test_gapr_classifies_commands():
    roles = {}
    for c in er.CELLS:
        r = {"id": c, "node": "elt", "status": "done", "command": er.arm_command(c, 172), "hardware": "H100",
             "commit": "x", "metrics": {"validation_loss": 2.85, "steps": 10767.0}}
        roles[c] = G.classify(r)
    assert roles["control-tld"]["role"] == "control" and roles["control-bar"]["role"] == "bar"
    for c in er.CELLS[2:]:
        assert roles[c]["ok"] and roles[c]["role"] == "other", (c, roles[c])
    assert roles["fh0.2"]["name"] == "fh02"


def test_synthetic_read(tmp_path, monkeypatch):
    monkeypatch.setattr(er, "TABLE", _table(tmp_path))
    lab = er.labels()
    rng = np.random.default_rng(0)
    shift = {"control-tld": 0.0, "control-bar": -0.003, "fh0.2": -0.005, "fh0.1": -0.003, "opt-fp": -0.0058,
             "opt-os": -0.0066, "dis1": -0.002, "dis2": -0.004, "wn-max": -0.008}  # fmt: skip
    got = {}
    for c, lb in lab.items():
        got[lb] = {}
        for s in er.SEEDS:
            base = 2.85 + 0.004 * np.sin(s)
            got[lb][s] = {"paloma_macro_loss": base + shift[c] + 0.001 * rng.standard_normal(), "hardware": "H100",
                          "num_steps": 10767, "tokens_per_second": 1e6}  # fmt: skip
    monkeypatch.setattr(er, "ls_index", lambda index, steps: got)
    monkeypatch.setenv("LOOP_RUN_DIR", str(tmp_path))
    er.main()
    m = json.loads((tmp_path / "result.json").read_text())["metrics"]
    assert abs(m["opt_os_minus_control"] - (-0.0066)) < 0.002
    assert m["wnmax_minus_bar_direct"] < -0.003 and m["wnmax_minus_bar_direct_counts"] == 1.0
    assert m["step1_closes"] == 1.0 and "cert/opt_os_minus_fh02_hi90" in m
    assert "prosp/FHPMB/control/chi2" in m and "prosp/FHPMB/fh0.2/p" in m
    assert "two_stage/wn_max_estimate" in m and m["two_stage/gap_without_block_se"] > 0
    rep = json.loads((tmp_path / "elt_report.json").read_text())
    assert rep["two_stage"]["hardware"] == "H100" and rep["two_stage"]["gap_pairs_without_block"] > 10
    # a cell short of 4 seeds exits non-zero
    for s in er.SEEDS[:3]:
        got[lab["dis2"]].pop(s)
    with pytest.raises(SystemExit):
        er.main()


def test_committed_table():
    """The committed table (elt_seq's sequences): every cell validates with the arm's own rules and the optimizer's
    schedules build; opt-fp stays at or below the peak; labels are distinct; predictions exist for every cell."""
    import json as _json
    from pathlib import Path

    from experiments.belay_loop.test_elt import _cfg, _paths

    data = _json.loads(Path(er.TABLE).read_text())
    lab = er.labels()
    assert len(set(lab.values())) == len(er.CELLS)
    for c in (*er.TABLE_CELLS, "wn-max"):
        m = sa.elt_table_metrics(sa.elt_table_from_env(er.cell_env(c)), er.STEPS)
        print(c, {k: round(v, 4) for k, v in m.items() if k in ("elt_area_ratio_vs_control", "elr_matrix_factor_at_0.05")})
    a, h, _ = _paths(_cfg(er.STEPS, er.TABLE, "opt-fp"), er.STEPS)
    assert a.max() <= 1.0 + 1e-6
    a0, h0, _ = _paths(_cfg(er.STEPS), er.STEPS)
    np.testing.assert_array_equal(h, h0)  # head on the recipe
    for model, preds in data["predictions"].items():
        for c in ("recipe", "fh0.2", "fh0.1", *er.TABLE_CELLS):
            assert c in preds, (model, c)
