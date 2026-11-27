# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Node air's read on synthetic index entries: labels match the arms' tags, the paired contrasts, Holm's adjustment,
the decision rule and the control-level gate."""

import json

import numpy as np
import pytest

from experiments.belay_loop import air_read as ar

pytestmark = pytest.mark.timeout(1800)


def _rows(steps, shift, ctrl_level, noise=0.001, seed=0):
    rng = np.random.default_rng(seed)
    lab = ar.labels(steps)
    rows = {}
    for c, lv in shift.items():
        rows[lab[c]] = {s: {"paloma_macro_loss": ctrl_level + lv + float(rng.normal(0, noise)), "hardware": "H100",
                            "step_time_s": 0.16, "tokens_per_second": 1e6, "num_steps": steps} for s in ar.SEEDS}
    return rows


def test_holm():
    assert ar.holm({"a": 0.01, "b": 0.04}) == {"a": 0.02, "b": 0.04}
    assert ar.holm({"a": 0.03, "b": 0.02}) == {"b": 0.04, "a": 0.04}


def test_labels_distinct():
    for steps in ar.SETTINGS.values():
        lab = ar.labels(steps)
        assert len(set(lab.values())) == len(ar.CELLS)
        assert lab["wn-air"].startswith(lab["control-tld"] + "-tair-")
        assert lab["c-air"].startswith(lab["bar"] + "-tair-")
        assert lab["wn-air-tld"].startswith(lab["control-tld"] + "-tair-tld-")


@pytest.mark.parametrize("setting", tuple(ar.SETTINGS))
def test_decision(setting):
    steps = ar.SETTINGS[setting]
    ctrl = ar.KNOWN[setting]["control-tld"][0]
    gap = ar.KNOWN[setting]["bar"][0] - ctrl
    win = {"control-tld": 0.0, "bar": gap, "wn-air": gap - 0.004, "wn-air-tld": gap + 0.001, "c-air": gap - 0.001}
    res, m = ar.read_setting(setting, steps, _rows(steps, win, ctrl))
    assert res["counts"] == {"wn-air": True, "wn-air-tld": False}
    assert m[f"{setting}/counts"] == 1.0 and m[f"{setting}/controls_ok"] == 1.0
    assert m[f"best_wnair_minus_bar_{setting}"] == pytest.approx(-0.004, abs=0.002)
    assert m[f"{setting}/wn-air/minus_bar_n"] == 12
    assert 1.5 < m[f"{setting}/air/p_over_peak"] < 1.8
    # a tie does not count; a control off its known level voids the setting
    tie = dict(win, **{"wn-air": gap - 0.0005})
    assert ar.read_setting(setting, steps, _rows(steps, tie, ctrl))[0]["counts"]["wn-air"] is False
    off = ar.read_setting(setting, steps, _rows(steps, win, ctrl + 0.02))[1]
    assert off[f"{setting}/controls_ok"] == 0.0 and off[f"{setting}/counts"] == 0.0
    json.dumps(res, default=str)
