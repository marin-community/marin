# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Node cmb: the combined WN carrier at d512 = nonsi-tld x2.83 + the hlw closed-form head (logit_mult =
hlw_law.training_c('d512')) + fh0.2's area-matched front-heavy angle path (ELR_FH=0.2).

This commit is d5t's 7c7bc5935 plus d7h's hlw port (577605d32: hlw_law.py and the nonsi-tld-hlw-<rung> variants).
Checks: the hlw variant's optimizer flags are nonsi-tld's and its only model change is logit_mult = 1.6955; with fh off
the hlw cell's optimizer config equals the c = 1 control's, and with hlw off the fh cell's config equals d5t's fh0.2
(fh's elr_hold / elr_hold_power only); hlw + fh0.2 = fh0.2's optimizer exactly with hlw's model; labels / index tags
are distinct and match the read; the ladder refuses the hlw variant at another rung; the read's
arithmetic on synthetic rows."""

import argparse
import dataclasses
import math

import pytest

from experiments.belay_loop import cmb_read as rd
from experiments.belay_loop import hlw_law
from experiments.belay_loop import speedrun_arm as sa

pytestmark = pytest.mark.timeout(1800)  # fh_power's bisection takes seconds per call

STEPS = 10767
R0 = 2.8284271247461903
HLW = "nonsi-tld-hlw-d512"
C_D512 = 1.6955231892511016  # hlw_law.training_c('d512'): fitted fallback (derived law fails its checks)
KNOBS0 = {"wu": None, "as": None, "fl": None}


def test_hlw_variant_is_nonsi_tld_plus_logit_mult():
    assert math.isclose(hlw_law.training_c("d512"), C_D512, rel_tol=0, abs_tol=1e-12)
    assert not hlw_law.derived_passes()  # c is the fallback's, as in node hlw / d7h
    opt, model = sa.VARIANTS[HLW]
    assert opt == sa.VARIANTS["nonsi-tld"][0]
    assert model == (f"logit_mult={hlw_law.training_c('d512')!r}",)
    assert sa.VARIANTS["nonsi-tld"][1] == ()
    assert HLW in sa.NONSI_TLD_VARIANTS


def _cells():
    lab_c, ex_c = sa.ladder_label("nonsi-tld", 1.0, 0.1, 0.1, STEPS, r0_mult=R0)
    lab_h, ex_h = sa.ladder_label(HLW, 1.0, 0.1, 0.1, STEPS, r0_mult=R0)
    fh_c, suf_c = sa.fh_cell_extras("nonsi-tld", None, KNOBS0, 0.2, False, ex_c, STEPS)
    fh_h, suf_h = sa.fh_cell_extras(HLW, None, KNOBS0, 0.2, False, ex_h, STEPS)
    bar_lab, bar_ex = sa.ladder_label("muonc-tld", 1.0, 0.2, 0.05, STEPS, mc_init_mult=R0)
    return {"control-tld": ("nonsi-tld", lab_c, ex_c), "wn-hlw": (HLW, lab_h, ex_h),
            "wn-fh0.2": ("nonsi-tld", lab_c + suf_c, fh_c), "wn-hlw-fh0.2": (HLW, lab_h + suf_h, fh_h),
            "control-bar": ("muonc-tld", bar_lab, bar_ex)}  # fmt: skip


def test_labels_and_extras():
    cells = _cells()
    assert cells["wn-hlw"][1] == "nonsi-tld-hlw-d512-m1-r1-i2.82843"
    assert cells["control-tld"][2] == cells["wn-hlw"][2]  # same optimizer extras
    assert cells["wn-fh0.2"][2] == cells["wn-hlw-fh0.2"][2]
    assert cells["wn-fh0.2"][2] == cells["control-tld"][2] + ("elr_hold=0.2", f"elr_hold_power={sa.fh_power(0.2, STEPS)!r}")
    assert {c: lab for c, (_, lab, _) in cells.items()} == rd.LABELS
    assert len(set(rd.LABELS.values())) == len(rd.LABELS)  # distinct index tags (same-tag entries skip training)
    from experiments.belay_loop import d5t_read

    assert rd.LABELS["control-tld"] == d5t_read.LABELS["control-tld"]
    assert rd.LABELS["control-bar"] == d5t_read.LABELS["control-bar"]
    assert rd.LABELS["wn-fh0.2"] == d5t_read.LABELS["fh0.2"]


def test_ladder_refuses_hlw_off_its_rung():
    # Another step count at the variant's own rung is allowed since 2026-12-06 (test_hlw_horizon.py).
    for rung, steps in (("d768", None), ("d768", 3030)):
        args = argparse.Namespace(rung=rung, num_steps=steps, variant=HLW, seed=3, lr_mult=1.0, matrix_wd=0.1,
                                  aux_wd=0.1, r0_mult=R0)  # fmt: skip
        with pytest.raises(SystemExit):
            sa.ladder(args)


def test_real_ladder_configs():
    """The ladder's config builder: hlw changes only the model's logit_mult, fh only elr_hold / elr_hold_power, and the
    combined cell is exactly fh's optimizer with hlw's model."""
    cfgs = {}
    for c, (variant, _, extra) in _cells().items():
        if c == "control-bar":
            continue
        try:
            cfgs[c], _ = sa.build_config(variant, 3, STEPS, f"cmb-{c}", f"/tmp/cmb-{c}", "d512", extra)
        except Exception as exc:  # noqa: BLE001 - building reads the eval sets' records from the caches
            pytest.skip(f"config build needs the data caches: {exc!r}")

    def diff(a, b):
        return {f.name for f in dataclasses.fields(a) if getattr(a, f.name) != getattr(b, f.name)}

    ctrl = cfgs["control-tld"]
    assert ctrl.model.logit_mult == 1.0 and ctrl.optimizer.radial_r0_mult == R0
    assert cfgs["wn-hlw"].optimizer == ctrl.optimizer
    assert diff(cfgs["wn-hlw"].model, ctrl.model) == {"logit_mult"}
    assert cfgs["wn-hlw"].model.logit_mult == C_D512
    assert diff(cfgs["wn-fh0.2"].optimizer, ctrl.optimizer) == {"elr_hold", "elr_hold_power"}
    assert cfgs["wn-fh0.2"].model == ctrl.model
    assert cfgs["wn-hlw-fh0.2"].optimizer == cfgs["wn-fh0.2"].optimizer
    assert cfgs["wn-hlw-fh0.2"].model == cfgs["wn-hlw"].model
    for c in cfgs:
        assert cfgs[c].trainer.trainer.num_train_steps == STEPS


def _entry(v, **kw):
    return {"paloma_macro_loss": v, "hardware": "H100", **kw}


def test_read_arithmetic():
    offs = {"control-tld": 0.0, "wn-hlw": -0.001, "wn-fh0.2": -0.003, "wn-hlw-fh0.2": -0.0045, "control-bar": -0.001}
    rows = {rd.LABELS[c]: {s: _entry(2.85 + 0.001 * s + o) for s in rd.SEEDS} for c, o in offs.items()}
    rows[rd.LABELS["wn-hlw-fh0.2"]][6] = _entry(2.85 + 0.006 - 0.0045 + 0.004)  # one seed above the bar
    pool = {s: {"mean": 2.85 + 0.001 * s + 0.0005, "n": 3} for s in rd.SEEDS}
    out, m = rd.read(rows, pool)
    assert math.isclose(m["hlw_fh_minus_bar"], -0.0035 + 0.004 / 4, abs_tol=1e-9)
    assert m["wn_hlw_fh02_minus_bar_wins"] == 3.0
    assert math.isclose(m["interaction_mean"], -0.0005 + 0.004 / 4, abs_tol=1e-9)
    assert math.isclose(m["wn_fh02_minus_pooled_mean"], -0.0035, abs_tol=1e-9)
    assert m["wn_fh02_meets_q0315"] == 1.0 and m["wn_hlw_meets_q0315"] == 0.0
    outcome, _ = rd.decide(out, m)
    assert outcome == 1  # -0.0025 vs bar, 3 of 4 lower
    rows[rd.LABELS["wn-hlw-fh0.2"]][5] = _entry(2.85 + 0.005 + 0.002)
    out, m = rd.read(rows, pool)
    assert rd.decide(out, m)[0] == 2
    del rows[rd.LABELS["control-bar"]][4]
    out, m = rd.read(rows, pool)
    assert rd.decide(out, m)[0] == 0
