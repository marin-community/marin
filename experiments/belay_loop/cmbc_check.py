# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Node cmbc CPU check (configs only, no training): MuonC + tl-d (the frozen d512 bar) given cmb's fh0.2 path and
WN hlw's fixed head constant.

Asserts: the C fh0.2 extras are the bar's plus exactly WN fh0.2's (elr_hold, elr_hold_power, same q); the
muonc-tld-hlw-d512 variant has the bar's extras and optimizer and differs in the model only by logit_mult =
hlw_law.training_c('d512') (= WN hlw-d512's c); the c-fh0.2 optimizer equals the bar's except elr_hold /
elr_hold_power; c-fh0.2-hlwc = c-fh0.2's optimizer with hlw's logit_mult; WN cmb cells are unchanged by this commit;
labels match cmbc_read and are distinct from every cmb label; the ladder refuses muonc-tld-hlw-d512 at another rung.

    env JAX_PLATFORMS=cpu READ_NOW=1 ARM_MODULE=experiments.belay_loop.cmbc_check bash experiments/belay_loop/arm.sh cpu
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys

from experiments.belay_loop import cmb_read, cmbc_read
from experiments.belay_loop import hlw_law
from experiments.belay_loop import speedrun_arm as sa

STEPS = 10767
R0 = 2.8284271247461903
KNOBS0 = {"wu": None, "as": None, "fl": None}
HLWC = "muonc-tld-hlw-d512"


def main() -> None:
    c = hlw_law.training_c("d512")
    checks: dict = {}
    checks["c_is_wn_hlw_c"] = sa.VARIANTS[HLWC][1] == sa.VARIANTS["nonsi-tld-hlw-d512"][1] == (f"logit_mult={c!r}",)
    checks["c_value"] = abs(c - 1.6955231892511016) < 1e-12
    checks["hlwc_opt_flags_are_bar"] = sa.VARIANTS[HLWC][0] == sa.VARIANTS["muonc-tld"][0]
    checks["hlwc_in_lmca_and_side_c"] = HLWC in sa.LMCA_VARIANTS and HLWC in sa.FH_SIDE_C_VARIANTS
    bar_lab, bar_ex = sa.ladder_label("muonc-tld", 1.0, 0.2, 0.05, STEPS, mc_init_mult=R0)
    h_lab, h_ex = sa.ladder_label(HLWC, 1.0, 0.2, 0.05, STEPS, mc_init_mult=R0)
    fh_bar, suf = sa.fh_cell_extras("muonc-tld", None, KNOBS0, 0.2, False, bar_ex, STEPS)
    fh_h, suf_h = sa.fh_cell_extras(HLWC, None, KNOBS0, 0.2, False, h_ex, STEPS)
    wn_lab, wn_ex = sa.ladder_label("nonsi-tld", 1.0, 0.1, 0.1, STEPS, r0_mult=R0)
    wn_fh, _ = sa.fh_cell_extras("nonsi-tld", None, KNOBS0, 0.2, False, wn_ex, STEPS)
    q = sa.fh_power(0.2, STEPS)
    hold = ("elr_hold=0.2", f"elr_hold_power={q!r}")
    checks["bar_label"] = bar_lab == "muonc-tld-m1-w0.2-a0.05-x2.83" == cmb_read.LABELS["control-bar"]
    checks["extras_hlwc_eq_bar"] = h_ex == bar_ex
    checks["c_fh_extras"] = fh_bar == bar_ex + hold and fh_h == fh_bar
    checks["same_hold_as_wn"] = wn_fh[-2:] == hold
    labels = {"c-fh0.2": bar_lab + suf, "c-fh0.2-hlwc": h_lab + suf_h, "c-hlwc": h_lab}
    checks["labels_match_read"] = labels == cmbc_read.C_LABELS
    checks["labels_distinct_from_cmb"] = not (set(labels.values()) & set(cmb_read.LABELS.values()))
    print(json.dumps({"labels": labels, "q": q, "c": c}, indent=1))
    built = {}
    for name, (variant, extra) in {"bar": ("muonc-tld", bar_ex), "c-hlwc": (HLWC, h_ex),
                                   "c-fh0.2": ("muonc-tld", fh_bar), "c-fh0.2-hlwc": (HLWC, fh_h)}.items():
        built[name], _ = sa.build_config(variant, 3, STEPS, f"chk-{name}", f"/tmp/chk/{name}", "d512", extra)
    bar, ch, cf, cfh = (built[k] for k in ("bar", "c-hlwc", "c-fh0.2", "c-fh0.2-hlwc"))
    checks["bar_is_muonc_x283"] = bool(getattr(bar.optimizer, "muonc", False)) and abs(
        float(bar.optimizer.muonw_init_mult) - R0) < 1e-12 and bar.optimizer.elr_hold is None
    checks["hlwc_model_only_logit_mult"] = (ch.model.logit_mult == c and bar.model.logit_mult == 1.0
                                            and dataclasses.replace(ch.model, logit_mult=1.0) == bar.model)
    checks["hlwc_optimizer_eq_bar"] = ch.optimizer == bar.optimizer
    checks["c_fh_optimizer_is_bar_plus_hold"] = (cf.optimizer.elr_hold == 0.2 and cf.optimizer.elr_hold_power == q
        and dataclasses.replace(cf.optimizer, elr_hold=None, elr_hold_power=None) == bar.optimizer)
    checks["c_fh_model_eq_bar"] = cf.model == bar.model
    checks["c_fh_hlwc_eq_c_fh_but_logit"] = cfh.optimizer == cf.optimizer and cfh.model == ch.model
    checks["steps"] = all(b.trainer.trainer.num_train_steps == STEPS for b in built.values())
    try:
        sa.ladder(argparse.Namespace(rung="d768", variant=HLWC, num_steps=None, seed=3, lr_mult=1.0, matrix_wd=0.2,
                                     aux_wd=0.05, mc_init_mult=R0))
        checks["refuses_other_rung"] = False
    except SystemExit as exc:
        checks["refuses_other_rung"] = "law c of d512" in str(exc)
    # The read's arithmetic on synthetic rows: C 0.003 above WN on every seed except one.
    g = {cell: {s: {"paloma_macro_loss": 3.0} for s in cmbc_read.SEEDS}
         for cell in (*cmb_read.LABELS, *cmbc_read.C_LABELS)}
    for s in cmbc_read.SEEDS:
        g["wn-hlw-fh0.2"][s] = {"paloma_macro_loss": 3.0 - (0.003 if s != 6 else -0.001)}
    out, m = cmbc_read.read(g)
    checks["read_arith"] = (abs(m["wn_hlw_fh_minus_c_fh"] - (-0.002)) < 1e-12 and m["wn_hlw_fh_minus_c_fh_wins"] == 3
                            and m["wn_specific_margin"] == 1.0 and cmbc_read.decide(out)[0] == 1)
    metrics = {f"check/{k}": float(bool(v)) for k, v in checks.items()}
    ok = all(checks.values())
    metrics["cmbc_check_ok"] = float(ok)
    (sa.run_dir() / "result.json").write_text(json.dumps({"metrics": metrics, "tracking_url": ""}, indent=1, sort_keys=True))
    print(json.dumps(metrics, indent=1, sort_keys=True))
    if not ok:
        sa.log(f"FAILED: {[k for k, v in checks.items() if not v]}")
        sys.exit(1)


if __name__ == "__main__":
    main()
