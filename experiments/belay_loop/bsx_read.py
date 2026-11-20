# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""belay-wn node bsx: how tight is the d512 speedrun tie between nonsi + tl-d (r0 x2.83) and MuonC + tl-d (lambda 0.4)?

Pure confirmation, no knob re-picked. Both cells are the picks fixed before these seeds (L132):
  candidate  nonsi + tl-d's schedule, LR x1, radius rate x1, r0 x2.8284 (bn3's pick)
  bar        MuonC + tl-d's schedule, lambda 0.4, LR x1, aux decay 0.05 (bmt/bm8's pick)
d512 speedrun (3030 steps, equal data), GB200 only (L136: same-hardware pairs only).

Sources (index entries ``d512-<label>-s<seed>-n3030.json``):
  index-bsx (``LAD_INDEX``)  both cells, fresh seeds 6-11, this node's commit
  index-bn3                  candidate seeds 0-5 (bn3; seed 3 is r1982)
  index-bmt                  bar seeds 0-5 (bmt; the pairing bn3's read used for its score on seeds 3-5)
  index-pck                  bar seeds 0-5 at psn's training code (= this node's), GB200: secondary pairing only

Read (rule fixed before any bsx arm ran), all differences candidate minus bar, Paloma macro loss, paired by seed:
  primary   9 out-of-sample seeds: bn3 s3-5 vs bmt s3-5, plus bsx s6-11 (metric bsx_nonsi_x2.83_minus_muonc_l04_9seed_oos)
  also      fresh 6 seeds (6-11, same commit); in-sample seeds 0-5 (bn3 vs bmt); the 9 OOS with pck's bar on s3-5;
            all 12 seeds 0-11 pooled (report only); the same on last-50-step train loss (same seed = same batches).
  95% two-sided t interval. Verdict on the primary:
    equivalence  interval inside [-0.003, +0.003]
    gap          interval excludes 0 and |mean| >= 0.003
    tie          otherwise (interval includes 0, bound not tightened), or excludes 0 with |mean| < 0.003 (flagged)
Pairs whose two runs are not both GB200 are left out of every score and listed as a hardware check (L136 (c), (d)).

Run: ``env LAD_INDEX=.../index-bsx LAD_WAIT_H=8 ARM_MODULE=experiments.belay_loop.bsx_read bash experiments/belay_loop/arm.sh cpu``
"""

from __future__ import annotations

import json
import math
import os
import statistics
import sys
import time

from experiments.belay_loop.speedrun_arm import (BASELINE_STEPS, BN3_R0, BSN_MUONC, LAD_INDEX, ladder_label, log,
                                                 progress, read_json, run_dir)  # fmt: skip

ROOT = "s3://marin-us-east-04a/kaiyuew/research-loop"
IDX = {"bsx": LAD_INDEX, "bn3": f"{ROOT}/index-bn3", "bmt": f"{ROOT}/index-bmt", "pck": f"{ROOT}/index-pck"}
R0 = min(BN3_R0, key=lambda r: abs(r - 2.0**1.5))
CAND = ladder_label("nonsi-tld", *BSN_MUONC, BASELINE_STEPS, r0_mult=R0)[0]
BAR = ladder_label("muonc-tld", 1.0, 0.4, 0.05, BASELINE_STEPS)[0]
OLD, OOS_OLD, FRESH = (0, 1, 2, 3, 4, 5), (3, 4, 5), (6, 7, 8, 9, 10, 11)
# (source name, index key, label, seeds) for every entry the read uses
WANT = [("cand_bsx", "bsx", CAND, FRESH), ("bar_bsx", "bsx", BAR, FRESH), ("cand_bn3", "bn3", CAND, OLD),
        ("bar_bmt", "bmt", BAR, OLD), ("bar_pck", "pck", BAR, OLD)]  # fmt: skip
BAND = 0.003
T975 = (12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179, 2.160, 2.145, 2.131)
PRIMARY = "bsx_nonsi_x2.83_minus_muonc_l04_9seed_oos"


def stats(diffs: dict) -> dict:
    d = [diffs[s] for s in sorted(diffs)]
    out: dict = {"n": len(d), "per_seed": {str(s): diffs[s] for s in sorted(diffs)}}
    if d:
        out["mean"] = statistics.fmean(d)
    if len(d) > 1:
        sd = statistics.stdev(d)
        df = len(d) - 1
        half = (T975[df - 1] if df <= len(T975) else 1.96) * sd / math.sqrt(len(d))
        out.update(sd=sd, lo95=out["mean"] - half, hi95=out["mean"] + half)
    return out


def verdict(p: dict) -> str:
    if "lo95" not in p:
        return "insufficient"
    if p["lo95"] >= -BAND and p["hi95"] <= BAND:
        return "equivalence"
    if (p["lo95"] > 0 or p["hi95"] < 0) and abs(p["mean"]) >= BAND:
        return "gap"
    return "tie"


def main() -> None:
    if LAD_INDEX.rstrip("/").split("/")[-1] != "index-bsx":
        raise SystemExit(f"LAD_INDEX must be index-bsx, got {LAD_INDEX}")
    log(f"candidate label {CAND} (r0 {R0}), bar label {BAR}")
    deadline = time.time() + float(os.environ.get("LAD_WAIT_H", "8")) * 3600
    entries: dict = {}
    keys = [(src, s) for src, _, _, seeds in WANT for s in seeds]
    while True:
        for src, idx, label, seeds in WANT:
            for s in seeds:
                if (src, s) in entries:
                    continue
                url = f"{IDX[idx]}/d512-{label}-s{s}-n{BASELINE_STEPS}.json"
                try:
                    e = read_json(url)
                except Exception as exc:  # noqa: BLE001
                    log(f"{url} unreadable now: {exc!r}")
                    e = None
                if e and e.get("paloma_macro_loss") is not None and e.get("num_steps") == BASELINE_STEPS:
                    entries[(src, s)] = e
        missing = [k for k in keys if k not in entries]
        progress(len(entries) / len(keys), found=len(entries), missing=len(missing))
        if not missing or time.time() > deadline:
            break
        log(f"waiting for {len(missing)} entries: {missing}")
        time.sleep(300)

    for (src, s), e in sorted(entries.items()):
        log(f"{src} s{s}: paloma {e['paloma_macro_loss']:.5f} train50 {e.get('train_loss_last50')} hw {e.get('hardware')} "
            f"run {e.get('loop_run_id')} resumed {e.get('resumed')} commit {e.get('source_commit')}")

    def val(src, s, key="paloma_macro_loss"):
        e = entries.get((src, s))
        return None if e is None else e.get(key)

    hw_check: list = []

    def diffs(pairs, key="paloma_macro_loss") -> dict:
        out = {}
        for s, ca, ba in pairs:
            a, b = val(ca, s, key), val(ba, s, key)
            if a is None or b is None:
                continue
            ha, hb = entries[(ca, s)].get("hardware"), entries[(ba, s)].get("hardware")
            if ha != "GB200" or hb != "GB200":
                if key == "paloma_macro_loss":
                    hw_check.append({"seed": s, "cand": ca, "bar": ba, "hw": [ha, hb], "diff": a - b})
                continue
            out[s] = a - b
        return out

    sets = {
        "oos9": [(s, "cand_bn3", "bar_bmt") for s in OOS_OLD] + [(s, "cand_bsx", "bar_bsx") for s in FRESH],
        "fresh6": [(s, "cand_bsx", "bar_bsx") for s in FRESH],
        "insample6": [(s, "cand_bn3", "bar_bmt") for s in OLD],
        "oos9_pckbar": [(s, "cand_bn3", "bar_pck") for s in OOS_OLD] + [(s, "cand_bsx", "bar_bsx") for s in FRESH],
        "all12": [(s, "cand_bn3", "bar_bmt") for s in OLD] + [(s, "cand_bsx", "bar_bsx") for s in FRESH],
    }
    paired = {name: stats(diffs(p)) for name, p in sets.items()}
    paired_tl = {name: stats(diffs(p, "train_loss_last50")) for name, p in sets.items()}
    prim = paired["oos9"]
    fresh_found = paired["fresh6"].get("n", 0)
    if prim.get("n", 0) < 2 or fresh_found == 0:
        raise SystemExit(f"bsx read: no usable fresh pairs (primary n={prim.get('n')}), missing {missing}; no result")

    metrics: dict = {PRIMARY: prim["mean"], "verdict_code": {"equivalence": 0.0, "tie": 1.0, "gap": 2.0}.get(
        verdict(prim), -1.0), "entries_found": float(len(entries)), "entries_missing": float(len(missing)),
        "fresh_pairs": float(fresh_found)}  # fmt: skip
    for name in sets:
        for tag, p in (("", paired[name]), ("train_last50/", paired_tl[name])):
            for st in ("mean", "sd", "lo95", "hi95", "n"):
                if st in p:
                    metrics[f"{tag}{name}/{st}"] = float(p[st])
    for (src, s), e in entries.items():
        metrics[f"loss/{src}/s{s}"] = e["paloma_macro_loss"]
    fresh_c = [val("cand_bsx", s) for s in FRESH if val("cand_bsx", s) is not None]
    fresh_b = [val("bar_bsx", s) for s in FRESH if val("bar_bsx", s) is not None]
    if fresh_c:
        metrics["cand_bsx/mean_s6_11"] = statistics.fmean(fresh_c)
    if fresh_b:
        metrics["bar_bsx/mean_s6_11"] = statistics.fmean(fresh_b)
    metrics["validation_loss"] = statistics.fmean(fresh_c) if fresh_c else prim["mean"]

    # internal state: throughput, validation loss and per-family end radius ratio (|W_end| / |W_0|), per cell (fresh)
    state: dict = {"hardware": {f"{src}/s{s}": e.get("hardware") for (src, s), e in entries.items()},
                   "hardware_check_pairs": hw_check}  # fmt: skip
    for src in ("cand_bsx", "bar_bsx"):
        rows = [entries[(src, s)] for s in FRESH if (src, s) in entries]
        if not rows:
            continue
        if tps := [r["tokens_per_second"] for r in rows if r.get("tokens_per_second")]:
            state[f"{src}/tokens_per_second"] = statistics.fmean(tps)
        state[f"{src}/validation_loss"] = statistics.fmean(r["paloma_macro_loss"] for r in rows)
        fams: dict = {}
        for r in rows:
            for fam, v in (r.get("family_radius_ratio") or {}).items():
                if v is not None and "stacked" not in fam:
                    fams.setdefault(fam, []).append(v)
        for fam, vs in fams.items():
            state[f"{src}/weight_matrix_norm_ratio/{fam}"] = statistics.fmean(vs)
        if fams:
            state[f"{src}/weight_matrix_norm_ratio_median"] = statistics.median(statistics.fmean(v) for v in fams.values())
    state["note"] = ("rotation per step (effective_angular_step) is not logged by the recipe; rot_read.py derives it "
                     "from the W&B |W| paths if needed")  # fmt: skip

    urls = [entries[(src, s)].get("tracking_url") for src in ("cand_bsx", "bar_bsx") for s in FRESH
            if (src, s) in entries]  # fmt: skip
    v = verdict(prim)
    result = {"metrics": metrics, "state": state, "cost": 0.0, "tracking_url": urls[0] if urls else "",
              "verdict": v, "verdicts": {n: verdict(p) for n, p in paired.items()}, "paired": paired,
              "paired_train_last50": paired_tl, "missing": [list(k) for k in missing], "tracking_urls": urls}  # fmt: skip
    (run_dir() / "result.json").write_text(json.dumps(result, indent=1, sort_keys=True))
    print(json.dumps(result, indent=1, sort_keys=True))
    log(f"primary (9 OOS seeds) {prim['mean']:+.5f} [{prim.get('lo95', float('nan')):+.5f}, "
        f"{prim.get('hi95', float('nan')):+.5f}] n={prim['n']}: {v}; missing {len(missing)}; hw-check pairs {len(hw_check)}")


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    os._exit(0)
