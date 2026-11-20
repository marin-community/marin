# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""belay-wn node pck: is psn's bar shift (+0.0071 on seed 2) hardware or psn's commit?

psn's bar (MuonC + tl-d's schedule, lambda 0.4, LR x1, aux decay 0.05, d512 speedrun, 3030 steps) read 3.03377 on
H100 at psn's commit (r2022, seed 2) against 3.02666 on GB200 at bmt's commit 5bec82d63 (r1758). pck reruns that bar
on GB200 at psn's training code (seeds 0-5; seed 2 is the pre-registered one) into its own index (``LAD_INDEX``).

The read pairs, seed by seed:
  commit effect at fixed hardware (GB200):  pck (psn's code)   - bmt (bmt's code)   [index-bmt]
  hardware effect at fixed code (psn's):    psn H100            - pck GB200         [index-psn]
on Paloma macro loss and on the last-50-step train loss (same seed = same batches, so the train-loss gap is a
low-noise check). Seed 2 gives the plan's metric ``pck_minus_gb200_reference``.

Run: ``env LAD_INDEX=.../index-pck ARM_MODULE=experiments.belay_loop.pck_read bash experiments/belay_loop/arm.sh cpu``
"""

from __future__ import annotations

import json
import math
import os
import statistics
import sys
import time

from experiments.belay_loop.speedrun_arm import BASELINE_STEPS, LAD_INDEX, ladder_label, log, progress, read_json, run_dir

ROOT = "s3://marin-us-east-04a/kaiyuew/research-loop"
BMT_INDEX = f"{ROOT}/index-bmt"
PSN_INDEX = f"{ROOT}/index-psn"
SEEDS = (0, 1, 2, 3, 4, 5)
MAIN_SEED = 2
PSN_H100_S2 = 3.033766508102417  # r2022
GB200_REF_S2 = 3.026655673980713  # r1758
TOL = 0.002
T975 = (12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365)


def paired(a: dict, b: dict) -> dict:
    seeds = sorted(set(a) & set(b))
    d = [a[s] - b[s] for s in seeds]
    out = {"n": len(d), "per_seed": {str(s): x for s, x in zip(seeds, d)}}
    if d:
        out["mean"] = statistics.fmean(d)
    if len(d) > 1:
        sd = statistics.stdev(d)
        half = T975[len(d) - 1] * sd / math.sqrt(len(d))
        out.update(sd=sd, lo95=out["mean"] - half, hi95=out["mean"] + half)
    return out


def family_gap(a: dict, b: dict) -> dict:
    """Largest relative gap in each run's end-of-run family radius ratio (|W_end| / |W_0|), on shared families."""
    ra, rb = a.get("family_radius_ratio") or {}, b.get("family_radius_ratio") or {}
    gaps = {k: ra[k] / rb[k] - 1.0 for k in ra if k in rb and rb[k]}
    if not gaps:
        return {}
    worst = max(gaps, key=lambda k: abs(gaps[k]))
    return {"max_abs_rel": abs(gaps[worst]), "worst_family": worst,
            "median_abs_rel": statistics.median(abs(v) for v in gaps.values())}  # fmt: skip


def main() -> None:
    label = ladder_label("muonc-tld", 1.0, 0.4, 0.05, BASELINE_STEPS)[0]
    indexes = {"pck": LAD_INDEX, "bmt": BMT_INDEX, "psn": PSN_INDEX}
    if indexes["pck"].rstrip("/").split("/")[-1] != "index-pck":
        raise SystemExit(f"LAD_INDEX must be index-pck, got {LAD_INDEX}")
    wait_h = float(os.environ.get("LAD_WAIT_H", "2"))
    deadline = time.time() + wait_h * 3600
    entries: dict = {}
    while True:
        for name, index in indexes.items():
            for seed in SEEDS:
                if (name, seed) in entries:
                    continue
                url = f"{index}/d512-{label}-s{seed}-n{BASELINE_STEPS}.json"
                try:
                    e = read_json(url)
                except Exception as exc:  # noqa: BLE001
                    log(f"{url} unreadable now: {exc!r}")
                    e = None
                if e and e.get("paloma_macro_loss") is not None and e.get("num_steps") == BASELINE_STEPS:
                    entries[(name, seed)] = e
        missing = [(n, s) for n in indexes for s in SEEDS if (n, s) not in entries]
        progress(len(entries) / (len(indexes) * len(SEEDS)), found=len(entries), missing=len(missing))
        if not missing or time.time() > deadline:
            break
        log(f"waiting for {len(missing)} index entries: {missing}")
        time.sleep(300)
    if ("pck", MAIN_SEED) not in entries or ("bmt", MAIN_SEED) not in entries:
        raise SystemExit(f"pck read: seed {MAIN_SEED} pck or bmt entry missing ({missing}); no result")

    loss = {n: {s: entries[(n, s)]["paloma_macro_loss"] for s in SEEDS if (n, s) in entries} for n in indexes}
    tl50 = {n: {s: entries[(n, s)]["train_loss_last50"] for s in SEEDS
                if (n, s) in entries and entries[(n, s)].get("train_loss_last50") is not None} for n in indexes}  # fmt: skip
    hw = {f"{n}/s{s}": entries[(n, s)].get("hardware") for (n, s) in entries}
    for (n, s), e in entries.items():
        log(f"{n} s{s}: paloma {e['paloma_macro_loss']:.5f} hardware {e.get('hardware')} run {e.get('loop_run_id')} "
            f"resumed {e.get('resumed')} commit {e.get('source_commit')}")
    if any(entries[("pck", s)].get("hardware") != "GB200" for s in SEEDS if ("pck", s) in entries):
        log(f"WARNING: a pck run is not on GB200: {hw}")

    pck2 = loss["pck"][MAIN_SEED]
    metrics: dict = {
        "pck_s2_paloma_macro_loss": pck2,
        "validation_loss": pck2,
        "pck_minus_gb200_reference": pck2 - GB200_REF_S2,
        "pck_minus_psn_h100": pck2 - PSN_H100_S2,
        "runs_found": float(len(entries)),
        "runs_missing": float(len(missing)),
    }
    for n in indexes:
        for s, v in loss[n].items():
            metrics[f"loss/{n}/s{s}"] = v
    commit = paired(loss["pck"], loss["bmt"])  # psn's code - bmt's code, both GB200
    hardware = paired(loss["psn"], loss["pck"])  # H100 - GB200, both psn's code
    commit_tl = paired(tl50["pck"], tl50["bmt"])
    hardware_tl = paired(tl50["psn"], tl50["pck"])
    for key, p in (("commit_effect_gb200", commit), ("hardware_effect_psn_code", hardware),
                   ("commit_effect_gb200_train_last50", commit_tl), ("hardware_effect_psn_code_train_last50", hardware_tl)):
        for stat in ("mean", "sd", "lo95", "hi95", "n"):
            if stat in p:
                metrics[f"{key}/{stat}"] = float(p[stat])
    d = metrics["pck_minus_gb200_reference"]
    if abs(d) <= TOL:
        verdict = "hardware"
    elif abs(pck2 - PSN_H100_S2) <= TOL:
        verdict = "commit"
    else:
        verdict = "in_between"
    metrics["verdict_hardware"] = float(verdict == "hardware")
    metrics["verdict_commit"] = float(verdict == "commit")
    state = {"validation_loss": pck2, "hardware": hw,
             "end_radius_gap_pck_vs_bmt_s2": family_gap(entries[("pck", MAIN_SEED)], entries[("bmt", MAIN_SEED)])}
    if ("psn", MAIN_SEED) in entries:
        state["end_radius_gap_psn_vs_pck_s2"] = family_gap(entries[("psn", MAIN_SEED)], entries[("pck", MAIN_SEED)])
    for s in SEEDS:
        if ("pck", s) in entries:
            state[f"tokens_per_second/pck/s{s}"] = entries[("pck", s)].get("tokens_per_second")
    urls = [entries[("pck", s)].get("tracking_url") for s in SEEDS if ("pck", s) in entries]
    result = {"metrics": metrics, "state": state, "cost": 0.0, "tracking_url": urls[0] if urls else "",
              "verdict": verdict, "paired": {"commit_effect_gb200": commit, "hardware_effect_psn_code": hardware,
                                             "commit_effect_gb200_train_last50": commit_tl,
                                             "hardware_effect_psn_code_train_last50": hardware_tl},
              "tracking_urls": urls, "missing": missing}  # fmt: skip
    (run_dir() / "result.json").write_text(json.dumps(result, indent=1, sort_keys=True))
    print(json.dumps(result, indent=1, sort_keys=True))
    log(f"verdict {verdict}: pck s2 {pck2:.5f}, minus GB200 ref {d:+.5f}, minus psn H100 {pck2 - PSN_H100_S2:+.5f}")


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    os._exit(0)
