# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""belay-wn node sns (t0070): is there one best absolute matrix scale per slice at the d512 speedrun? Read-only.

Source: each finished d512 speedrun arm's W&B run (project understanding-sam/research-loop-belay-wn). The recipe's
watch logs ``params/norm/<leaf>`` per layer every 10 steps; the run summary holds the last logged value, which is the
final per-slice Frobenius norm (a slice = one layer of a stacked leaf). The hidden-norm hook's ``hidden/norm/<family>``
(layers summed in quadrature) names the Muon-group matrix families and is used as a consistency check:
sqrt(sum of the family's slice norms^2) must match it.

Cells (seed 0 and 1 norms; seeds 0-2 eval losses for the picks):
  MuonC + schedule (bsn/bmt/bm8): lambda 0.05, 0.1, 0.2, 0.4, 0.8 at LR x1; lambda 0.1 at LR x2.
  nonsi + schedule (bsn/bnr, bn3 if landed): r0 x0.25, 0.5, 0.71, 1, 1.41, 2 (+ x2.83, x4 found by name in W&B).
Learned-radius slices (the ones nonsi's r0 rescales): first-logged slice norm of nonsi r0 x2 over r0 x1 (seed 0) in
[1.8, 2.2]; frozen slices have ratio ~1. Primary slice set = learned-radius Muon-group slices; all Muon-group slices
are reported too.

Per cell: per-slice ratio to MuonC lambda 0.2 (same seed), median over slices; seeds 0-1 combined by the geometric
mean of the per-slice norms. Picks: MuonC = best seed 0-2 mean of eval/paloma/macro_loss among the MuonC cells read;
nonsi = best seed 0-2 mean among the r0 cells. best_cells_median_norm_ratio: m = median over slices of
nonsi_pick / MuonC lambda 0.2; the MuonC best band is [m(lambda 0.4), 1] (lambda 0.4 to 0.2); the metric is 1 if m is
inside the band, else max(m/edge, edge/m) to the nearer edge. Also reported against each of lambda 0.2, 0.4 and the
MuonC pick.
"""

from __future__ import annotations

import json
import math
import os
import re
import statistics
import sys
import time
from pathlib import Path

PROJECT = "understanding-sam/research-loop-belay-wn"
EVAL_KEY = "eval/paloma/macro_loss"
DIGITS = re.compile(r"[./](\d+)(?=[./]|$)")

# label -> {seed: W&B run id}; ids are the ledger rows' tracking_url last segment
MUONC = {
    "muonc_lam0.05": {0: "bs-r1726-d512-muonc-tld-m1-w0-05-a0-05-s0-n3030-1119180307",
                      1: "bs-r1727-d512-muonc-tld-m1-w0-05-a0-05-s1-n3030-1119180322",
                      2: "bs-r1728-d512-muonc-tld-m1-w0-05-a0-05-s2-n3030-1119180323"},
    "muonc_lam0.1": {0: "bs-r1679-d512-muonc-tld-m1-w0-1-a0-05-s0-n3030-1119173202",
                     1: "bs-r1684-d512-muonc-tld-m1-w0-1-a0-05-s1-n3030-1119173233",
                     2: "bs-r1689-d512-muonc-tld-m1-w0-1-a0-05-s2-n3030-1119173314"},
    "muonc_lam0.2": {0: "bs-r1732-d512-muonc-tld-m1-w0-2-a0-05-s0-n3030-1119180403",
                     1: "bs-r1733-d512-muonc-tld-m1-w0-2-a0-05-s1-n3030-1119180405",
                     2: "bs-r1734-d512-muonc-tld-m1-w0-2-a0-05-s2-n3030-1119180404"},
    "muonc_lam0.4": {0: "bs-r1756-d512-muonc-tld-m1-w0-4-a0-05-s0-n3030-1119180650",
                     1: "bs-r1757-d512-muonc-tld-m1-w0-4-a0-05-s1-n3030-1119180711",
                     2: "bs-r1758-d512-muonc-tld-m1-w0-4-a0-05-s2-n3030-1119180711"},
    "muonc_lam0.8": {0: "bs-r1807-d512-muonc-tld-m1-w0-8-a0-05-s0-n3030-1119183159",
                     1: "bs-r1808-d512-muonc-tld-m1-w0-8-a0-05-s1-n3030-1119183202",
                     2: "bs-r1809-d512-muonc-tld-m1-w0-8-a0-05-s2-n3030-1119183201"},
    "muonc_lam0.1_lr2": {0: "bs-r1768-d512-muonc-tld-m2-w0-1-a0-05-s0-n3030-1119182744",
                         1: "bs-r1769-d512-muonc-tld-m2-w0-1-a0-05-s1-n3030-1119182748",
                         2: "bs-r1770-d512-muonc-tld-m2-w0-1-a0-05-s2-n3030-1119182836"},
}
NONSI = {
    "nonsi_r0x0.25": {0: "bs-r1913-d512-nonsi-tld-m1-r1-i0-25-s0-n3030-1119210906",
                      1: "bs-r1914-d512-nonsi-tld-m1-r1-i0-25-s1-n3030-1119210901",
                      2: "bs-r1915-d512-nonsi-tld-m1-r1-i0-25-s2-n3030-1119210915"},
    "nonsi_r0x0.5": {0: "bs-r1895-d512-nonsi-tld-m1-r1-i0-5-s0-n3030-1119200015",
                     1: "bs-r1896-d512-nonsi-tld-m1-r1-i0-5-s1-n3030-1119200432",
                     2: "bs-r1897-d512-nonsi-tld-m1-r1-i0-5-s2-n3030-1119201621"},
    "nonsi_r0x0.71": {0: "bs-r1901-d512-nonsi-tld-m1-r1-i0-707107-s0-n3030-1119212046",
                      1: "bs-r1902-d512-nonsi-tld-m1-r1-i0-707107-s1-n3030-1119205251",
                      2: "bs-r1903-d512-nonsi-tld-m1-r1-i0-707107-s2-n3030-1119205253"},
    "nonsi_r0x1": {0: "bs-r1677-d512-nonsi-tld-s0-n3030-1119173145",
                   1: "bs-r1682-d512-nonsi-tld-s1-n3030-1119173215",
                   2: "bs-r1687-d512-nonsi-tld-s2-n3030-1119173255"},
    "nonsi_r0x1.41": {0: "bs-r1907-d512-nonsi-tld-m1-r1-i1-41421-s0-n3030-1119205326",
                      1: "bs-r1908-d512-nonsi-tld-m1-r1-i1-41421-s1-n3030-1119205325",
                      2: "bs-r1909-d512-nonsi-tld-m1-r1-i1-41421-s2-n3030-1119205324"},
    "nonsi_r0x2": {0: "bs-r1919-d512-nonsi-tld-m1-r1-i2-s0-n3030-1119210947",
                   1: "bs-r1920-d512-nonsi-tld-m1-r1-i2-s1-n3030-1119210924",
                   2: "bs-r1921-d512-nonsi-tld-m1-r1-i2-s2-n3030-1119212046"},
}
# bn3 (not in the ledger when this was written): found by run name. label tag i2-82843 = x2.82843, i4 = x4.
BN3_RE = r"d512-nonsi-tld-m1-r1-i(2-8[0-9]*|4)-s([0-2])-n3030"
BN3_LABEL = {"4": "nonsi_r0x4"}
NORM_SEEDS = (0, 1)
PICK_SEEDS = (0, 1, 2)
REF = "muonc_lam0.2"


def log(msg: str) -> None:
    print(f"[sns_read {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def run_dir() -> Path:
    path = Path(os.environ.get("LOOP_RUN_DIR", "/tmp/sns"))
    path.mkdir(parents=True, exist_ok=True)
    return path


def progress(fraction: float, **metrics) -> None:
    with open(run_dir() / "progress.jsonl", "a") as f:
        f.write(json.dumps({"fraction": round(fraction, 4), "metrics": metrics}) + "\n")


def family_of(name: str) -> str:
    name = DIGITS.sub("", name.replace("/", "."))
    return ".".join(t for t in name.split(".") if t and t != "stacked")


def slice_of(name: str) -> str:
    return ",".join(DIGITS.findall(name.replace("/", ".")))


def as_float(v):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def summary(api, run_id: str) -> dict:
    run = api.run(f"{PROJECT}/{run_id}")
    raw = dict(run.summary.items())
    if not raw:
        raise RuntimeError(f"{run_id}: empty W&B summary")
    out = {"state": run.state, "step": as_float(raw.get("_step")), "loss": as_float(raw.get(EVAL_KEY)),
           "slices": {}, "whole": {}, "hidden": {}}  # fmt: skip
    for k, v in raw.items():
        x = as_float(v)
        if x is None or not isinstance(k, str):
            continue
        if k.startswith("params/norm/"):
            leaf = k.removeprefix("params/norm/")
            fam, sl = family_of(leaf), slice_of(leaf)
            if sl:
                out["slices"].setdefault(fam, {})[sl] = x
            else:
                out["whole"][fam] = x
        elif k.startswith("hidden/norm/"):
            out["hidden"][family_of(k.removeprefix("hidden/norm/"))] = x
    for fam, x in out["whole"].items():  # a 2-D (unstacked) leaf is one slice
        out["slices"].setdefault(fam, {"": x})
    for fam, sl in list(out["slices"].items()):
        # the shared MLP is logged per layer and again per (layer, shared expert): keep the layer-level ids only,
        # so a slice is one layer of the stack (else each layer counts twice, sqrt 2 over hidden/norm)
        depth = min(len(k.split(",")) if k else 0 for k in sl)
        out["slices"][fam] = {k: v for k, v in sl.items() if (len(k.split(",")) if k else 0) == depth}
    log(f"{run_id}: state={run.state} step={out['step']} loss={out['loss']} slice families={len(out['slices'])} "
        f"whole={len(out['whole'])} hidden={len(out['hidden'])}")  # fmt: skip
    return out


def first_slices(api, run_id: str, keys: list[str]) -> dict:
    """First logged per-slice norm (step 0 watch) for the given params/norm keys."""
    run = api.run(f"{PROJECT}/{run_id}")
    first: dict[str, tuple[int, float]] = {}
    for i in range(0, len(keys), 100):
        chunk = keys[i : i + 100]
        for row in run.scan_history(keys=["_step", *chunk], min_step=0, max_step=60, page_size=1000):
            step = row.get("_step")
            for k in chunk:
                x = as_float(row.get(k))
                if x is not None and step is not None and (k not in first or step < first[k][0]):
                    first[k] = (int(step), x)
    out = {}
    for k, (_, x) in first.items():
        leaf = k.removeprefix("params/norm/")
        out[(family_of(leaf), slice_of(leaf))] = x
    return out


def find_bn3(api) -> dict:
    found: dict[str, dict[int, tuple[str, float]]] = {}
    try:
        runs = list(api.runs(PROJECT, filters={"display_name": {"$regex": BN3_RE}}))
    except Exception as exc:  # noqa: BLE001
        log(f"bn3 search by display_name failed ({exc!r}); trying name")
        runs = []
    try:
        runs += list(api.runs(PROJECT, filters={"name": {"$regex": BN3_RE}}))
    except Exception as exc:  # noqa: BLE001
        log(f"bn3 search by name failed ({exc!r})")
    for run in runs:
        m = re.search(BN3_RE, run.id) or re.search(BN3_RE, run.name or "")
        if not m or run.state != "finished" or as_float(run.summary.get(EVAL_KEY)) is None:
            continue
        tag, seed = m.group(1), int(m.group(2))
        label = BN3_LABEL.get(tag, "nonsi_r0x2.83")
        rnum = int(re.match(r"bs-r(\d+)", run.id).group(1)) if re.match(r"bs-r(\d+)", run.id) else 0
        prev = found.get(label, {}).get(seed)
        if prev is None or rnum > prev[1]:  # a resend's later row wins
            found.setdefault(label, {})[seed] = (run.id, rnum)
    return {label: {s: v[0] for s, v in seeds.items()} for label, seeds in found.items()}


def gmean(xs):
    return math.exp(sum(math.log(x) for x in xs) / len(xs))


def main() -> None:
    import wandb

    check = "--check" in sys.argv
    wait_bn3_h = float(os.environ.get("SNS_WAIT_BN3_H", "0"))
    api = wandb.Api(timeout=120)
    if check:
        s = summary(api, MUONC[REF][0])
        fams = sorted(s["slices"])
        log(f"CHECK families with slices: {fams}")
        for fam in fams[:4]:
            log(f"CHECK {fam}: {sorted(s['slices'][fam].items())[:6]}")
        log(f"CHECK whole-leaf keys: {sorted(s['whole'])[:10]}")
        log(f"CHECK hidden families: {sorted(s['hidden'])}")
        missing = sorted(set(s["hidden"]) - set(s["slices"]))
        log(f"CHECK hidden families without slices: {missing}")
        log(f"CHECK bn3 runs found now: {find_bn3(api)}")
        ok = bool(s["slices"]) and bool(s["hidden"])
        (run_dir() / "result.json").write_text(json.dumps({"metrics": {"check_ok": float(ok)}, "state": {}, "cost": 0.01,
                                                            "tracking_url": f"https://wandb.ai/{PROJECT}"}))  # fmt: skip
        sys.exit(0 if ok else 3)

    nonsi = dict(NONSI)
    deadline = time.time() + wait_bn3_h * 3600
    while True:
        bn3 = find_bn3(api)
        complete = all(len(bn3.get(lab, {})) == len(PICK_SEEDS) for lab in ("nonsi_r0x2.83", "nonsi_r0x4"))
        log(f"bn3 runs found: {bn3}")
        if complete or time.time() >= deadline:
            break
        progress(0.0, waiting_for="bn3", found=sum(len(v) for v in bn3.values()))
        time.sleep(600)
    nonsi.update(bn3)
    cells = {**MUONC, **nonsi}

    sums: dict[str, dict[int, dict]] = {}
    errors = []
    todo = [(lab, s) for lab, seeds in cells.items() for s in seeds]
    for i, (lab, s) in enumerate(todo):
        try:
            sums.setdefault(lab, {})[s] = summary(api, cells[lab][s])
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{lab} s{s}: {exc!r}")
            log(f"READ ERROR {lab} s{s}: {exc!r}")
        progress(0.8 * (i + 1) / len(todo))

    metrics: dict = {"read_errors": float(len(errors))}
    state: dict = {}
    # ---- picks by seed 0-2 eval loss
    def mean_loss(lab):
        xs = [sums[lab][s]["loss"] for s in PICK_SEEDS if s in sums.get(lab, {}) and sums[lab][s]["loss"] is not None]
        return statistics.mean(xs) if len(xs) == len(PICK_SEEDS) else None

    for lab in cells:
        ml = mean_loss(lab)
        if ml is not None:
            metrics[f"cell/{lab}/loss_mean_s0_2"] = ml
    mc = {lab: mean_loss(lab) for lab in MUONC if mean_loss(lab) is not None}
    ns = {lab: mean_loss(lab) for lab in nonsi if mean_loss(lab) is not None}
    if not mc or not ns:
        raise RuntimeError(f"no picks: muonc {mc} nonsi {ns}; errors {errors}")
    muonc_pick, nonsi_pick = min(mc, key=mc.get), min(ns, key=ns.get)
    log(f"picks: MuonC {muonc_pick} ({mc[muonc_pick]:.5f}), nonsi {nonsi_pick} ({ns[nonsi_pick]:.5f})")
    state["muonc_pick"], state["nonsi_pick"] = muonc_pick, nonsi_pick
    edge = [lab for lab, pick in (("muonc", muonc_pick), ("nonsi", nonsi_pick))
            if pick in ("muonc_lam0.8", "muonc_lam0.05", "nonsi_r0x0.25", max(nonsi, key=lambda l: float(l.split("x")[1])))]  # fmt: skip
    state["picks_at_grid_edge"] = edge

    # ---- slice sets
    ref0 = sums[REF][0]
    matrix_fams = sorted(set(ref0["hidden"]) & set(ref0["slices"]))
    if not matrix_fams:
        print(f"[sns_read] MuonC lambda 0.2 run carries no per-slice params/norm for the hidden/norm families; "
              f"slice families {sorted(ref0['slices'])[:20]}, hidden {sorted(ref0['hidden'])[:20]}", flush=True)
        (run_dir() / "result.json").write_text(json.dumps({"metrics": {"norms_available": 0.0}, "state": {}, "cost": 0.05,
                                                            "tracking_url": f"https://wandb.ai/{PROJECT}"}))  # fmt: skip
        sys.exit(4)
    # the raw keys for step-0 reads: rebuild from the summary of r0x2 and r0x1 seed 0
    run2 = api.run(f"{PROJECT}/{nonsi['nonsi_r0x2'][0]}")
    raw_keys = [k for k in run2.summary.keys() if isinstance(k, str) and k.startswith("params/norm/")
                and family_of(k.removeprefix("params/norm/")) in matrix_fams]  # fmt: skip
    f2 = first_slices(api, nonsi["nonsi_r0x2"][0], raw_keys)
    f1 = first_slices(api, nonsi["nonsi_r0x1"][0], raw_keys)
    progress(0.9)
    learned, frozen, unclear = set(), set(), set()
    init_ratio = {}
    for key in f2:
        if key in f1 and f1[key] > 0:
            r = f2[key] / f1[key]
            init_ratio[key] = r
            (learned if 1.8 <= r <= 2.2 else frozen if 0.95 <= r <= 1.05 else unclear).add(key)
    fam_class = {}
    for fam in matrix_fams:
        cl = sorted({("learned" if (fam, sl) in learned else "frozen" if (fam, sl) in frozen else "unclear")
                     for sl in ref0["slices"][fam]})  # fmt: skip
        fam_class[fam] = "/".join(cl)
    state["family_class"] = fam_class
    metrics["slices_learned"], metrics["slices_frozen"], metrics["slices_unclear"] = len(learned), len(frozen), len(unclear)
    log(f"slice classes: learned {len(learned)}, frozen {len(frozen)}, unclear {len(unclear)}; per family {fam_class}")
    if not learned:
        raise RuntimeError("no learned-radius slices found from the step-0 r0 x2 / x1 ratio")

    # ---- consistency: slices vs hidden/norm family totals
    worst = 0.0
    diffs = []
    for lab, seeds in sums.items():
        for s, sm in seeds.items():
            for fam in matrix_fams:
                if fam in sm["slices"] and fam in sm["hidden"] and sm["hidden"][fam] > 0:
                    tot = math.sqrt(sum(v * v for v in sm["slices"][fam].values()))
                    d = tot / sm["hidden"][fam] - 1
                    diffs.append((abs(d), lab, s, fam, tot, sm["hidden"][fam], sm["whole"].get(fam)))
                    worst = max(worst, abs(d))
    diffs.sort(reverse=True)
    for d, lab, s, fam, tot, hid, whole in diffs[:25]:
        log(f"consistency {lab} s{s} {fam}: slices {tot:.4f} hidden {hid:.4f} whole-leaf {whole} rel {d:.4f}")
    fam_worst = {}
    for d, lab, s, fam, *_ in diffs:
        fam_worst[fam] = max(fam_worst.get(fam, 0.0), d)
    state["slices_vs_hidden_norm_worst_by_family"] = fam_worst
    metrics["slices_vs_hidden_norm_max_rel_diff"] = worst
    log(f"slice totals vs hidden/norm: max relative difference {worst:.4f}")

    # ---- per-cell slice norms (geometric mean over NORM_SEEDS) and ratios to lambda 0.2
    all_keys = sorted((fam, sl) for fam in matrix_fams for sl in ref0["slices"][fam])
    sets = {"learned": sorted(learned & set(all_keys)), "all": all_keys}

    def cell_norms(lab, seeds=NORM_SEEDS):
        out = {}
        for key in all_keys:
            xs = [sums[lab][s]["slices"].get(key[0], {}).get(key[1]) for s in seeds if s in sums.get(lab, {})]
            xs = [x for x in xs if x is not None and x > 0]
            if len(xs) == len(seeds):
                out[key] = gmean(xs)
        return out

    norms = {lab: cell_norms(lab) for lab in cells}
    norms_s = {s: {lab: cell_norms(lab, (s,)) for lab in cells} for s in NORM_SEEDS}

    def med_ratio(a, b, which, table=None):
        table = table or norms
        rs = [table[a][k] / table[b][k] for k in sets[which] if k in table.get(a, {}) and k in table.get(b, {})]
        return (statistics.median(rs), len(rs)) if rs else (None, 0)

    for lab in cells:
        for which in sets:
            m, n = med_ratio(lab, REF, which)
            if m is not None:
                metrics[f"cell/{lab}/median_ratio_to_lam0.2/{which}"] = m
                metrics[f"cell/{lab}/n_slices/{which}"] = n
            for s in NORM_SEEDS:
                ms, _ = med_ratio(lab, REF, which, norms_s[s])
                if ms is not None:
                    metrics[f"cell/{lab}/median_ratio_to_lam0.2/{which}/s{s}"] = ms
        # per family median ratio (learned + all), compact
        for fam in matrix_fams:
            rs = [norms[lab][k] / norms[REF][k] for k in all_keys if k[0] == fam and k in norms[lab] and k in norms[REF]]
            if rs:
                state[f"ratio_to_lam0.2/{lab}/{fam}"] = statistics.median(rs)
        sl = [norms[lab][k] for k in sets["learned"] if k in norms[lab]]
        if sl:
            state[f"median_slice_norm/{lab}/learned"] = statistics.median(sl)

    def sym(x):
        return max(x, 1 / x)

    # ---- the node's reads
    for which in sets:
        m_n, _ = med_ratio(nonsi_pick, REF, which)
        m_04, _ = med_ratio("muonc_lam0.4", REF, which)
        m_pk, _ = med_ratio(nonsi_pick, muonc_pick, which)
        lo, hi = min(m_04, 1.0), max(m_04, 1.0)
        band = 1.0 if lo <= m_n <= hi else (lo / m_n if m_n < lo else m_n / hi)
        suffix = "" if which == "learned" else "/all"
        metrics[f"best_cells_median_norm_ratio{suffix}"] = band
        metrics[f"nonsi_pick_over_lam0.2_median{suffix}"] = m_n
        metrics[f"nonsi_pick_over_lam0.4_median{suffix}"] = med_ratio(nonsi_pick, "muonc_lam0.4", which)[0]
        metrics[f"nonsi_pick_over_muonc_pick_median{suffix}"] = m_pk
        metrics[f"best_cells_sym_ratio_vs_lam0.2{suffix}"] = sym(m_n)
        metrics[f"best_cells_sym_ratio_vs_lam0.4{suffix}"] = sym(metrics[f"nonsi_pick_over_lam0.4_median{suffix}"])
        metrics[f"sqrt_law_lam0.1_over_lam0.2{suffix}"] = med_ratio("muonc_lam0.1", REF, which)[0]
        metrics[f"sqrt_law_lam0.2_over_lam0.4{suffix}"] = med_ratio(REF, "muonc_lam0.4", which)[0]
        metrics[f"sqrt_law_lam0.4_over_lam0.8{suffix}"] = med_ratio("muonc_lam0.4", "muonc_lam0.8", which)[0]
        metrics[f"sqrt_law_lam0.05_over_lam0.1{suffix}"] = med_ratio("muonc_lam0.05", "muonc_lam0.1", which)[0]
        metrics[f"lr2_over_lr1_at_lam0.1{suffix}"] = med_ratio("muonc_lam0.1_lr2", "muonc_lam0.1", which)[0]
        metrics[f"nonsi_r0x2_over_r0x1_median{suffix}"] = med_ratio("nonsi_r0x2", "nonsi_r0x1", which)[0]
        for lab in nonsi:
            r, _ = med_ratio(lab, "nonsi_r0x1", which)
            if r is not None and lab != "nonsi_r0x1":
                mult = float(lab.split("x")[1])
                metrics[f"r0_retention/{lab}{suffix}"] = math.log(r) / math.log(mult)  # 1 keeps r0, 0 forgets it
    # per-seed version of the primary metric
    for s in NORM_SEEDS:
        m_n, _ = med_ratio(nonsi_pick, REF, "learned", norms_s[s])
        m_04, _ = med_ratio("muonc_lam0.4", REF, "learned", norms_s[s])
        lo, hi = min(m_04, 1.0), max(m_04, 1.0)
        metrics[f"best_cells_median_norm_ratio/s{s}"] = 1.0 if lo <= m_n <= hi else (lo / m_n if m_n < lo else m_n / hi)

    b = metrics["best_cells_median_norm_ratio"]
    grow = metrics["nonsi_r0x2_over_r0x1_median"]
    shared = "shared" if (b <= 1.25 and grow > 1) else "refuted" if (b > 1.5 or grow <= 1) else "in_between"
    sq = metrics["sqrt_law_lam0.1_over_lam0.2"]
    state["verdict_shared_scale"] = shared
    state["verdict_sqrt_law"] = "holds" if 1.2 <= sq <= 1.6 else "refuted"
    state["read_errors"] = errors
    state["bn3_cells_found"] = {lab: sorted(seeds) for lab, seeds in bn3.items()}
    # state variables the campaign watches: weight_matrix_norm (median learned slice norm of each pick)
    state["weight_matrix_norm/muonc_pick"] = state.get(f"median_slice_norm/{muonc_pick}/learned")
    state["weight_matrix_norm/nonsi_pick"] = state.get(f"median_slice_norm/{nonsi_pick}/learned")
    log(f"verdict: shared scale {shared} (metric {b:.4f}, r0x2/x1 {grow:.4f}); sqrt law {state['verdict_sqrt_law']} ({sq:.4f})")
    for k in sorted(metrics):
        if not k.startswith("cell/") or "/s" not in k.split("/")[-1]:
            print(f"  {k} = {metrics[k]}")
    result = {"metrics": metrics, "state": state, "cost": 0.05 + wait_bn3_h * 0.0,
              "tracking_url": f"https://wandb.ai/{PROJECT}"}  # fmt: skip
    (run_dir() / "result.json").write_text(json.dumps(result, indent=1, default=str))
    progress(1.0, best_cells_median_norm_ratio=b)
    if wait_bn3_h > 0 and not bn3:
        log("this copy waits for bn3 and found none of its runs; not a result")
        sys.exit(5)
    if errors:
        log(f"{len(errors)} read errors: {errors}")
        sys.exit(6)


if __name__ == "__main__":
    main()
