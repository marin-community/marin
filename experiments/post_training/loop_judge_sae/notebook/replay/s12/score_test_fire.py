"""§12.6 step 3 scoring: TEST fire evaluation under the full §12.14/§12.19 bar.

recall (static-missed positives b∪c1, L+R reference), precision (chargeable
b∪c1), pass-FF (d∪a′) under BOTH the stratum rule and the confirmed-only rule
(§12.19), Wilson 95% CIs on every bar metric, fixture verdict reported
separately (§12.8). Reference completion identical to score_arms (proportional
scenario).

Usage: score_test_fire.py [--retest-only]
"""

import argparse
import hashlib
import json
import random
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
LR = ("looping", "rambling")
FIRE = HERE / "test_fire_R2_glm53flash.jsonl"
RETEST_OUT = HERE / "retest_test_R2_glm53flash.jsonl"
SEED = 20261130


def jf(r, c):
    v = r.get("verdict")
    return bool(isinstance(v, dict) and isinstance(v.get(c), dict) and v[c].get("flag"))


def wilson(s, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p = s / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    hw = z * (p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5 / d
    return max(0.0, c - hw), min(1.0, c + hw)


def load_reference():
    """Two references: (static L+R for recall/precision; confirmed-FF for the
    §12.19 pass-FF) — both with the score_arms proportional completion."""
    labels = {(r["dump"], r["uid"]): r for r in
              (json.loads(l) for l in (HERE / "labels_v2.jsonl").read_text().splitlines())}
    adj = {(r["dump"], r["uid"], r["category"]): r["adjudicated"] for r in
           (json.loads(l) for l in (HERE / "adjudicated_v2.jsonl").read_text().splitlines())
           if r["adjudicated"] is not None}

    def side(v, c):
        return bool(isinstance(v, dict) and isinstance(v.get(c), dict) and v[c].get("flag"))

    def static_ref(key):
        r = labels.get(key)
        if r is None:
            return {c: False for c in LR}
        out = {}
        for c in LR:
            ds = side(r["deepseek"]["verdict"], c)
            ki = side(r["kimi"]["verdict"], c)
            if ds == ki:
                out[c] = ds
            elif (key[0], key[1], c) in adj:
                out[c] = adj[(key[0], key[1], c)]
            else:
                h = int(hashlib.sha256(f"{key}|{c}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
                sampled = [json.loads(l) for l in (HERE / "adjudicated_v2.jsonl").read_text().splitlines()]
                rate = sum(1 for x in sampled if x["adjudicated"] is True) / len(sampled)
                out[c] = h < rate
        return out

    mlabels = {(r["dump"], r["uid"]): r for r in
               (json.loads(l) for l in (HERE / "micro210_labels.jsonl").read_text().splitlines())}
    madj = {(r["dump"], r["uid"], r["category"]): r["adjudicated"] for r in
            (json.loads(l) for l in (HERE / "micro210_adjudicated.jsonl").read_text().splitlines())
            if r["adjudicated"] is not None}
    msampled = [r for r in
                (json.loads(l) for l in (HERE / "micro210_adjudicated.jsonl").read_text().splitlines())
                if r["adjudicated"] is not None]
    mrate = (sum(1 for x in msampled if x["adjudicated"] is True) / len(msampled)) if msampled else 0.0

    def confirmed_ref(key):
        r = mlabels.get(key)
        if r is None:
            return None
        out = {}
        for c in LR:
            ds = side(r["deepseek"]["verdict"], c)
            ki = side(r["kimi"]["verdict"], c)
            if ds == ki:
                out[c] = ds
            elif (key[0], key[1], c) in madj:
                out[c] = madj[(key[0], key[1], c)]
            else:
                h = int(hashlib.sha256(f"{key[0]}|{key[1]}|{c}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
                out[c] = h < mrate
        return out

    return static_ref, confirmed_ref


def main():
    static_ref, confirmed_ref = load_reference()
    rows = [json.loads(l) for l in FIRE.read_text().splitlines()]
    fixture = next((r for r in rows if r.get("fixture")), None)
    test = [r for r in rows if not r.get("fixture")]

    missed = [r for r in test if r["stratum"] in ("b", "c1")]
    pos = hit = 0
    for r in missed:
        rf = static_ref((r["dump"], r["uid"]))
        if any(rf[c] for c in LR):
            pos += 1
            if any(jf(r, c) for c in LR):
                hit += 1
    flagged_ch = [r for r in missed if any(jf(r, c) for c in LR)]
    tp = sum(1 for r in flagged_ch if any(static_ref((r["dump"], r["uid"]))[c] for c in LR))

    passing = [r for r in test if r["stratum"] in ("d", "a_prime")]
    fl_pass = [r for r in passing if any(jf(r, c) for c in LR)]
    n_conf = 0
    for r in fl_pass:
        rf = confirmed_ref((r["dump"], r["uid"]))
        if rf is not None and not (rf["looping"] or rf["rambling"]):
            n_conf += 1

    recall = hit / pos if pos else float("nan")
    precision = tp / len(flagged_ch) if flagged_ch else float("nan")
    pff_old = len(fl_pass) / len(passing) if passing else float("nan")
    pff_conf = n_conf / len(passing) if passing else float("nan")

    print("TEST fire — R2:glm53flash (defaults point), 238 rows + fixture")
    print(f"  fail-closed: {sum(1 for r in test if r['verdict'] is None)}")
    print(f"  recall on static-missed (b∪c1): {hit}/{pos} = {recall:.3f} Wilson {wilson(hit, pos)}   [bar ≥0.30]")
    print(f"  precision (chargeable): {tp}/{len(flagged_ch)} = {precision:.3f} Wilson {wilson(tp, len(flagged_ch))}   [bar ≥0.90]")
    print(f"  pass-FF stratum (d∪a′): {len(fl_pass)}/{len(passing)} = {pff_old:.3f} Wilson {wilson(len(fl_pass), len(passing))}")
    print(f"  pass-FF CONFIRMED (§12.19): {n_conf}/{len(passing)} = {pff_conf:.3f} Wilson {wilson(n_conf, len(passing))}   [bar ≤0.03]")
    if fixture is not None:
        v = fixture["verdict"]
        fx = {c: jf(fixture, c) for c in LR}
        print(f"  fixture (.735/val75 uid177, passing occurrence): looping={fx['looping']} rambling={fx['rambling']}"
              + ("  → pass-with-loop (outcome gate protects; §12.8 fixture reported)" if any(fx.values()) else "  → clean pass verdict"))

    out = {"recall": recall, "recall_hits": hit, "recall_pos": pos,
           "precision": precision, "precision_tp": tp, "precision_flagged": len(flagged_ch),
           "pass_ff_stratum": pff_old, "pass_ff_confirmed": pff_conf,
           "confirmed_ff": n_conf, "flagged_pass": len(fl_pass), "passing": len(passing),
           "n": len(test), "fail_closed": sum(1 for r in test if r["verdict"] is None),
           "fixture_flagged": {c: jf(fixture, c) for c in LR} if fixture else None}
    (HERE / "test_fire_metrics.json").write_text(json.dumps(out, indent=1))
    print(f"-> test_fire_metrics.json")


if __name__ == "__main__":
    main()
