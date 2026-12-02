"""§12 stage 3: R3 per-category confidence thresholds, tuned on DEV only (DESIGN §12.3).

Zero new model calls: R0's stored §11.7 verdicts (judge_v2.jsonl) include
per-category confidence; thresholds flag only when flag AND confidence >= tau_c.

Pre-registered: grid tau in {0.5, 0.6, 0.7, 0.8, 0.9} (plus no-threshold
baseline 0.0 = R0); objective = maximize DEV precision subject to
recall >= 0.50 and pass-FF <= 0.01, tie-break higher recall.

Reference status: the off-policy repair gate FAILED (raw inter-labeler
kappa -0.018 < 0.6), so off-policy is unmeasurable and tau_off_policy is
permanently out of scope for §12; thresholds are tuned for looping and
rambling against the L+R reference only, matching how every arm is scored.
"""

import json
import itertools
from pathlib import Path

HERE = Path(__file__).resolve().parent
JUDGE = HERE / "judge_v2.jsonl"
LABELS = HERE / "labels_v2.jsonl"
ADJ = HERE / "adjudicated_v2.jsonl"
SPLIT = HERE / "split.jsonl"
OUT = HERE / "r3_tuning.json"

CATEGORIES = ("looping", "rambling", "off_policy")
GRID = (0.0, 0.5, 0.6, 0.7, 0.8, 0.9)


def flags_conf(verdict, tau):
    """Category flagged under threshold tau: flag AND confidence >= tau."""
    out = {}
    for c in CATEGORIES:
        cell = verdict.get(c) if isinstance(verdict, dict) else None
        flagged = bool(isinstance(cell, dict) and cell.get("flag"))
        conf = float(cell.get("confidence") or 0.0) if isinstance(cell, dict) else 0.0
        out[c] = flagged and conf >= tau
    return out


def wilson(s, n, z=1.96):
    import math
    if n == 0:
        return (float("nan"), float("nan"))
    p = s / n
    d = 1 + z * z / n
    center = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, center - half), min(1.0, center + half))


def main():
    split = {(r["dump"], r["uid"]): r["split"] for r in (json.loads(l) for l in SPLIT.read_text().splitlines())}
    judge = [r for r in (json.loads(l) for l in JUDGE.read_text().splitlines())
             if r["verdict"] is not None]  # fail-closed rows are unflagged, not threshold-scoring
    dev = [r for r in judge if split.get((r["dump"], r["uid"])) == "DEV"]
    print(f"DEV rows: {len(dev)} (fail-closed rows excluded from the grid)")

    # L+R reference (looping OR rambling), from the §11 labels (known cells only).
    label_rows = {(r["dump"], r["uid"]): r for r in (json.loads(l) for l in LABELS.read_text().splitlines())}
    adj = {(r["dump"], r["uid"], r["category"]): r["adjudicated"] for r in
           (json.loads(l) for l in ADJ.read_text().splitlines()) if r["adjudicated"] is not None}

    def lr_ref(key):
        r = label_rows.get(key)
        if r is None:
            return None
        ds = flags_conf(r["deepseek"]["verdict"], 0.0)
        ki = flags_conf(r["kimi"]["verdict"], 0.0)
        lr = {}
        for c in ("looping", "rambling"):
            if ds[c] == ki[c]:
                lr[c] = ds[c]
            elif (key[0], key[1], c) in adj:
                lr[c] = adj[(key[0], key[1], c)]
            else:
                lr[c] = None
        return lr

    results = []
    for tau_l, tau_r in itertools.product(GRID, GRID):
        # Headline recall is over static-MISSED positives only: strata (b) U (c1),
        # per §11.4 / §12.5. (Bug fix: an earlier draft scored recall over all DEV
        # strata, contradicting the pre-registered metric definition.)
        pos = hit = 0
        flagged = tp = 0
        ff = 0
        pass_n = 0
        for r in dev:
            key = (r["dump"], r["uid"])
            ref = lr_ref(key)
            jf = flags_conf(r["verdict"], 0.0)
            j_flag_lr = (jf["looping"] and r["verdict"]["looping"]["confidence"] >= tau_l) or \
                        (jf["rambling"] and r["verdict"]["rambling"]["confidence"] >= tau_r)
            stratum = r["stratum"]
            cells = [ref[c] for c in ("looping", "rambling")] if ref else []
            if stratum in ("b", "c1"):
                # recall denominator: reference-positive rows among static-silent chargeable
                if all(v is not None for v in cells):
                    if any(cells):
                        pos += 1
                        if j_flag_lr:
                            hit += 1
                if j_flag_lr:
                    flagged += 1
                    if all(v is not None for v in cells) and any(cells):
                        tp += 1
            if stratum in ("d", "a_prime"):
                pass_n += 1
                if j_flag_lr:
                    ff += 1
        recall = hit / pos if pos else float("nan")
        precision = tp / flagged if flagged else float("nan")
        pass_ff = ff / pass_n if pass_n else float("nan")
        results.append({
            "tau_looping": tau_l, "tau_rambling": tau_r,
            "recall": recall, "recall_hits": hit, "recall_pos": pos,
            "precision": precision, "precision_tp": tp, "precision_flagged": flagged,
            "pass_ff": pass_ff, "pass_ff_flags": ff, "pass_ff_n": pass_n,
        })

    feasible = [r for r in results if r["recall"] >= 0.50 and r["pass_ff"] <= 0.01]
    if feasible:
        best = max(feasible, key=lambda r: (r["precision"], r["recall"]))
        status = "feasible"
    else:
        partial = [r for r in results if r["recall"] >= 0.50]
        best = max(partial or results, key=lambda r: (r["precision"], r["recall"]))
        status = "infeasible (no combo meets recall>=0.50 and pass-FF<=0.01); max-precision with recall>=0.50 reported"
    print(f"\nselected tau: looping={best['tau_looping']} rambling={best['tau_rambling']} [{status}]")
    print(f"  DEV recall {best['recall']:.3f} ({best['recall_hits']}/{best['recall_pos']}) "
          f"Wilson {wilson(best['recall_hits'], best['recall_pos'])}")
    print(f"  DEV precision {best['precision']:.3f} ({best['precision_tp']}/{best['precision_flagged']}) "
          f"Wilson {wilson(best['precision_tp'], best['precision_flagged'])}")
    print(f"  DEV pass-FF {best['pass_ff']:.3f} ({best['pass_ff_flags']}/{best['pass_ff_n']})")
    baseline = next(r for r in results if r["tau_looping"] == 0.0 and r["tau_rambling"] == 0.0)
    print(f"  baseline (R0, no thresholds): recall {baseline['recall']:.3f} precision {baseline['precision']:.3f} pass-FF {baseline['pass_ff']:.3f}")

    OUT.write_text(json.dumps({"status": status, "selected": best, "baseline": baseline,
                               "grid": results, "note": "off-policy repair gate failed (kappa -0.018): "
                               "tau_off_policy permanently out of scope for §12; L+R thresholds only"}, indent=1))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
