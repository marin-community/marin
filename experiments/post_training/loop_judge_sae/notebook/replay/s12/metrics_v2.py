"""§11.7 stage E: recompute §11.6 on the REASONING-FAITHFUL artifacts.

Sources: judge_v2.jsonl (R0 corrected), labels_v2.jsonl (§11 labelers corrected),
adjudicated_v2.jsonl (seeded-30 Codex), retest_v2.jsonl (50-row retest).
Same pre-registered bar and auditor reporting requirements as §11.4/§11.6:
per-stratum breakdown, prevalence context, Wilson CIs, scenario completion for
unadjudicated cells, L+R vs pooled distinction.

Off-policy reference note: the §11-labeler off_policy channel is superseded by
the R7 repair (repair_offpolicy.py, gate kappa >= 0.6). Until that gate is
reported, pooled-3 metrics here use the labeler off_policy channel for
continuity, and L+R metrics are the primary.
"""

import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
STRATA = HERE.parent / "s11" / "strata.jsonl"   # population strata (static verdicts unchanged)
JUDGE = HERE / "judge_v2.jsonl"
LABELS = HERE / "labels_v2.jsonl"
ADJ = HERE / "adjudicated_v2.jsonl"
RETEST = HERE / "retest_v2.jsonl"

CATEGORIES = ("looping", "rambling", "off_policy")


def flags(verdict):
    if not isinstance(verdict, dict):
        return {c: False for c in CATEGORIES}
    return {c: bool(isinstance(verdict.get(c), dict) and verdict[c].get("flag")) for c in CATEGORIES}


def wilson(s, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = s / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def kappa(a, b):
    n = len(a)
    if n == 0:
        return float("nan")
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return 1.0 if pe == 1 and po == 1 else ((po - pe) / (1 - pe) if pe < 1 else 0.0)


def load_reference():
    """Reference per (dump, uid): True/False per category; None when labelers
    disagreed and no adjudication covers the cell."""
    label_rows = {(r["dump"], r["uid"]): r for r in
                  (json.loads(l) for l in LABELS.read_text().splitlines())}
    adj = {(r["dump"], r["uid"], r["category"]): r["adjudicated"] for r in
           (json.loads(l) for l in ADJ.read_text().splitlines()) if r["adjudicated"] is not None}
    reference = {}
    unknown = 0
    for key, row in label_rows.items():
        ds = flags(row["deepseek"]["verdict"])
        ki = flags(row["kimi"]["verdict"])
        ref = {}
        for c in CATEGORIES:
            if ds[c] == ki[c]:
                ref[c] = ds[c]
            elif (key[0], key[1], c) in adj:
                ref[c] = adj[(key[0], key[1], c)]
            else:
                ref[c] = None
                unknown += 1
        reference[key] = ref
    return reference, unknown, len(label_rows)


def complete(reference, scenario, a_true_rate):
    out = {}
    for key, ref in reference.items():
        row = {}
        for c in CATEGORIES:
            if ref[c] is not None:
                row[c] = ref[c]
            elif scenario == "optimistic":
                row[c] = True
            elif scenario == "pessimistic":
                row[c] = False
            else:
                h = int(hashlib.sha256(f"{key}|{c}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
                row[c] = h < a_true_rate
        out[key] = row
    return out


def metrics(judge_rows, ref):
    """Row-level bar metrics under a completed reference."""
    def stat(r, cats):
        return any(flags(r["verdict"])[c] for c in cats)

    missed = [r for r in judge_rows if r["stratum"] in ("b", "c1")]
    pos = hit = 0
    for r in missed:
        rf = ref.get((r["dump"], r["uid"]), {})
        if any(rf.get(c) for c in CATEGORIES):
            pos += 1
            if stat(r, CATEGORIES):
                hit += 1
    recall = hit / pos if pos else float("nan")

    flagged = [r for r in missed if stat(r, CATEGORIES)]
    tp = sum(1 for r in flagged if any(ref.get((r["dump"], r["uid"]), {}).get(c) for c in CATEGORIES))
    precision = tp / len(flagged) if flagged else float("nan")

    passing = [r for r in judge_rows if r["stratum"] in ("d", "a_prime")]
    ff = sum(1 for r in passing if stat(r, CATEGORIES))
    rate = ff / len(passing) if passing else float("nan")

    ja, ra = [], []
    for r in judge_rows:
        rf = ref.get((r["dump"], r["uid"]), {})
        jf = flags(r["verdict"])
        for c in CATEGORIES:
            ja.append(jf[c])
            ra.append(rf.get(c, False))
    k = kappa(ja, ra)
    return {"recall": recall, "recall_hits": hit, "recall_pos": pos,
            "precision": precision, "precision_tp": tp, "precision_flagged": len(flagged),
            "pass_ff": rate, "pass_ff_flags": ff, "pass_ff_n": len(passing), "kappa": k}


def main():
    judge = [json.loads(l) for l in JUDGE.read_text().splitlines()]
    reference, unknown, n_label_rows = load_reference()
    sampled = [json.loads(l) for l in ADJ.read_text().splitlines()] if ADJ.exists() else []
    a_true_rate = (sum(1 for r in sampled if r["adjudicated"] is True) / len(sampled)) if sampled else 0.0
    print(f"reference rows: {n_label_rows}; unadjudicated cells: {unknown}; "
          f"adjudicated: {len(sampled)} ({sum(1 for r in sampled if r['adjudicated'])} TRUE)")

    # Raw inter-labeler kappa on the corrected labels.
    label_rows = [json.loads(l) for l in LABELS.read_text().splitlines()]
    ja, jb = [], []
    for r in label_rows:
        a, b = flags(r["deepseek"]["verdict"]), flags(r["kimi"]["verdict"])
        for c in CATEGORIES:
            ja.append(a[c])
            jb.append(b[c])
    print(f"raw inter-labeler kappa (corrected contexts): {kappa(ja, jb):.3f}")

    report = {"unknown_cells": unknown, "scenarios": {}}
    for scenario in ("adjudicated_only", "proportional", "optimistic", "pessimistic"):
        if scenario == "adjudicated_only":
            m = metrics_known(judge, reference)
        else:
            m = metrics(judge, complete(reference, scenario, a_true_rate))
        report["scenarios"][scenario] = m
        wr = wilson(m["recall_hits"], m["recall_pos"])
        wp = wilson(m["precision_tp"], m["precision_flagged"])
        wf = wilson(m["pass_ff_flags"], m["pass_ff_n"])
        print(f"\n--- {scenario} ---")
        print(f"recall static-missed: {m['recall']:.3f} ({m['recall_hits']}/{m['recall_pos']}) Wilson [{wr[0]:.3f}, {wr[1]:.3f}]")
        print(f"precision chargeable: {m['precision']:.3f} ({m['precision_tp']}/{m['precision_flagged']}) Wilson [{wp[0]:.3f}, {wp[1]:.3f}]")
        print(f"pass false-flag:      {m['pass_ff']:.3f} ({m['pass_ff_flags']}/{m['pass_ff_n']}) Wilson [{wf[0]:.3f}, {wf[1]:.3f}]")
        print(f"kappa pooled:         {m['kappa']:.3f}")

    # Test-retest (stage C output, if present).
    if RETEST.exists():
        rejudged = [json.loads(l) for l in RETEST.read_text().splitlines()]
        jmap = {(r["dump"], r["uid"]): r for r in judge}
        ja, ra = [], []
        flips = 0
        for r in rejudged:
            first = jmap.get((r["dump"], r["uid"]))
            if first is None or first["verdict"] is None or r["verdict"] is None:
                continue
            jf, rf = flags(first["verdict"]), flags(r["verdict"])
            for c in CATEGORIES:
                ja.append(jf[c])
                ra.append(rf[c])
                flips += jf[c] != rf[c]
        k = kappa(ja, ra)
        report["test_retest"] = {"kappa": k, "flips": flips, "cells": len(ja), "rows": len(rejudged)}
        print(f"\ntest-retest: kappa {k:.3f} ({flips}/{len(ja)} cell flips over {len(rejudged)} rows)")

    # Per-stratum + L+R-only view (definition-robust).
    ref_prop = complete(reference, "proportional", a_true_rate)
    print("\n--- per-stratum (proportional ref) ---")
    per = {}
    for stratum in ("a", "a_prime", "b", "c1", "c2", "d"):
        rows = [r for r in judge if r["stratum"] == stratum]
        if not rows:
            continue
        entry = {"n": len(rows)}
        entry["judge_any"] = sum(any(flags(r["verdict"]).values()) for r in rows)
        for c in CATEGORIES:
            entry[f"judge_{c}"] = sum(flags(r["verdict"])[c] for r in rows)
            entry[f"ref_{c}"] = sum(1 for r in rows if ref_prop.get((r["dump"], r["uid"]), {}).get(c))
        per[stratum] = entry
        print(f"  {stratum}: n={entry['n']} judge_any={entry['judge_any']} "
              f"L={entry['judge_looping']}(ref {entry['ref_looping']}) "
              f"R={entry['judge_rambling']}(ref {entry['ref_rambling']}) "
              f"O={entry['judge_off_policy']}(ref {entry['ref_off_policy']})")
    report["per_stratum"] = per

    # L+R-only metrics (looping OR rambling; definition-robust view).
    lr = {}
    missed = [r for r in judge if r["stratum"] in ("b", "c1")]
    pos = hit = 0
    for r in missed:
        rf = ref_prop.get((r["dump"], r["uid"]), {})
        if any(rf.get(c) for c in ("looping", "rambling")):
            pos += 1
            if any(flags(r["verdict"])[c] for c in ("looping", "rambling")):
                hit += 1
    flagged = [r for r in missed if any(flags(r["verdict"])[c] for c in ("looping", "rambling"))]
    tp = sum(1 for r in flagged if any(ref_prop.get((r["dump"], r["uid"]), {}).get(c) for c in ("looping", "rambling")))
    passing = [r for r in judge if r["stratum"] in ("d", "a_prime")]
    ff = sum(1 for r in passing if any(flags(r["verdict"])[c] for c in ("looping", "rambling")))
    lr = {"recall": hit / pos if pos else float("nan"), "recall_hits": hit, "recall_pos": pos,
          "precision": tp / len(flagged) if flagged else float("nan"), "precision_flagged": len(flagged), "precision_tp": tp,
          "pass_ff": ff / len(passing) if passing else float("nan"), "pass_ff_flags": ff, "pass_ff_n": len(passing)}
    report["L_plus_R"] = lr
    print(f"\nL+R only (proportional): recall {lr['recall']:.3f} ({lr['recall_hits']}/{lr['recall_pos']}) "
          f"precision {lr['precision']:.3f} ({lr['precision_tp']}/{lr['precision_flagged']}) "
          f"pass-FF {lr['pass_ff']:.3f} ({lr['pass_ff_flags']}/{lr['pass_ff_n']})")

    # Cost + latency.
    ptoks = sum(r.get("prompt_tokens") or 0 for r in judge)
    lat = sorted(r["latency_s"] for r in judge if r.get("latency_s") is not None)
    report["cost"] = {"prompt_tokens": ptoks, "calls": len(judge),
                      "median_latency_s": lat[len(lat) // 2] if lat else None,
                      "p95_latency_s": lat[int(len(lat) * 0.95)] if lat else None}
    print(f"\nR0 v2 cost: {ptoks:,} prompt tokens over {len(judge)} calls; "
          f"latency p50 {report['cost']['median_latency_s']}s p95 {report['cost']['p95_latency_s']}s")

    (HERE / "metrics_v2.json").write_text(json.dumps(report, indent=1, default=str))
    print(f"wrote {HERE / 'metrics_v2.json'}")

    print("\nBAR (proportional scenario):")
    m = report["scenarios"]["proportional"]
    tr = report.get("test_retest", {}).get("kappa", float("nan"))
    checks = [
        ("recall_static_missed >= 0.50", m["recall"], 0.50, "min"),
        ("precision >= 0.90", m["precision"], 0.90, "min"),
        ("pass_false_flag <= 0.01", m["pass_ff"], 0.01, "max"),
        ("kappa >= 0.60", m["kappa"], 0.60, "min"),
        ("test_retest_kappa >= 0.75", tr, 0.75, "min"),
    ]
    for name, value, bar, direction in checks:
        ok = value >= bar if direction == "min" else value <= bar
        print(f"  {name}: {value:.3f} -> {'PASS' if ok else 'FAIL'}")


def metrics_known(judge_rows, ref):
    """Metrics restricted to rows whose reference label is fully known."""
    def known(r):
        rf = ref.get((r["dump"], r["uid"]), {})
        return rf and all(rf.get(c) is not None for c in CATEGORIES)

    missed = [r for r in judge_rows if r["stratum"] in ("b", "c1") and known(r)]
    pos = hit = 0
    for r in missed:
        rf = ref[(r["dump"], r["uid"])]
        if any(rf[c] for c in CATEGORIES):
            pos += 1
            if any(flags(r["verdict"]).values()):
                hit += 1
    flagged = [r for r in missed if any(flags(r["verdict"]).values())]
    tp = sum(1 for r in flagged if any(ref[(r["dump"], r["uid"])][c] for c in CATEGORIES))
    passing = [r for r in judge_rows if r["stratum"] in ("d", "a_prime") and known(r)]
    ff = sum(1 for r in passing if any(flags(r["verdict"]).values()))
    ja, ra = [], []
    for r in judge_rows:
        if not known(r):
            continue
        rf = ref[(r["dump"], r["uid"])]
        jf = flags(r["verdict"])
        for c in CATEGORIES:
            ja.append(jf[c])
            ra.append(rf[c])
    return {"recall": hit / pos if pos else float("nan"), "recall_hits": hit, "recall_pos": pos,
            "precision": tp / len(flagged) if flagged else float("nan"), "precision_tp": tp,
            "precision_flagged": len(flagged),
            "pass_ff": ff / len(passing) if passing else float("nan"),
            "pass_ff_flags": ff, "pass_ff_n": len(passing),
            "kappa": kappa(ja, ra)}


if __name__ == "__main__":
    main()
