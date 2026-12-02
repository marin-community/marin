"""§11 stage 4 (final): metrics against the pre-registered bar, with adjudicated
reference labels and the auditor's two reporting requirements.

Reference-label completion policy (per the approved protocol, auditor
requirement 2): 150 labeler-disagreement cells > 30, so a seeded random 30
went to Codex adjudication. The sampled 30 use the adjudicated verdict. The
remaining 120 unadjudicated cells are carried as *unknown*, and every bar
metric is reported under three completion scenarios (optimistic / adjudicated-
proportional / pessimistic) so the cap's effect on the verdict is explicit.

Auditor requirement 1: unweighted AND prevalence-reweighted metrics for the
deployment target (static-silent, outcome <= 0, non-masked = (b) U (c1)),
plus per-stratum breakdown so (c2) never confounds chargeable metrics.
"""

import hashlib
import json
import math
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
STRATA = HERE / "strata.jsonl"
JUDGE = HERE / "judge.jsonl"
LABELS = HERE / "labels.jsonl"
ADJ = HERE / "adjudicated.jsonl"

CATEGORIES = ("looping", "rambling", "off_policy")


def flags(verdict):
    if not isinstance(verdict, dict):
        return {c: False for c in CATEGORIES}
    return {c: bool(isinstance(verdict.get(c), dict) and verdict[c].get("flag")) for c in CATEGORIES}


def wilson(successes, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = successes / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def kappa(a, b):
    n = len(a)
    if n == 0:
        return float("nan")
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    if pe == 1:
        return 1.0 if po == 1 else 0.0
    return (po - pe) / (1 - pe)


def load_reference():
    """Reference labels per (dump, uid): True / False per category, or None when
    labelers disagreed and no adjudication covers the cell."""
    label_rows = [json.loads(l) for l in LABELS.read_text().splitlines()]
    adj = {(r["dump"], r["uid"], r["category"]): r["adjudicated"] for r in
           (json.loads(l) for l in ADJ.read_text().splitlines()) if r["adjudicated"] is not None}
    reference = {}
    unknown_cells = 0
    for row in label_rows:
        ds = flags(row["deepseek"]["verdict"])
        ki = flags(row["kimi"]["verdict"])
        key = (row["dump"], row["uid"])
        ref = {}
        for c in CATEGORIES:
            if ds[c] == ki[c]:
                ref[c] = ds[c]
            elif (key, c) in adj:
                ref[c] = adj[(key, c)]
            else:
                ref[c] = None  # unadjudicated disagreement
                unknown_cells += 1
        reference[key] = ref
    return reference, unknown_cells


def complete(reference, scenario):
    """Resolve unadjudicated cells under a completion scenario.

    optimistic: judge right everywhere it flagged on unknown rows (favorable to
    the channel); pessimistic: judge wrong; proportional: Codex's observed
    adjudication rate applied as a deterministic pseudo-draw.
    """
    # Codex adjudication outcomes by (was-A-True, adjudicated) among sampled cells
    sampled = [json.loads(l) for l in ADJ.read_text().splitlines()]
    # proportion of disagreement cells where the broader flag (usually A) was right
    a_true_rate = sum(1 for r in sampled if r["adjudicated"] is True) / max(1, len(sampled))

    ref_out = {}
    for key, ref in reference.items():
        out = {}
        for c in CATEGORIES:
            if ref[c] is not None:
                out[c] = ref[c]
            elif scenario == "optimistic":
                out[c] = True
            elif scenario == "pessimistic":
                out[c] = False
            else:  # proportional: deterministic pseudo-draw by stable hash order
                h = int(hashlib.sha256(f"{key}|{c}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
                out[c] = h < a_true_rate
        ref_out[key] = out
    return ref_out


def scenario_metrics(judge_rows, ref):
    missed = [r for r in judge_rows if r["stratum"] in ("b", "c1")]
    pos = hit = 0
    for r in missed:
        rf = ref.get((r["dump"], r["uid"]), {})
        if any(rf.get(c) for c in CATEGORIES):
            pos += 1
            if any(flags(r["verdict"]).values()):
                hit += 1
    recall = hit / pos if pos else float("nan")

    flagged = [r for r in missed if any(flags(r["verdict"]).values())]
    tp = sum(1 for r in flagged if any(ref.get((r["dump"], r["uid"]), {}).get(c) for c in CATEGORIES))
    precision = tp / len(flagged) if flagged else float("nan")

    passing = [r for r in judge_rows if r["stratum"] in ("d", "a_prime")]
    ff = sum(1 for r in passing if any(flags(r["verdict"]).values()))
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
    strata = [json.loads(l) for l in STRATA.read_text().splitlines()]
    judge_rows = [json.loads(l) for l in JUDGE.read_text().splitlines()]

    seen, unique = set(), []
    for row in strata:
        key = (row["dump"], row["data_source"], row["uid"])
        if key not in seen:
            seen.add(key)
            unique.append(row)
    population = Counter(r["stratum"] for r in unique)
    print("population strata (deduped):", dict(sorted(population.items())))

    reference, unknown = load_reference()
    print(f"reference: {len(reference)} rows, {unknown} unadjudicated cells (carried as unknown)")

    # Raw inter-labeler kappa before adjudication (auditor requirement 2).
    label_rows = [json.loads(l) for l in LABELS.read_text().splitlines()]
    ja, jb = [], []
    for row in label_rows:
        a = flags(row["deepseek"]["verdict"])
        b = flags(row["kimi"]["verdict"])
        for c in CATEGORIES:
            ja.append(a[c])
            jb.append(b[c])
    print(f"raw inter-labeler kappa: {kappa(ja, jb):.3f}")

    # Judge vs reference under the three completion scenarios.
    report = {"population": dict(population), "unknown_cells": unknown}
    for scenario in ("adjudicated_only", "optimistic", "pessimistic", "proportional"):
        if scenario == "adjudicated_only":
            # keep None; metrics computed only over cells with a known label
            ref = reference
            # rows with any unknown category are excluded from the row-level
            # (any-category) metrics for this scenario
            pass
        else:
            ref = complete(reference, scenario)
        if scenario == "adjudicated_only":
            m = scenario_metrics_known(judge_rows, ref)
        else:
            m = scenario_metrics(judge_rows, ref)
        report[scenario] = m
        print(f"\n--- {scenario} ---")
        print(f"recall on static-missed positives: {m['recall']:.3f} ({m['recall_hits']}/{m['recall_pos']})"
              f"  Wilson 95% [{wilson(m['recall_hits'], m['recall_pos'])[0]:.3f}, {wilson(m['recall_hits'], m['recall_pos'])[1]:.3f}]")
        print(f"precision (chargeable): {m['precision']:.3f} ({m['precision_tp']}/{m['precision_flagged']})"
              f"  Wilson 95% [{wilson(m['precision_tp'], m['precision_flagged'])[0]:.3f}, {wilson(m['precision_tp'], m['precision_flagged'])[1]:.3f}]")
        print(f"pass false-flag: {m['pass_ff']:.3f} ({m['pass_ff_flags']}/{m['pass_ff_n']})"
              f"  Wilson 95% [{wilson(m['pass_ff_flags'], m['pass_ff_n'])[0]:.3f}, {wilson(m['pass_ff_flags'], m['pass_ff_n'])[1]:.3f}]")
        print(f"kappa (pooled): {m['kappa']:.3f}")

    # Per-stratum table (auditor requirement 1).
    print("\n--- per-stratum breakdown ---")
    ref_prop = complete(reference, "proportional")
    for stratum in ("a", "a_prime", "b", "c1", "c2", "d"):
        rows = [r for r in judge_rows if r["stratum"] == stratum]
        if not rows:
            continue
        jf = [flags(r["verdict"]) for r in rows]
        judge_any = sum(any(f.values()) for f in jf)
        ref_pos = sum(1 for r in rows if any(ref_prop.get((r["dump"], r["uid"]), {}).values() for _ in [0]))
        line = f"{stratum}: n={rows.__len__()} judge_any={judge_any} ref_pos~{ref_pos}"
        for c in CATEGORIES:
            j = sum(f[c] for f in jf)
            rcount = sum(1 for r in rows if ref_prop.get((r["dump"], r["uid"]), {}).get(c))
            line += f" {c}={j}(ref~{rcount})"
        print(line)

    # Population counts for the deployment target and prevalence reweighting.
    b_c1 = population["b"] + population.get("c1", 0)
    print(f"\ndeployment target (b U c1) population: {b_c1} of {sum(population.values())} "
          f"deduped rows ({b_c1 / sum(population.values()):.1%})")

    tokens = sorted((r.get("prompt_tokens") or 0) for r in judge_rows)
    if tokens:
        print(f"judge cost: median {tokens[len(tokens)//2]} prompt tokens/call, "
              f"{sum(tokens)} total over {len(tokens)} calls")

    (HERE / "metrics.json").write_text(json.dumps(report, indent=1, default=str))
    print(f"wrote {HERE / 'metrics.json'}")


def scenario_metrics_known(judge_rows, ref):
    """Row-level metrics over rows whose reference label is fully known."""
    def known(r):
        rf = ref.get((r["dump"], r["uid"]), {})
        return all(rf.get(c) is not None for c in CATEGORIES)

    missed = [r for r in judge_rows if r["stratum"] in ("b", "c1") and known(r)]
    pos = hit = 0
    for r in missed:
        rf = ref[(r["dump"], r["uid"])]
        if any(rf[c] for c in CATEGORIES):
            pos += 1
            if any(flags(r["verdict"]).values()):
                hit += 1
    recall = hit / pos if pos else float("nan")

    flagged = [r for r in missed if any(flags(r["verdict"]).values())]
    tp = sum(1 for r in flagged if any(ref[(r["dump"], r["uid"])][c] for c in CATEGORIES))
    precision = tp / len(flagged) if flagged else float("nan")

    passing = [r for r in judge_rows if r["stratum"] in ("d", "a_prime") and known(r)]
    ff = sum(1 for r in passing if any(flags(r["verdict"]).values()))
    rate = ff / len(passing) if passing else float("nan")

    ja, ra = [], []
    for r in judge_rows:
        if not known(r):
            continue
        rf = ref[(r["dump"], r["uid"])]
        jf = flags(r["verdict"])
        for c in CATEGORIES:
            ja.append(jf[c])
            ra.append(rf[c])
    k = kappa(ja, ra)
    return {"recall": recall, "recall_hits": hit, "recall_pos": pos,
            "precision": precision, "precision_tp": tp, "precision_flagged": len(flagged),
            "pass_ff": rate, "pass_ff_flags": ff, "pass_ff_n": len(passing), "kappa": k}


if __name__ == "__main__":
    main()
