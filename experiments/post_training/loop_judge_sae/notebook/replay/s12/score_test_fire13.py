"""§13 TEST-fire scoring under the unchanged §12.14/§12.19 bar.

recall (reference-positive chargeable a∪b rows, L+R), precision (chargeable
flags), confirmed-only pass-FF (§12.19: a flagged pass counts only when the
labeler reference confirms NEITHER looping nor rambling — pass-with-loop
flags don't count), Wilson 95% CIs on every bar metric. Reference = the
frozen §13.3 labels+adjudication (hashed before the judge ran).

Usage: score_test_fire13.py
"""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
LR = ("looping", "rambling")
FIRE = HERE / "test13_fire_G1_glm53flash.jsonl"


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
    """The frozen §13.3 TEST reference: labeler pair + adjudication.
    Unadjudicated disagreement cells resolve unfounded (conservative side —
    the §11.7 rule); adjudicated cells take the codex verdict."""
    labels = {(r["dump"], r["uid"]): r for r in
              (json.loads(l) for l in (HERE / "test13_labels.jsonl").read_text().splitlines())}
    adj = {(r["dump"], r["uid"], r["category"]): r["adjudicated"] for r in
           (json.loads(l) for l in (HERE / "test13_adjudicated.jsonl").read_text().splitlines())
           if r["adjudicated"] is not None}

    def side(v, c):
        return bool(isinstance(v, dict) and isinstance(v.get(c), dict) and v[c].get("flag"))

    def ref(key):
        r = labels.get(key)
        if r is None:
            return None  # not in the frozen reference
        out = {}
        for c in LR:
            ds = side(r["deepseek"]["verdict"], c)
            ki = side(r["kimi"]["verdict"], c)
            if ds == ki:
                out[c] = ds
            elif (key[0], key[1], c) in adj:
                out[c] = adj[(key[0], key[1], c)]
            else:
                out[c] = False  # unfounded disagreement: conservative
        return out

    return ref


def main():
    ref = load_reference()
    rows = [json.loads(l) for l in FIRE.read_text().splitlines()]

    # recall/precision on chargeable strata (a ∪ b)
    chargeable = [r for r in rows if r["stratum"] in ("a", "b")]
    pos = hit = 0
    for r in chargeable:
        rf = ref((r["dump"], r["uid"]))
        if rf and any(rf[c] for c in LR):
            pos += 1
            if any(jf(r, c) for c in LR):
                hit += 1
    flagged_ch = [r for r in chargeable if any(jf(r, c) for c in LR)]
    tp = sum(1 for r in flagged_ch
             if (rf := ref((r["dump"], r["uid"]))) and any(rf[c] for c in LR))

    # confirmed-only pass-FF (§12.19): flagged passes where the reference
    # confirms NEITHER looping nor rambling
    passing = [r for r in rows if r["stratum"] in ("d", "a_prime")]
    fl_pass = [r for r in passing if any(jf(r, c) for c in LR)]
    n_conf = 0
    for r in fl_pass:
        rf = ref((r["dump"], r["uid"]))
        if rf is not None and not (rf["looping"] or rf["rambling"]):
            n_conf += 1

    recall = hit / pos if pos else float("nan")
    precision = tp / len(flagged_ch) if flagged_ch else float("nan")
    pff_conf = n_conf / len(passing) if passing else float("nan")
    pff_stratum = len(fl_pass) / len(passing) if passing else float("nan")

    print("TEST fire 13 — G1:glm53flash (defaults point), 557 fresh-TEST rows")
    print(f"  fail-closed: {sum(1 for r in rows if r['verdict'] is None)}")
    print(f"  recall (ref-positive chargeable a∪b): {hit}/{pos} = {recall:.3f} "
          f"Wilson [{wilson(hit, pos)[0]:.3f}, {wilson(hit, pos)[1]:.3f}]   [bar >=0.30] "
          f"{'PASS' if recall >= 0.30 else 'FAIL'}")
    print(f"  precision (chargeable): {tp}/{len(flagged_ch)} = {precision:.3f} "
          f"Wilson [{wilson(tp, len(flagged_ch))[0]:.3f}, {wilson(tp, len(flagged_ch))[1]:.3f}]   [bar >=0.90] "
          f"{'PASS' if precision >= 0.90 else 'FAIL'}")
    print(f"  pass-FF stratum (d∪a′): {len(fl_pass)}/{len(passing)} = {pff_stratum:.3f}")
    print(f"  pass-FF CONFIRMED (§12.19): {n_conf}/{len(passing)} = {pff_conf:.3f} "
          f"Wilson [{wilson(n_conf, len(passing))[0]:.3f}, {wilson(n_conf, len(passing))[1]:.3f}]   [bar <=0.03] "
          f"{'PASS' if pff_conf <= 0.03 else 'FAIL'}")

    out = {"recall": recall, "recall_hits": hit, "recall_pos": pos,
           "precision": precision, "precision_tp": tp, "precision_flagged": len(flagged_ch),
           "pass_ff_stratum": pff_stratum, "pass_ff_confirmed": pff_conf,
           "confirmed_ff": n_conf, "flagged_pass": len(fl_pass), "passing": len(passing),
           "n": len(rows), "fail_closed": sum(1 for r in rows if r["verdict"] is None)}
    (HERE / "test13_fire_metrics.json").write_text(json.dumps(out, indent=1))
    print("-> test13_fire_metrics.json")


if __name__ == "__main__":
    main()
