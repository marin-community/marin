"""Confirmed-only pass-FF rescoring (USER RULING, 2026-12-02, coordinator relay
1a566b42c8eb51628eeb1f9faf85cfa6): a flagged pass counts as a false flag only
if the labeler reference (11.7 pair + adjudication, proportional scenario)
confirms neither looping nor rambling.

Rescores every DEV glm53flash cell side by side: recall/precision (static
family reference) unchanged in definition, pass-FF under both the old
stratum rule and the confirmed rule, retest kappa unchanged. Re-ranks the
frontier under §12.14 with the confirmed rule. The bar value stays 0.03.
"""

import glob
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
LR = ("looping", "rambling")

LABELS = HERE / "micro210_labels.jsonl"
ADJ = HERE / "micro210_adjudicated.jsonl"


def load_reference():
    """(static-family ref_row, confirmed-ref_row) — the 11.7 reference for
    recall/precision (labels_v2 + adjudicated_v2), and the micro210-run
    reference for confirmed-FF (micro210_labels + micro210_adjudicated)."""
    labels = {(r["dump"], r["uid"]): r for r in
              (json.loads(l) for l in (HERE / "labels_v2.jsonl").read_text().splitlines())}
    adj = {(r["dump"], r["uid"], r["category"]): r["adjudicated"] for r in
           (json.loads(l) for l in (HERE / "adjudicated_v2.jsonl").read_text().splitlines())
           if r["adjudicated"] is not None}
    sampled = [r for r in (json.loads(l) for l in (HERE / "adjudicated_v2.jsonl").read_text().splitlines())
               if r["adjudicated"] is not None]
    rate0 = (sum(1 for x in sampled if x["adjudicated"] is True) / len(sampled)) if sampled else 0.0

    def side(v, c):
        return bool(isinstance(v, dict) and isinstance(v.get(c), dict) and v[c].get("flag"))

    def static_ref(key):
        r = labels.get(key)
        if r is None:
            return {c: False for c in LR}, False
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
                out[c] = h < rate0
        return out, True

    mlabels = {(r["dump"], r["uid"]): r for r in
               (json.loads(l) for l in LABELS.read_text().splitlines())}
    madj = {(r["dump"], r["uid"], r["category"]): r["adjudicated"] for r in
            (json.loads(l) for l in ADJ.read_text().splitlines()) if r["adjudicated"] is not None}
    msampled = [r for r in (json.loads(l) for l in ADJ.read_text().splitlines())
                if r["adjudicated"] is not None]
    rate = (sum(1 for x in msampled if x["adjudicated"] is True) / len(msampled)) if msampled else 0.0

    def confirmed_ref(key):
        r = mlabels.get(key)
        if r is None:
            return None  # no labeler coverage: not confirmable either way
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
                out[c] = h < rate
        return out

    return static_ref, confirmed_ref


def jf(r, c):
    v = r.get("verdict")
    return bool(isinstance(v, dict) and isinstance(v.get(c), dict) and v[c].get("flag"))


def wilson(s, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = s / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    hw = z * (p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5 / d
    return (max(0.0, c - hw), min(1.0, c + hw))


def main():
    static_ref, confirmed_ref = load_reference()
    split = {(r["dump"], r["uid"]): r["split"] for r in
             (json.loads(l) for l in (HERE / "split.jsonl").read_text().splitlines())}

    cells = sorted(glob.glob(str(HERE / "*glm53flash*_dev.jsonl")))
    rows_out = []
    print(f"{'cell':40s} {'n':>4s} {'recall':>7s} {'prec':>6s} {'pFFold':>7s} {'pFFconf':>8s} {'cov':>7s}")
    for f in cells:
        rows = [json.loads(l) for l in open(f)]
        name = Path(f).stem.replace("_dev", "")
        dev = [r for r in rows if split.get((r["dump"], r["uid"])) == "DEV"]

        # recall on static-missed positives (b u c1); precision on chargeable flags
        missed = [r for r in dev if r["stratum"] in ("b", "c1")]
        pos = hit = 0
        for r in missed:
            rf, _ = static_ref((r["dump"], r["uid"]))
            if any(rf[c] for c in LR):
                pos += 1
                if any(jf(r, c) for c in LR):
                    hit += 1
        flagged_ch = [r for r in dev if any(jf(r, c) for c in LR) and r["stratum"] in ("b", "c1")]
        tp = sum(1 for r in flagged_ch if any(static_ref((r["dump"], r["uid"]))[0][c] for c in LR))
        recall = hit / pos if pos else float("nan")
        prec = tp / len(flagged_ch) if flagged_ch else float("nan")

        passing = [r for r in dev if r["stratum"] in ("d", "a_prime")]
        fl_pass = [r for r in passing if any(jf(r, c) for c in LR)]
        n_conf = n_uncovered = 0
        for r in fl_pass:
            rf = confirmed_ref((r["dump"], r["uid"]))
            if rf is None:
                n_uncovered += 1
            elif not (rf["looping"] or rf["rambling"]):
                n_conf += 1
        pff_old = len(fl_pass) / len(passing) if passing else float("nan")
        pff_conf = n_conf / len(passing) if passing else float("nan")
        print(f"{name:40s} {len(dev):4d} {recall:7.3f} {prec:6.3f} {pff_old:7.3f} "
              f"{pff_conf:8.3f} {len(fl_pass)-n_uncovered:3d}/{len(fl_pass)}"
              + (f" (+{n_uncovered} uncov)" if n_uncovered else ""))
        rows_out.append({"cell": name, "n": len(dev), "recall": recall, "precision": prec,
                         "pass_ff_stratum": pff_old, "pass_ff_confirmed": pff_conf,
                         "confirmed_ff": n_conf, "uncovered_flagged_pass": n_uncovered,
                         "flagged_pass": len(fl_pass), "passing": len(passing)})
    (HERE / "rescore_confirmed_ff.json").write_text(json.dumps(rows_out, indent=1))
    print(f"-> rescore_confirmed_ff.json")


if __name__ == "__main__":
    main()
