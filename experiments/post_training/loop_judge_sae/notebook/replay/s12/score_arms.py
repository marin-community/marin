"""§12 stage 6: score the DEV arms on the L+R (looping OR rambling) reference.

Per DESIGN §12.2 gate result (repair kappa = -0.018 < 0.6): off-policy is
UNMEASURABLE; no pooled-3 metric is bar-eligible; R7 is not scored (its raw
flag rates are reported as diagnostics only).

Reference: labels_v2.jsonl (corrected §11 labelers) + adjudicated_v2.jsonl
(seeded-30 Codex), looping/rambling categories; unknown cells handled by the
pre-registered scenario completion (adjudicated_only + proportional shown).

For each arm on DEV: recall on static-missed positives (b U c1, L+R),
precision (chargeable), pass false-flag (d U a_prime), Cohen's kappa on known
L+R cells, fail-closed count, tokens, latency; McNemar vs R0 on paired rows.
"""

import json
import math
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
S11 = HERE.parent / "s11"
LR = ("looping", "rambling")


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


def main():
    import hashlib

    # Reference (L+R), with scenario completion for unadjudicated cells.
    labels = {(r["dump"], r["uid"]): r for r in
              (json.loads(l) for l in (HERE / "labels_v2.jsonl").read_text().splitlines())}
    adj = {(r["dump"], r["uid"], r["category"]): r["adjudicated"] for r in
           (json.loads(l) for l in (HERE / "adjudicated_v2.jsonl").read_text().splitlines())
           if r["adjudicated"] is not None}

    def ref_row(key, scenario):
        r = labels.get(key)
        if r is None:
            return {c: False for c in LR}, False
        ds = {c: bool(isinstance(r["deepseek"]["verdict"], dict) and isinstance(r["deepseek"]["verdict"].get(c), dict) and r["deepseek"]["verdict"][c].get("flag")) for c in LR}
        ki = {c: bool(isinstance(r["kimi"]["verdict"], dict) and isinstance(r["kimi"]["verdict"].get(c), dict) and r["kimi"]["verdict"][c].get("flag")) for c in LR}
        out, known = {}, True
        for c in LR:
            if ds[c] == ki[c]:
                out[c] = ds[c]
            elif (key[0], key[1], c) in adj:
                out[c] = adj[(key[0], key[1], c)]
            elif scenario == "optimistic":
                out[c] = True
            elif scenario == "pessimistic":
                out[c] = False
            else:
                h = int(hashlib.sha256(f"{key}|{c}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
                sampled = [json.loads(l) for l in (HERE / "adjudicated_v2.jsonl").read_text().splitlines()]
                rate = sum(1 for x in sampled if x["adjudicated"] is True) / len(sampled)
                out[c] = h < rate
            if out[c] is None:
                known = False
        return out, known

    # R0 (control) on DEV from judge_v2.jsonl.
    split = {(r["dump"], r["uid"]): r["split"] for r in
             (json.loads(l) for l in (HERE / "split.jsonl").read_text().splitlines())}

    def dev(rows):
        return [r for r in rows if split.get((r["dump"], r["uid"])) == "DEV"]

    r0 = {(r["dump"], r["uid"]): r for r in
          dev([json.loads(l) for l in (HERE / "judge_v2.jsonl").read_text().splitlines()])}

    def jf(r, c):
        v = r["verdict"]
        return bool(isinstance(v, dict) and isinstance(v.get(c), dict) and v[c].get("flag"))

    def score(rows, name, scenario="proportional"):
        missed = [r for r in rows if r["stratum"] in ("b", "c1")]
        pos = hit = 0
        for r in missed:
            rf, _ = ref_row((r["dump"], r["uid"]), scenario)
            if any(rf[c] for c in LR):
                pos += 1
                if any(jf(r, c) for c in LR):
                    hit += 1
        flagged = [r for r in rows if any(jf(r, c) for c in LR) and r["stratum"] in ("b", "c1")]
        tp = sum(1 for r in flagged if any(ref_row((r["dump"], r["uid"]), scenario)[0][c] for c in LR))
        passing = [r for r in rows if r["stratum"] in ("d", "a_prime")]
        ff = sum(1 for r in passing if any(jf(r, c) for c in LR))
        ja, ra = [], []
        for r in rows:
            rf, known = ref_row((r["dump"], r["uid"]), scenario)
            if known:
                for c in LR:
                    ja.append(jf(r, c))
                    ra.append(rf[c])
        k = kappa(ja, ra)
        fail_closed = sum(1 for r in rows if r["verdict"] is None)
        ptoks = sum(r.get("prompt_tokens") or 0 for r in rows)
        lat = sorted(r.get("latency_s") or 0 for r in rows)
        return {"name": name, "n": len(rows), "fail_closed": fail_closed,
                "recall": hit / pos if pos else float("nan"), "recall_hits": hit, "recall_pos": pos,
                "precision": tp / len(flagged) if flagged else float("nan"), "precision_flagged": len(flagged), "precision_tp": tp,
                "pass_ff": ff / len(passing) if passing else float("nan"), "pass_ff_flags": ff, "pass_ff_n": len(passing),
                "kappa": k, "kappa_cells": len(ja),
                "prompt_tokens": ptoks,
                "latency_p50": lat[len(lat) // 2] if lat else None,
                "latency_p95": lat[int(len(lat) * 0.95)] if lat else None}

    arms = {}
    arms["R0"] = score(list(r0.values()), "R0"), None

    def retest_kappa(name, arm_file=None):
        """Self-agreement kappa from retest_<arm>.jsonl vs the arm run (L+R cells).

        Mirrors retest_arm.py's computation (which uses all three categories);
        §12 scores L+R only per the off-policy gate, so the reported kappa
        covers the same cells the bar applies to. R0 reads the §11.7 retest
        (retest_v2, three categories — flagged in the note).

        Defaults-era arms (§12.12, arm names like R0:glm53flash from
        defaults_*_dev.jsonl) pair with retest_defaults_<arm>.jsonl against the
        defaults arm file. Sweep cells (§12.13/§12.16, R<rubric>:<model>.<point>)
        pair with retest_sweep_<rubric>_<model>-<point>.jsonl against the sweep
        cell file. Model-ablation cells (@) are judge-model changes,
        not rubric retests.
        """
        fname = str(arm_file.name) if arm_file is not None else ""
        if name == "R0" and not fname.startswith("defaults_"):
            path = HERE / "retest_v2.jsonl" if (HERE / "retest_v2.jsonl").exists() else S11 / "retest_v2.jsonl"
            base_rows = list(r0.values())
        elif fname.startswith("defaults_"):
            base = name.split(":")[0]
            path = HERE / f"retest_defaults_{base}.jsonl"
            files = sorted(HERE.glob(f"defaults_{base}_*_dev.jsonl"))
            if not files:
                return None
            base_rows = [json.loads(l) for l in files[0].read_text().splitlines()]
        elif fname.startswith("sweep_"):
            # sweep_<rubric>_<model>-<point>_dev.jsonl <-> retest_sweep_<rubric>_<model>-<point>.jsonl
            stem = fname[len("sweep_"):-len("_dev.jsonl")]
            path = HERE / f"retest_sweep_{stem}.jsonl"
            if not path.exists():
                return None
            base_rows = [json.loads(l) for l in arm_file.read_text().splitlines()]
        elif "@" in name:
            # model-ablation cells: judge-model change, not a rubric retest
            return None
        else:
            path = HERE / f"retest_{name}.jsonl"
            arm_path = HERE / f"arm_{name}_dev.jsonl"
            if not arm_path.exists():
                # model-ablation cells (colon names from row arm fields): not a rubric retest
                return None
            base_rows = [json.loads(l) for l in arm_path.read_text().splitlines()]
        if not path.exists():
            return None
        jmap = {(r["dump"], r["uid"]): r for r in base_rows if r["verdict"] is not None}
        ja, ra = [], []
        cats = LR  # §12 scores L+R only per the off-policy gate; the underlying retest files cover all three
        for line in path.read_text().splitlines():
            r = json.loads(line)
            if r["verdict"] is None:
                continue
            first = jmap.get((r["dump"], r["uid"]))
            if first is None:
                continue
            for c in cats:
                ja.append(jf(first, c))
                ra.append(jf(r, c))
        if not ja:
            return None
        n = len(ja)
        po = sum(x == y for x, y in zip(ja, ra)) / n
        pa, pb = sum(ja) / n, sum(ra) / n
        pe = pa * pb + (1 - pa) * (1 - pb)
        return 1.0 if pe == 1 and po == 1 else ((po - pe) / (1 - pe) if pe < 1 else 0.0)

    arm_sources = [(f, f.stem) for f in sorted(HERE.glob("arm_*_dev.jsonl"))]
    arm_sources += [(f, f.name[len("modelarm_"):-len("_dev.jsonl")].replace(":", "@"))
                    for f in sorted(HERE.glob("modelarm_*_dev.jsonl"))]
    # §12.12 defaults-era arms (endpoint-default/card sampling via verifyit): these carry
    # selection; the temperature-0 arm_/modelarm_ files above are sensitivity measurements.
    arm_sources += [(f, f.name[len("defaults_"):-len("_dev.jsonl")])
                    for f in sorted(HERE.glob("defaults_*_dev.jsonl"))]
    # §12.13/§12.16 sweep cells: sweep_<rubric>_<model>-<point>_dev.jsonl, arm field
    # R<rubric>:<model>-<point> (e.g. R2L:glm53flash-low). Card sampling for every cell.
    arm_sources += [(f, f.name[len("sweep_"):-len("_dev.jsonl")])
                    for f in sorted(HERE.glob("sweep_*_dev.jsonl"))]
    for arm_file, _ in arm_sources:
        rows = [json.loads(l) for l in arm_file.read_text().splitlines()]
        arm = rows[0]["arm"] if rows else arm_file.stem
        arms[arm] = score(rows, arm), arm_file

    print(f"{'arm':6s} {'n':>5s} {'fc':>3s} {'recall':>7s} {'prec':>7s} {'passFF':>7s} {'kappa':>7s} {'retest':>7s} {'lat_p50':>8s}  flagged_b")
    for name in sorted(arms):
        m = arms[name][0]
        m["retest_kappa"] = retest_kappa(name, arms[name][1])
        wr = wilson(m["recall_hits"], m["recall_pos"])
        wp = wilson(m["precision_tp"], m["precision_flagged"])
        wf = wilson(m["pass_ff_flags"], m["pass_ff_n"])
        rk = m.get("retest_kappa")
        print(f"{name:6s} {m['n']:>5d} {m['fail_closed']:>3d} {m['recall']:>7.3f} {m['precision']:>7.3f} "
              f"{m['pass_ff']:>7.3f} {m['kappa']:>7.3f} {rk if rk is not None else float('nan'):>7.3f} "
              f"{m['latency_p50'] and m['latency_p50'] or 0:>8.1f}  "
              f"{m['precision_tp']}/{m['precision_flagged']} [{wr[0]:.2f}-{wr[1]:.2f}] [{wp[0]:.2f}-{wp[1]:.2f}] [{wf[0]:.2f}-{wf[1]:.2f}]")

    # McNemar vs R0 on paired DEV rows (L+R any-category decision).
    # McNemar vs the matching R0 baseline on paired DEV rows (L+R decision):
    # defaults-era arms compare against defaults R0 (same sampling era), temp-0 arms
    # against the temp-0 judge_v2 R0.
    defaults_r0 = {}
    d0 = HERE / "defaults_R0_glm53flash_dev.jsonl"
    if d0.exists():
        defaults_r0 = {(r["dump"], r["uid"]): r for r in
                       [json.loads(l) for l in d0.read_text().splitlines()]}
    print("\nMcNemar vs R0 (paired DEV rows, L+R decision):")
    for name in sorted(arms):
        if name == "R0":
            continue
        arm_file = arms[name][1]
        if arm_file is None:
            continue
        base_map = defaults_r0 if str(arm_file.name).startswith("defaults_") else r0
        arm_rows = [json.loads(l) for l in arm_file.read_text().splitlines()]
        b01 = b10 = 0
        for r in arm_rows:
            key = (r["dump"], r["uid"])
            base = base_map.get(key)
            if base is None or base["verdict"] is None or r["verdict"] is None:
                continue
            a = any(jf(base, c) for c in LR)
            b = any(jf(r, c) for c in LR)
            if a and not b:
                b10 += 1
            elif b and not a:
                b01 += 1
        # exact binomial p (two-sided) via normal approx if counts large, else exact
        n = b01 + b10
        if n == 0:
            print(f"  {name}: no discordant pairs")
            continue
        from math import comb
        k = min(b01, b10)
        p = sum(comb(n, i) for i in range(0, k + 1)) / 2 ** n * 2
        p = min(1.0, p)
        print(f"  {name}: R0+arm- {b10} R0-arm+ {b01} -> p={p:.4f} {'*' if p < 0.05 else ''}")

    # §12.6 pre-registered selection: fewest failing bar metrics, then smallest
    # precision shortfall to 0.90, then pass-FF shortfall, then cost. TEST fires
    # only if a (rubric, model) combo clears the full bar on DEV.
    # §12.12: defaults-era rows carry selection; temperature-0 rows are
    # sensitivity measurements only (reported, not selection-eligible).
    # §12.14 (user ruling, 2026-12-01): recall bar 0.50 -> 0.30; pass-FF bar
    # 0.01 -> 0.03; kappa DROPPED as a bar (reported as a diagnostic only);
    # precision 0.90 and retest 0.75 unchanged.
    print("\n§12.6 DEV selection (pre-registered composite; §12.14 bar; §12.12 defaults-era rows carry selection):")
    EXCLUDE = {"R7:gptoss20b"}  # non-servable endpoint artifact, not a candidate
    cands = []
    sens = []
    for name in sorted(arms):
        if name in EXCLUDE:
            continue
        m = arms[name][0]
        rk = m.get("retest_kappa")
        fails = [f for f in (
            "recall" if m["recall"] < 0.30 else None,
            "precision" if not (m["precision"] == m["precision"]) or m["precision"] < 0.90 else None,
            "passFF" if m["pass_ff"] > 0.03 else None,
            "retest" if rk is None or rk < 0.75 else None,
        ) if f]
        prec_short = 1.0 if not (m["precision"] == m["precision"]) else max(0.0, 0.90 - m["precision"])
        entry = {"name": name, "fails": fails, "n_fails": len(fails),
                 "prec_short": prec_short, "passff_short": max(0.0, m["pass_ff"] - 0.03),
                 "kappa_diag": m["kappa"], "cost": m["prompt_tokens"]}
        # Selection eligibility keys on the arm registry, not filenames per se
        # (coordinator ruling 2d7b3922): defaults_* (endpoint-default sampling)
        # and sweep_* (card sampling) cells are selection candidates — §12.13/
        # §12.16 sanctioned model x sampling x effort as the selection axis.
        # arm_/modelarm_ rows are temperature-0 sensitivity measurements (§12.12).
        fname = str(arms[name][1]).split("/")[-1] if arms[name][1] is not None else ""
        is_selection = fname.startswith(("defaults_", "sweep_"))
        (cands if is_selection else sens).append(entry)
    cands.sort(key=lambda c: (c["n_fails"], round(c["prec_short"], 4), round(c["passff_short"], 4), c["cost"]))
    sens.sort(key=lambda c: (c["n_fails"], round(c["prec_short"], 4), round(c["passff_short"], 4), c["cost"]))
    for c in cands:
        print(f"  {c['name']:15s} fails={c['n_fails']} ({', '.join(c['fails']) or 'NONE - DEV-ELIGIBLE'}) "
              f"prec_short={c['prec_short']:.3f} passff_short={c['passff_short']:.3f} cost={c['cost']:,}")
    if sens:
        print("  temperature-0 sensitivity rows (not selection-eligible, §12.12):")
        for c in sens:
            print(f"  {c['name']:15s} fails={c['n_fails']} ({', '.join(c['fails']) or 'NONE'}) "
                  f"prec_short={c['prec_short']:.3f} passff_short={c['passff_short']:.3f} cost={c['cost']:,}")
    eligible = [c["name"] for c in cands if c["n_fails"] == 0]
    print(f"\nDEV-eligible (clears all five bar metrics): {eligible or 'NONE'}")
    print("TEST fires only if a (rubric, model) combo clears the full bar on DEV;"
          "\notherwise the deliverable is the frontier + most-likely-cause report (§12.6).")

    (HERE / "arm_scores_dev.json").write_text(json.dumps({"L_plus_R": {k: v[0] for k, v in arms.items()},
                                                          "selection_composite": cands}, indent=1, default=str))
    print(f"\nwrote {HERE / 'arm_scores_dev.json'}")


if __name__ == "__main__":
    main()
