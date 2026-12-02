"""§12 R3: materialize the tuned-threshold arm from stored R0 verdicts.

Zero new model calls by definition (R3 = thresholds over R0's stored
confidences). r3_tune.py selected tau_looping=0.9 / tau_rambling=0.9
(infeasible against the bar; max-precision with recall >= 0.50 reported).
This script applies that tau to:

  - judge_v2.jsonl DEV rows  -> arm_R3_dev.jsonl   (same format as run_arm.py)
  - retest_v2.jsonl rows     -> retest_R3.jsonl    (same format as retest_arm.py)

so score_arms.py scores R3 with the same reference, scenario completion and
metric code as every other arm. Threshold rule (pre-registered in r3_tune.py):
flag AND confidence >= tau, per category; L+R decision = looping or rambling
flagged under their taus. off_policy is out of scope (repair gate failed);
its stored flags pass through untouched and are ignored by L+R scoring.
"""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from ledger import record  # noqa: E402


def apply_tau(verdict, taus):
    out = {}
    for c, cell in verdict.items():
        if isinstance(cell, dict) and c in taus:
            keep = bool(cell.get("flag")) and float(cell.get("confidence") or 0.0) >= taus[c]
            out[c] = {"flag": keep, "evidence_span": cell.get("evidence_span", ""),
                      "confidence": cell.get("confidence")}
        else:
            out[c] = cell
    return out


def main():
    tuning = json.loads((HERE / "r3_tuning.json").read_text())
    sel = tuning["selected"]
    taus = {"looping": sel["tau_looping"], "rambling": sel["tau_rambling"]}
    print(f"R3 tau from r3_tuning.json [{tuning['status']}]: {taus}")

    split = {(r["dump"], r["uid"]): r["split"] for r in
             (json.loads(l) for l in (HERE / "split.jsonl").read_text().splitlines())}

    # Arm rows: R0's §11.7 judge pass on DEV, threshold-applied.
    rows = [json.loads(l) for l in (HERE / "judge_v2.jsonl").read_text().splitlines()]
    dev = [r for r in rows if split.get((r["dump"], r["uid"])) == "DEV"]
    arm_rows = []
    for r in dev:
        v = apply_tau(r["verdict"], taus) if r["verdict"] is not None else None
        arm_rows.append({"dump": r["dump"], "uid": r["uid"], "stratum": r["stratum"],
                         "cls": r["cls"], "score": r["score"], "stop_reason": r["stop_reason"],
                         "arm": "R3", "rubric_sha256": "derived:R0+tau",
                         "verdict": v, "prompt_tokens": 0, "completion_tokens": 0,
                         "latency_s": r.get("latency_s"),
                         "derived_from": "judge_v2.jsonl", "tau": taus,
                         **({"error": r["error"]} if r.get("error") else {})})
    (HERE / "arm_R3_dev.jsonl").write_text("\n".join(json.dumps(r) for r in arm_rows))
    n_flag = sum(1 for r in arm_rows if r["verdict"] and
                 (r["verdict"].get("looping", {}).get("flag") or
                  r["verdict"].get("rambling", {}).get("flag")))
    print(f"arm_R3_dev.jsonl: {len(arm_rows)} rows, {n_flag} L+R-flagged after tau")

    # Retest rows: the §11.7 retest pass (fresh calls, stored confidences), same tau.
    ret = [json.loads(l) for l in (HERE / "retest_v2.jsonl").read_text().splitlines()]
    ret_rows = []
    for r in ret:
        v = apply_tau(r["verdict"], taus) if r["verdict"] is not None else None
        ret_rows.append({"dump": r["dump"], "uid": r["uid"], "stratum": r["stratum"],
                         "verdict": v, "prompt_tokens": 0, "completion_tokens": 0,
                         "latency_s": r.get("latency_s"),
                         "derived_from": "retest_v2.jsonl", "tau": taus})
    (HERE / "retest_R3.jsonl").write_text("\n".join(json.dumps(r) for r in ret_rows))
    print(f"retest_R3.jsonl: {len(ret_rows)} rows (derived from the §11.7 retest, same tau)")

    record("12_arm_R3_dev", 0, 0, 0,
           f"derived from judge_v2 stored confidences; tau {taus}; r3_tuning status: {tuning['status']}")
    print("ledger: zero-token entry recorded (R3 makes no calls by definition)")


if __name__ == "__main__":
    main()
