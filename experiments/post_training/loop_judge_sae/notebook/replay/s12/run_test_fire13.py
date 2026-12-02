"""§13 TEST fire: the single pre-registered TEST run of the §13 selection.

Selection = G1 (R9 + 11 reflection do-flag exemplars, sha 23bdcf6ee4f715b9)
at the glm53flash defaults point (endpoint-default sampling, effort low) —
accepted at §13.2 gate 1. Fires ONCE on the 557 frozen fresh-TEST rows
(test13_rows.jsonl, drawn from mochi-rl-v2-mix-026-sample-traces; labels +
adjudication frozen and hashed BEFORE this run). Bars unchanged (§12.14 as
amended by §12.19): recall >=0.30 (reference-positive chargeable rows),
precision >=0.90 (chargeable strata a∪b), confirmed-only pass-FF <=0.03,
retest κ >=0.75 (LR cells, the §12 basis of record) on a 50-row seeded retest.

Usage: run_test_fire13.py [--smoke N]
"""

import argparse
import hashlib
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from ledger import record  # noqa: E402
from s13_test import raw_row  # noqa: E402
from trace_context import build_context  # noqa: E402

from run_defaults_arm import JUDGES, ensure_env, parse_verdict, spec_for  # noqa: E402

ROWS = HERE / "test13_rows.jsonl"
OUT = HERE / "test13_fire_G1_glm53flash.jsonl"
ARM = "G1"
JUDGE_KEY = "glm53flash"
LR = ("looping", "rambling")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", type=int, default=0)
    args = parser.parse_args()
    ensure_env()

    judge = JUDGES[JUDGE_KEY]
    spec = spec_for(judge["model"], judge["reasoning_effort"])
    from run_defaults_arm import rubric_prompt

    prompt_text = rubric_prompt(ARM)
    arm_hash = hashlib.sha256((HERE / f"RUBRIC-{ARM}.md").read_bytes()).hexdigest()

    rows = [json.loads(l) for l in ROWS.read_text().splitlines()]
    if args.smoke:
        rows = rows[: args.smoke]
        print(f"SMOKE MODE: {args.smoke} rows")
    print(f"TEST fire G1:glm53flash (defaults point): {len(rows)} frozen TEST rows, "
          f"rubric {ARM} ({arm_hash[:16]}), judge {judge['model']} endpoint-default sampling")

    contexts = {}
    for row in rows:
        contexts[row["uid"]] = build_context(raw_row(row["dump"], row["uid"]), include_outcome=True)

    def one(row):
        ctx = contexts[row["uid"]]
        messages = [{"role": "user", "content": f"{prompt_text}\n\n{ctx}\nJSON:"}]
        t0 = time.time()
        base = {"dump": row["dump"], "uid": row["uid"], "stratum": row["stratum"],
                "cls": row["cls"], "score": row["score"], "stop_reason": row["stop_reason"],
                "arm": f"{ARM}:{JUDGE_KEY}", "rubric_sha256": arm_hash,
                "judge_model": judge["model"], "sampling": "endpoint_defaults",
                "corpus": "test13"}
        try:
            from verifyit.modes.grade_judge import judge_reply
            reply = judge_reply(spec, messages)
            verdict = parse_verdict(reply.text)
            usage = reply.detail.get("usage") or {}
            return {**base, "verdict": verdict,
                    "reply_text": None if verdict else reply.text[:500],
                    "prompt_tokens": usage.get("prompt_tokens"),
                    "completion_tokens": usage.get("completion_tokens"),
                    "latency_s": round(time.time() - t0, 2)}
        except Exception as error:  # fail-closed per the pre-registered rule
            return {**base, "verdict": None, "error": f"{type(error).__name__}: {error}",
                    "prompt_tokens": None, "completion_tokens": None,
                    "latency_s": round(time.time() - t0, 2)}

    with ThreadPoolExecutor(max_workers=8) as pool:
        rows_out = list(pool.map(one, rows))
    OUT.write_text("\n".join(json.dumps(r) for r in rows_out))

    errors = sum(1 for r in rows_out if r["verdict"] is None)
    ptoks = sum(r.get("prompt_tokens") or 0 for r in rows_out)

    def flagged(r):
        v = r.get("verdict")
        return any(isinstance(v, dict) and isinstance(v.get(c), dict) and v[c].get("flag") for c in LR)

    n_flag = sum(1 for r in rows_out if flagged(r))
    lat = sorted(r["latency_s"] for r in rows_out)
    print(f"  -> {OUT.name}: {errors} fail-closed, {n_flag} flagged (LR), {ptoks:,} prompt tokens, "
          f"latency p50 {lat[len(lat)//2]:.1f}s")
    stage = "13_TEST_fire_G1_glm53flash" + ("_smoke" if args.smoke else "")
    ledger = record(stage, ptoks, 0, len(rows_out),
                    f"13 TEST fire: selection G1 (R9+11 do-flag exemplars), 557 fresh-TEST rows")
    print(f"ledger (tracking): {ledger['total_prompt_tokens']:,} cumulative")


if __name__ == "__main__":
    main()
