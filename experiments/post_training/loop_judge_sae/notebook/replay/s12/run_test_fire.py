"""§12.6 step 3 (as amended by §12.19, user ruling 2026-12-02): TEST fires ONCE
on the single pre-registered combo — R2:glm53flash at the defaults-era
operating point (zai-org/GLM-5.3-Flash, endpoint-default sampling,
reasoning_effort low, max_completion_tokens 8192), the composite winner under
the confirmed-only pass-FF rule (§12.19).

238 TEST rows (split.jsonl) + the uid177 passing fixture occurrence
(.735/val75 uid 177, §12.8: reported wherever the selected rubric is scored;
out-of-sample by construction — R2 is zero-shot so judging it is not
circular). Full bar with Wilson CIs. No iteration on TEST; any follow-up is a
new section with a new protocol.

Usage: run_test_fire.py [--smoke N]
"""

import argparse
import hashlib
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from ledger import record  # noqa: E402
from trace_context import build_context, load_trace  # noqa: E402

from run_defaults_arm import (  # noqa: E402
    JUDGES,
    ensure_env,
    parse_verdict,
    rubric_prompt,
    spec_for,
)

SPLIT = HERE / "split.jsonl"
SAMPLE = HERE.parent / "s11" / "sample.jsonl"
OUT = HERE / "test_fire_R2_glm53flash.jsonl"

ARM = "R2"
JUDGE_KEY = "glm53flash"
FIXTURE = ("lr-3e-5-ratio-2026.11.29.735_val75", "177")  # uid177 passing occurrence, §12.8

LR = ("looping", "rambling")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", type=int, default=0)
    args = parser.parse_args()
    ensure_env()

    judge = JUDGES[JUDGE_KEY]
    spec = spec_for(judge["model"], judge["reasoning_effort"])
    prompt_text = rubric_prompt(ARM)
    arm_hash = hashlib.sha256((HERE / f"RUBRIC-{ARM}.md").read_bytes()).hexdigest()

    split = {(r["dump"], r["uid"]): r["split"] for r in
             (json.loads(l) for l in SPLIT.read_text().splitlines())}
    sample = [json.loads(l) for l in SAMPLE.read_text().splitlines()]
    test_rows = [r for r in sample if split.get((r["dump"], r["uid"])) == "TEST"]

    # §12.8: the uid177 fixture's passing occurrence rides along, reported
    # separately (out-of-sample: not in the 595-row sample by construction).
    fixture_row = None
    for r in sample:
        if (r["dump"], r["uid"]) == FIXTURE:
            raise SystemExit("fixture row unexpectedly in the sample — §12.8's out-of-sample premise broke")
    # build the fixture row from the parquet directly (same fields as sample rows)
    raw = load_trace(*FIXTURE)
    fixture_row = {"dump": FIXTURE[0], "uid": FIXTURE[1], "stratum": "d", "cls": "pass",
                   "score": 1.0, "stop_reason": raw.get("stop_reason", "stop"),
                   "fixture": True, "task_id": raw.get("task_id", "")}

    rows = test_rows + [fixture_row] if not args.smoke else test_rows[: args.smoke]
    if args.smoke:
        print(f"SMOKE MODE: {len(rows)} TEST rows only (fixture excluded)")
    print(f"TEST fire R2 x glm53flash (defaults point): {len(rows)} rows "
          f"({len(test_rows)} TEST + 1 fixture), rubric {arm_hash[:16]}, "
          f"judge {judge['model']} endpoint-default sampling")

    contexts = {}
    for row in rows:
        contexts[(row["dump"], row["uid"])] = build_context(load_trace(row["dump"], row["uid"]),
                                                            include_outcome=True)

    def one(row):
        ctx = contexts[(row["dump"], row["uid"])]
        messages = [{"role": "user", "content": f"{prompt_text}\n\n{ctx}\nJSON:"}]
        t0 = time.time()
        base = {"dump": row["dump"], "uid": row["uid"], "stratum": row["stratum"],
                "cls": row.get("cls"), "score": row.get("score"), "stop_reason": row.get("stop_reason"),
                "arm": f"{ARM}:{JUDGE_KEY}", "rubric_sha256": arm_hash,
                "judge_model": judge["model"], "sampling": "endpoint_defaults",
                "corpus": "test"}
        if row.get("fixture"):
            base["fixture"] = True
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
            return {**base, "verdict": None,
                    "error": f"{type(error).__name__}: {error}",
                    "prompt_tokens": None, "completion_tokens": None,
                    "latency_s": round(time.time() - t0, 2)}

    with ThreadPoolExecutor(max_workers=8) as pool:
        rows_out = list(pool.map(one, rows))
    OUT.write_text("\n".join(json.dumps(r) for r in rows_out))

    errors = sum(1 for r in rows_out if r["verdict"] is None)
    ptoks = sum(r.get("prompt_tokens") or 0 for r in rows_out)
    lat = sorted(r["latency_s"] for r in rows_out)

    def flagged(r):
        v = r.get("verdict")
        return any(isinstance(v, dict) and isinstance(v.get(c), dict) and v[c].get("flag") for c in LR)

    n_flag = sum(1 for r in rows_out if flagged(r))
    fx = next((r for r in rows_out if r.get("fixture")), None)
    print(f"  -> {OUT.name}: {errors} fail-closed, {n_flag} flagged (LR), {ptoks:,} prompt tokens, "
          f"latency p50 {lat[len(lat)//2]:.1f}s")
    if fx is not None:
        print(f"  fixture (.735/val75 uid177, passing): verdict {json.dumps(fx['verdict'])[:200] if fx['verdict'] else 'FAIL-CLOSED'}")
    ledger = record("12_TEST_fire_R2_glm53flash", ptoks, 0, len(rows_out),
                    f"TEST fire: selected combo R2:glm53flash (defaults point), 238 TEST rows + uid177 fixture")
    print(f"ledger (tracking): {ledger['total_prompt_tokens']:,} cumulative")


if __name__ == "__main__":
    main()
