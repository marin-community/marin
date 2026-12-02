"""§11.7 stage C-fix: recover retest rows lost to first-pass parse failures.

retest_v2.py used the first-pass judge call only; on reasoning-faithful
contexts 59% of first-pass calls need the documented reasoning_effort-low
fallback, so most retest rows dropped out of the agreement (19/50 valid pairs
= underpowered and short-trace-biased). This recovers the None rows with the
fixed fallback and recomputes the agreement.
"""

import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from trace_context import build_context, load_trace  # noqa: E402

S11 = HERE.parent / "s11"
sys.path.insert(0, str(S11))
from run_judge import RUBRIC_PROMPT  # noqa: E402
from run_r0_v2 import call_judge_low  # noqa: E402  (t0 fixed)

OUT = HERE / "retest_v2.jsonl"
CATEGORIES = ("looping", "rambling", "off_policy")


def kappa(a, b):
    n = len(a)
    if n == 0:
        return float("nan")
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return 1.0 if pe == 1 and po == 1 else ((po - pe) / (1 - pe) if pe < 1 else 0.0)


def main():
    key = os.environ["TOGETHER_API_KEY"]
    rows = [json.loads(l) for l in OUT.read_text().splitlines()]
    failed = [r for r in rows if r["verdict"] is None]
    print(f"recovering {len(failed)} fail-closed retest rows")
    contexts = {}
    for row in failed:
        raw = load_trace(row["dump"], row["uid"])
        contexts[(row["dump"], row["uid"])] = build_context(raw, include_outcome=True)

    def retry(row):
        ctx = contexts[(row["dump"], row["uid"])]
        return call_judge_low(f"{RUBRIC_PROMPT}\n\n{ctx}\nJSON:", key)

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(retry, failed))
    merged = 0
    for row, result in zip(failed, results):
        if result["verdict"] is not None:
            row.update(verdict=result["verdict"],
                       prompt_tokens=result.get("prompt_tokens"),
                       completion_tokens=result.get("completion_tokens"),
                       latency_s=result.get("latency_s"), retried_low=True)
            merged += 1
    OUT.write_text("\n".join(json.dumps(r) for r in rows))
    still = sum(1 for r in rows if r["verdict"] is None)
    print(f"recovered {merged}/{len(failed)}; still fail-closed: {still}")

    # Recompute agreement on all valid pairs.
    judge = {(r["dump"], r["uid"]): r for r in (json.loads(l) for l in (HERE / "judge_v2.jsonl").read_text().splitlines())}

    def fl(v, c):
        return bool(isinstance(v, dict) and isinstance(v.get(c), dict) and v[c].get("flag"))

    ja, ra = [], []
    flips = 0
    used = 0
    for r in rows:
        first = judge.get((r["dump"], r["uid"]))
        if first is None or first["verdict"] is None or r["verdict"] is None:
            continue
        used += 1
        for c in CATEGORIES:
            a, b = fl(first["verdict"], c), fl(r["verdict"], c)
            ja.append(a)
            ra.append(b)
            flips += a != b
    n = len(ja)
    k = kappa(ja, ra)
    print(f"\ntest-retest (recovered): {used}/{len(rows)} rows valid")
    print(f"flag flips: {flips}/{n} cells ({flips/n:.3f})")
    print(f"self-agreement kappa: {k:.3f} (bar >= 0.75: {'PASS' if k >= 0.75 else 'FAIL'})")


if __name__ == "__main__":
    main()
