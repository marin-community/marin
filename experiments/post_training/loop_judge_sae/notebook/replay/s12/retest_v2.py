"""§11.7 stage C: test-retest on the corrected R0 (50 seeded rows re-judged).

Same rubric, same temperature, fresh call. Bar: self-agreement kappa >= 0.75.
Reads judge_v2.jsonl (reasoning-faithful contexts). Output s12/retest_v2.jsonl.
"""

import json
import os
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from trace_context import build_context, load_trace  # noqa: E402

S11 = HERE.parent / "s11"
sys.path.insert(0, str(S11))
from run_judge import RUBRIC_PROMPT  # noqa: E402  (frozen rubric v1 prompt)
from run_r0_v2 import MODEL, call_judge  # noqa: E402

OUT = HERE / "retest_v2.jsonl"
N = 50
SEED = 20261130 + 7  # §11's retest offset, reused for provenance continuity


def main():
    key = os.environ["TOGETHER_API_KEY"]
    judge = [json.loads(l) for l in (HERE / "judge_v2.jsonl").read_text().splitlines()]
    rng = random.Random(SEED)
    subset = rng.sample(judge, N)
    contexts = {}
    for row in subset:
        raw = load_trace(row["dump"], row["uid"])
        contexts[(row["dump"], row["uid"])] = build_context(raw, include_outcome=True)

    def rejudge(row):
        ctx = contexts[(row["dump"], row["uid"])]
        result = call_judge(f"{RUBRIC_PROMPT}\n\n{ctx}\nJSON:", key)
        return {"dump": row["dump"], "uid": row["uid"], "stratum": row["stratum"], **result}

    with ThreadPoolExecutor(max_workers=8) as pool:
        rejudged = list(pool.map(rejudge, subset))
    OUT.write_text("\n".join(json.dumps(r) for r in rejudged))
    print(f"re-judged {len(rejudged)} rows -> {OUT}")

    # agreement
    CATEGORIES = ("looping", "rambling", "off_policy")

    def fl(v, c):
        return bool(isinstance(v, dict) and isinstance(v.get(c), dict) and v[c].get("flag"))

    jmap = {(r["dump"], r["uid"]): r for r in judge}
    ja, ra = [], []
    flips = 0
    for r in rejudged:
        first = jmap.get((r["dump"], r["uid"]))
        if first is None or first["verdict"] is None or r["verdict"] is None:
            continue
        for c in CATEGORIES:
            a, b = fl(first["verdict"], c), fl(r["verdict"], c)
            ja.append(a)
            ra.append(b)
            flips += a != b
    n = len(ja)
    po = sum(x == y for x, y in zip(ja, ra)) / n if n else float("nan")
    pa, pb = (sum(ja) / n, sum(ra) / n) if n else (0, 0)
    pe = pa * pb + (1 - pa) * (1 - pb)
    k = 1.0 if pe == 1 and po == 1 else ((po - pe) / (1 - pe) if pe < 1 else 0.0)
    print(f"flag flips: {flips}/{n} cells ({flips/n:.3f})")
    print(f"self-agreement kappa: {k:.3f} (bar >= 0.75: {'PASS' if k >= 0.75 else 'FAIL'})")


if __name__ == "__main__":
    main()
