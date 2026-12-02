"""§12 TEST retest: 50 seeded TEST rows, fresh calls at the selected combo's
exact operating point (R2:glm53flash defaults point — endpoint-default
sampling, effort low). Same machinery as retest_defaults_arm.py, LR-cells
kappa (the bar implementation of record).

Usage: retest_test_fire.py
"""

import json
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from ledger import record  # noqa: E402
from trace_context import build_context, load_trace  # noqa: E402

from run_defaults_arm import JUDGES, ensure_env, parse_verdict, rubric_prompt, spec_for  # noqa: E402

FIRE = HERE / "test_fire_R2_glm53flash.jsonl"
OUT = HERE / "retest_test_R2_glm53flash.jsonl"
ARM = "R2"
JUDGE_KEY = "glm53flash"
SEED = 20261130
LR = ("looping", "rambling")


def main():
    ensure_env()
    judge = JUDGES[JUDGE_KEY]
    spec = spec_for(judge["model"], judge["reasoning_effort"])
    prompt_text = rubric_prompt(ARM)

    rows = [json.loads(l) for l in FIRE.read_text().splitlines()]
    rows = [r for r in rows if not r.get("fixture") and r["verdict"] is not None]
    rng = random.Random(SEED + sum(ord(c) for c in "TESTR2"))
    subset = rng.sample(rows, min(50, len(rows)))
    print(f"TEST retest: 50 seeded rows of {len(rows)} scorable TEST rows")

    contexts = {}
    for row in subset:
        raw = load_trace(row["dump"], row["uid"])
        contexts[(row["dump"], row["uid"])] = build_context(raw, include_outcome=True)

    def rejudge(row):
        ctx = contexts[(row["dump"], row["uid"])]
        messages = [{"role": "user", "content": f"{prompt_text}\n\n{ctx}\nJSON:"}]
        t0 = time.time()
        try:
            from verifyit.modes.grade_judge import judge_reply
            reply = judge_reply(spec, messages)
            verdict = parse_verdict(reply.text)
            usage = reply.detail.get("usage") or {}
            return {"dump": row["dump"], "uid": row["uid"], "stratum": row["stratum"],
                    "verdict": verdict, "reply_text": None if verdict else reply.text[:500],
                    "prompt_tokens": usage.get("prompt_tokens"),
                    "completion_tokens": usage.get("completion_tokens"),
                    "latency_s": round(time.time() - t0, 2)}
        except Exception as error:  # fail-closed per the pre-registered rule
            return {"dump": row["dump"], "uid": row["uid"], "stratum": row["stratum"],
                    "verdict": None, "error": f"{type(error).__name__}: {error}",
                    "prompt_tokens": None, "completion_tokens": None,
                    "latency_s": round(time.time() - t0, 2)}

    with ThreadPoolExecutor(max_workers=8) as pool:
        rejudged = list(pool.map(rejudge, subset))
    OUT.write_text("\n".join(json.dumps(r) for r in rejudged))

    jmap = {(r["dump"], r["uid"]): r for r in rows}
    ja, ra = [], []
    flips = 0
    for r in rejudged:
        first = jmap.get((r["dump"], r["uid"]))
        if first is None or first["verdict"] is None or r["verdict"] is None:
            continue
        for c in LR:
            a = bool(isinstance(first["verdict"], dict) and isinstance(first["verdict"].get(c), dict) and first["verdict"][c].get("flag"))
            b = bool(isinstance(r["verdict"], dict) and isinstance(r["verdict"].get(c), dict) and r["verdict"][c].get("flag"))
            ja.append(a)
            ra.append(b)
            flips += a != b
    n = len(ja)
    po = sum(x == y for x, y in zip(ja, ra)) / n if n else float("nan")
    pa, pb = (sum(ja) / n, sum(ra) / n) if n else (0, 0)
    pe = pa * pb + (1 - pa) * (1 - pb)
    k = 1.0 if pe == 1 and po == 1 else ((po - pe) / (1 - pe) if pe < 1 else 0.0)
    ptoks = sum(r.get("prompt_tokens") or 0 for r in rejudged)
    record("12_TEST_retest_R2_glm53flash", ptoks, 0, len(rejudged),
           "TEST retest: 50 seeded TEST rows at the selected combo's operating point")
    print(f"  {len(rejudged)} rows, flips {flips}/{n} ({flips/n:.3f}), "
          f"self-agreement kappa (LR) {k:.3f} ({'PASS' if k >= 0.75 else 'FAIL'} vs 0.75)")


if __name__ == "__main__":
    main()
