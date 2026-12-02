"""§13 TEST retest: 50 seeded rows of the fired TEST, fresh calls at the
selection's exact operating point (G1:glm53flash defaults point). LR-cells
kappa vs the fire run (the bar implementation of record, §12.2 precedent).

Usage: retest_test_fire13.py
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
from s13_test import raw_row  # noqa: E402
from trace_context import build_context  # noqa: E402

from run_defaults_arm import JUDGES, ensure_env, parse_verdict, rubric_prompt, spec_for  # noqa: E402

FIRE = HERE / "test13_fire_G1_glm53flash.jsonl"
OUT = HERE / "retest_test13_G1_glm53flash.jsonl"
ARM = "G1"
JUDGE_KEY = "glm53flash"
SEED = 20261202
LR = ("looping", "rambling")


def kappa(a, b):
    if len(a) != len(b):
        raise ValueError("length mismatch")
    n = len(a)
    if n == 0:
        return float("nan")
    po = sum(1 for x, y in zip(a, b) if x == y) / n
    pa = sum(a) / n
    pb = sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    if pe == 1:
        return 1.0 if po == 1 else 0.0
    return (po - pe) / (1 - pe)


def main():
    ensure_env()
    judge = JUDGES[JUDGE_KEY]
    spec = spec_for(judge["model"], judge["reasoning_effort"])
    prompt_text = rubric_prompt(ARM)

    rows = [json.loads(l) for l in FIRE.read_text().splitlines()]
    rows = [r for r in rows if r["verdict"] is not None]
    rng = random.Random(SEED + sum(ord(c) for c in "TEST13G1"))
    subset = rng.sample(rows, min(50, len(rows)))
    print(f"TEST13 retest: 50 seeded rows of {len(rows)} scorable fired rows")

    contexts = {}
    for row in subset:
        contexts[row["uid"]] = build_context(raw_row(row["dump"], row["uid"]), include_outcome=True)

    def rejudge(row):
        ctx = contexts[row["uid"]]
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
        except Exception as error:  # fail-closed
            return {"dump": row["dump"], "uid": row["uid"], "stratum": row["stratum"],
                    "verdict": None, "error": f"{type(error).__name__}: {error}",
                    "prompt_tokens": None, "completion_tokens": None,
                    "latency_s": round(time.time() - t0, 2)}

    with ThreadPoolExecutor(max_workers=8) as pool:
        rejudged = list(pool.map(rejudge, subset))
    OUT.write_text("\n".join(json.dumps(r) for r in rejudged))

    jmap = {r["uid"]: r for r in rows}
    ja, ra = [], []
    flips = 0
    for r in rejudged:
        first = jmap.get(r["uid"])
        if first is None or first["verdict"] is None or r["verdict"] is None:
            continue
        for c in LR:
            a = bool(isinstance(first["verdict"], dict) and isinstance(first["verdict"].get(c), dict) and first["verdict"][c].get("flag"))
            b = bool(isinstance(r["verdict"], dict) and isinstance(r["verdict"].get(c), dict) and r["verdict"][c].get("flag"))
            ja.append(a)
            ra.append(b)
            flips += a != b
    k = kappa(ja, ra)
    print(f"  retest: {len(ja)} LR cells, {flips} flips, kappa {k:.3f}   [bar >=0.75] {'PASS' if k >= 0.75 else 'FAIL'}")
    ptoks = sum(r.get("prompt_tokens") or 0 for r in rejudged)
    ledger = record("13_TEST_retest_G1_glm53flash", ptoks, 0, len(rejudged),
                    "13 TEST retest: 50 seeded rows at the selection operating point")
    print(f"ledger (tracking): {ledger['total_prompt_tokens']:,} cumulative")


if __name__ == "__main__":
    main()
