"""§12.12 defaults-era retest: 50 seeded DEV rows per defaults arm, fresh calls at endpoint-default sampling via verifyit.

Usage: retest_defaults_arm.py R0 [R1 ...]
Reads defaults_<A>_glm53flash_dev.jsonl, re-judges a seeded 50 with the arm's
own rubric through judge_reply (endpoint-default sampling), reports flips +
self-agreement kappa (bar >= 0.75). Context basis is PER ARM: R4 is the only
outcome-blind arm; every other arm's retest uses outcome-visible contexts
matching its arm run. Seed: 20261130 + arm char-sum (same as retest_arm.py,
so the row subsets match the temperature-0 retests where both exist).
"""

import json
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from run_defaults_arm import JUDGES, ensure_env, parse_verdict, rubric_prompt, spec_for  # noqa: E402

from ledger import record  # noqa: E402
from trace_context import build_context, load_trace  # noqa: E402

from verifyit.modes.grade_judge import judge_reply  # noqa: E402

SEED = 20261130
CATEGORIES = ("looping", "rambling", "off_policy")


def main():
    arms = sys.argv[1:]
    if not arms:
        raise SystemExit("usage: retest_defaults_arm.py R0 [R1 ...]")
    ensure_env()
    judge = JUDGES["glm53flash"]
    spec = spec_for(judge["model"], judge["reasoning_effort"])
    split = {(r["dump"], r["uid"]): r["split"] for r in
             (json.loads(l) for l in (HERE / "split.jsonl").read_text().splitlines())}

    def fl(v, c):
        return bool(isinstance(v, dict) and isinstance(v.get(c), dict) and v[c].get("flag"))

    for arm in arms:
        rows = [json.loads(l) for l in (HERE / f"defaults_{arm}_glm53flash_dev.jsonl").read_text().splitlines()]
        rng = random.Random(SEED + sum(ord(ch) for ch in arm))
        subset = rng.sample(rows, min(50, len(rows)))
        prompt_text = rubric_prompt(arm)
        blind = arm == "R4"  # per-arm basis: R4 is the only outcome-blind arm
        contexts = {}
        for row in subset:
            raw = load_trace(row["dump"], row["uid"])
            contexts[(row["dump"], row["uid"])] = build_context(raw, include_outcome=not blind)

        def rejudge(row):
            ctx = contexts[(row["dump"], row["uid"])]
            t0 = time.time()
            try:
                reply = judge_reply(spec, [{"role": "user", "content": f"{prompt_text}\n\n{ctx}\nJSON:"}])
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
        (HERE / f"retest_defaults_{arm}.jsonl").write_text("\n".join(json.dumps(r) for r in rejudged))

        jmap = {(r["dump"], r["uid"]): r for r in rows}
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
        ptoks = sum(r.get("prompt_tokens") or 0 for r in rejudged)
        ledger = record(f"12_defaults_retest_{arm}", ptoks, 0, len(rejudged),
                        f"defaults arm {arm} 50-row retest, endpoint-default sampling")
        print(f"{arm}: {len(rejudged)} rows, flips {flips}/{n} ({flips/n:.3f}), "
              f"self-agreement kappa {k:.3f} ({'PASS' if k >= 0.75 else 'FAIL'} vs 0.75) "
              f"| ledger cumulative {ledger['total_prompt_tokens']:,}")


if __name__ == "__main__":
    main()
