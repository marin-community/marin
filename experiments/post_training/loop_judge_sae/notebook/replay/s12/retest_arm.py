"""§12 stage 7: test-retest for a scored arm (50 seeded DEV rows, fresh calls).

Usage: retest_arm.py R2 [R4 ...]
Reads arm_<A>_dev.jsonl, re-judges a seeded 50 with the arm's own rubric,
reports flips + self-agreement kappa (bar >= 0.75). Context basis is PER ARM:
R4 is the only outcome-blind arm; every other arm's retest uses outcome-visible
contexts matching its arm run. First-pass + reasoning_effort-low fallback
(plain high-budget if the endpoint rejects the parameter).
"""

import json
import os
import random
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from fingerprint import capture_fingerprint  # noqa: E402
from ledger import record, remaining  # noqa: E402
from trace_context import build_context, load_trace  # noqa: E402

URL = "https://api.together.xyz/v1/chat/completions"
MODEL = "zai-org/GLM-5.3-Flash"
SEED = 20261130
CATEGORIES = ("looping", "rambling", "off_policy")


def rubric_prompt(arm):
    text = (HERE / f"RUBRIC-{arm}.md").read_text()
    m = re.search(r"```\n(.*?)\n```", text, re.DOTALL)
    return m.group(1)


def call(prompt, key, low=False, attempt=0):
    t0 = time.time()
    payload = {"model": MODEL, "messages": [{"role": "user", "content": prompt}],
               "temperature": 0, "max_tokens": 8192 if low else 2048}
    if low:
        payload["reasoning_effort"] = "low"
    try:
        r = requests.post(URL, headers={"Authorization": f"Bearer {key}"}, json=payload, timeout=600)
        if r.status_code == 429 and attempt < 3:
            time.sleep(20 * (attempt + 1))
            return call(prompt, key, low, attempt + 1)
        if r.status_code == 400 and low:
            payload.pop("reasoning_effort")
            r = requests.post(URL, headers={"Authorization": f"Bearer {key}"}, json=payload, timeout=600)
        r.raise_for_status()
        body = r.json()
        text = (body["choices"][0]["message"].get("content") or "").strip()
        if not text:
            text = (body["choices"][0]["message"].get("reasoning_content") or "").strip()
        s, e = text.find("{"), text.rfind("}")
        if s == -1 or e == -1:
            raise ValueError(f"no JSON: {text[:100]!r}")
        obj = json.loads(text[s : e + 1])
        u = body.get("usage", {})
        return {"verdict": obj, "prompt_tokens": u.get("prompt_tokens"),
                "completion_tokens": u.get("completion_tokens"), "latency_s": round(time.time() - t0, 2)}
    except Exception as ex:
        if attempt < 2:
            time.sleep(10 * (attempt + 1))
            return call(prompt, key, low, attempt + 1)
        return {"verdict": None, "error": f"{type(ex).__name__}: {ex}",
                "prompt_tokens": None, "completion_tokens": None, "latency_s": round(time.time() - t0, 2)}


def main():
    arms = sys.argv[1:]
    if not arms:
        raise SystemExit("usage: retest_arm.py R2 [R4 ...]")
    key = os.environ["TOGETHER_API_KEY"]
    capture_fingerprint(key, [MODEL])
    split = {(r["dump"], r["uid"]): r["split"] for r in
             (json.loads(l) for l in (HERE / "split.jsonl").read_text().splitlines())}

    def fl(v, c):
        return bool(isinstance(v, dict) and isinstance(v.get(c), dict) and v[c].get("flag"))

    def rubric_contexts(arm, subset):
        # Per-arm basis: R4 is the only outcome-blind arm; every other arm's
        # retest runs on outcome-visible contexts, matching its arm run.
        out = {}
        blind = arm == "R4"
        for row in subset:
            raw = load_trace(row["dump"], row["uid"])
            out[(row["dump"], row["uid"])] = build_context(raw, include_outcome=not blind)
        return out

    for arm in arms:
        rows = [json.loads(l) for l in (HERE / f"arm_{arm}_dev.jsonl").read_text().splitlines()]
        rng = random.Random(SEED + sum(ord(ch) for ch in arm))
        subset = rng.sample(rows, min(50, len(rows)))
        prompt_text = rubric_prompt(arm)
        contexts = rubric_contexts(arm, subset)

        def rejudge(row):
            ctx = contexts[(row["dump"], row["uid"])]
            result = call(f"{prompt_text}\n\n{ctx}\nJSON:", key)
            if result["verdict"] is None:
                result = call(f"{prompt_text}\n\n{ctx}\nJSON:", key, low=True)
            return {"dump": row["dump"], "uid": row["uid"], "stratum": row["stratum"], **result}

        with ThreadPoolExecutor(max_workers=8) as pool:
            rejudged = list(pool.map(rejudge, subset))
        (HERE / f"retest_{arm}.jsonl").write_text("\n".join(json.dumps(r) for r in rejudged))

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
        ledger = record(f"12_retest_{arm}", ptoks, 0, len(rejudged), f"arm {arm} 50-row retest")
        print(f"{arm}: {len(rejudged)} rows, flips {flips}/{n} ({flips/n:.3f}), "
              f"self-agreement kappa {k:.3f} ({'PASS' if k >= 0.75 else 'FAIL'} vs 0.75) "
              f"| ledger {ledger['total_prompt_tokens']:,} (remaining {remaining():,})")


if __name__ == "__main__":
    main()
