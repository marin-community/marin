"""§11.7 stage A: re-run the §11 judge (R0, rubric v1) on the 595 rows with
REASONING-FAITHFUL contexts (trace_context.py). Same frozen prompt, same blind
rules, temperature 0, fail-closed + the §10-documented reasoning_effort-low
retry. Latency recorded per call. Output: s12/judge_v2.jsonl (the §11
judge.jsonl is superseded). Coordinator approval 62285370194d576585c1e5b33b161e7c;
auditor clearance 4c79ef9295303c4a25784eddb48165e3.
"""

import json
import os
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

S11 = HERE.parent / "s11"
SAMPLE = S11 / "sample.jsonl"
OUT = HERE / "judge_v2.jsonl"
URL = "https://api.together.xyz/v1/chat/completions"
MODEL = "zai-org/GLM-5.3-Flash"

# §11 rubric v1 prompt — verbatim from replay/s11/RUBRIC-v1.md (unchanged).
sys.path.insert(0, str(S11))
from run_judge import RUBRIC_PROMPT  # noqa: E402  (ruff: E402)


def call_judge(prompt, key, attempt=0):
    t0 = time.time()
    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": 2048,
    }
    try:
        r = requests.post(URL, headers={"Authorization": f"Bearer {key}"}, json=payload, timeout=600)
        if r.status_code == 429 and attempt < 3:
            time.sleep(20 * (attempt + 1))
            return call_judge(prompt, key, attempt + 1)
        r.raise_for_status()
        body = r.json()
        text = (body["choices"][0]["message"].get("content") or "").strip()
        if not text:
            text = (body["choices"][0]["message"].get("reasoning_content") or "").strip()
        start, end = text.find("{"), text.rfind("}")
        if start == -1 or end == -1:
            raise ValueError(f"no JSON object in reply: {text[:120]!r}")
        obj = json.loads(text[start : end + 1])
        usage = body.get("usage", {})
        return {"verdict": obj, "prompt_tokens": usage.get("prompt_tokens"),
                "completion_tokens": usage.get("completion_tokens"),
                "latency_s": round(time.time() - t0, 2)}
    except Exception as e:
        if attempt < 2:
            time.sleep(10 * (attempt + 1))
            return call_judge(prompt, key, attempt + 1)
        return {"verdict": None, "error": f"{type(e).__name__}: {e}",
                "prompt_tokens": None, "completion_tokens": None,
                "latency_s": round(time.time() - t0, 2)}


def call_judge_low(prompt, key, attempt=0):
    """§10-documented fallback for reasoning-budget parse failures."""
    t0 = time.time()
    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": 8192,
        "reasoning_effort": "low",
    }
    try:
        r = requests.post(URL, headers={"Authorization": f"Bearer {key}"}, json=payload, timeout=600)
        if r.status_code == 429 and attempt < 3:
            time.sleep(20 * (attempt + 1))
            return call_judge_low(prompt, key, attempt + 1)
        r.raise_for_status()
        body = r.json()
        text = (body["choices"][0]["message"].get("content") or "").strip()
        if not text:
            text = (body["choices"][0]["message"].get("reasoning_content") or "").strip()
        start, end = text.find("{"), text.rfind("}")
        if start == -1 or end == -1:
            raise ValueError(f"no JSON object in reply: {text[:120]!r}")
        obj = json.loads(text[start : end + 1])
        usage = body.get("usage", {})
        return {"verdict": obj, "prompt_tokens": usage.get("prompt_tokens"),
                "completion_tokens": usage.get("completion_tokens"),
                "latency_s": round(time.time() - t0, 2), "retried_low": True}
    except Exception as e:
        if attempt < 2:
            time.sleep(10 * (attempt + 1))
            return call_judge_low(prompt, key, attempt + 1)
        return {"verdict": None, "error": f"{type(e).__name__}: {e}",
                "prompt_tokens": None, "completion_tokens": None, "retried_low": True}


def main():
    key = os.environ["TOGETHER_API_KEY"]
    capture_fingerprint(key, [MODEL])
    sample = [json.loads(l) for l in SAMPLE.read_text().splitlines()]
    print(f"R0 re-run on {len(sample)} rows, reasoning-faithful contexts")

    contexts = {}
    for row in sample:
        raw = load_trace(row["dump"], row["uid"])
        contexts[(row["dump"], row["uid"])] = build_context(raw, include_outcome=True)
    print("contexts built")

    def judge_row(row):
        ctx = contexts[(row["dump"], row["uid"])]
        result = call_judge(f"{RUBRIC_PROMPT}\n\n{ctx}\nJSON:", key)
        return {"dump": row["dump"], "uid": row["uid"], "stratum": row["stratum"],
                "cls": row["cls"], "score": row["score"], "stop_reason": row["stop_reason"],
                "loop_family": row["loop_family"],
                "non_termination_chargeable": row["non_termination_chargeable"], **result}

    with ThreadPoolExecutor(max_workers=8) as pool:
        judged = list(pool.map(judge_row, sample))

    # Fallback retry for parse failures (documented §10 operational path).
    failed = [r for r in judged if r["verdict"] is None]
    print(f"parse failures: {len(failed)} -> retrying at reasoning_effort=low")
    for row, _ in zip(failed, failed):
        ctx = contexts[(row["dump"], row["uid"])]
        row.update(call_judge_low(f"{RUBRIC_PROMPT}\n\n{ctx}\nJSON:", key))

    OUT.write_text("\n".join(json.dumps(r) for r in judged))
    errors = sum(1 for r in judged if r["verdict"] is None)
    ptoks = sum(r.get("prompt_tokens") or 0 for r in judged)
    ctoks = sum(r.get("completion_tokens") or 0 for r in judged)
    lat = sorted(r["latency_s"] for r in judged if r.get("latency_s") is not None)
    print(f"R0 v2: {len(judged)} rows, {errors} fail-closed, {ptoks:,} prompt tokens")
    print(f"latency p50 {lat[len(lat)//2]:.1f}s p95 {lat[int(len(lat)*0.95)]:.1f}s")
    ledger = record("11.7_R0_judge_v2", ptoks, ctoks, len(judged), "reasoning-faithful contexts")
    print(f"ledger: {ledger['total_prompt_tokens']:,} / 100M (remaining {remaining():,})")


if __name__ == "__main__":
    main()
