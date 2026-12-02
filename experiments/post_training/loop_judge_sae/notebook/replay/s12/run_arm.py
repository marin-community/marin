"""§12 stage 5: run a rubric arm's judge calls on the DEV split.

Usage: run_arm.py R2 [R7 ...]  (arm names; run sequentially in one process to
bound concurrency). Prompt text extracted verbatim from RUBRIC-<arm>.md's code
fence; contexts via trace_context (reasoning-faithful); R4 omits outcome
sections; R6 would need 3 calls/row (deferred under the cap - see DESIGN).
Fingerprints + ledger recorded per arm.
"""

import hashlib
import json
import os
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

S11 = HERE.parent / "s11"
SAMPLE = S11 / "sample.jsonl"
SPLIT = HERE / "split.jsonl"
URL = "https://api.together.xyz/v1/chat/completions"
MODEL = "zai-org/GLM-5.3-Flash"


def rubric_prompt(arm):
    text = (HERE / f"RUBRIC-{arm}.md").read_text()
    match = re.search(r"```\n(.*?)\n```", text, re.DOTALL)
    if not match:
        raise ValueError(f"no prompt fence in RUBRIC-{arm}.md")
    return match.group(1)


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


def call_low(prompt, key, attempt=0):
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
            return call_low(prompt, key, attempt + 1)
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
            return call_low(prompt, key, attempt + 1)
        return {"verdict": None, "error": f"{type(e).__name__}: {e}",
                "prompt_tokens": None, "completion_tokens": None, "retried_low": True}


def main():
    arms = sys.argv[1:]
    if not arms:
        raise SystemExit("usage: run_arm.py R2 [R7 ...]")
    key = os.environ["TOGETHER_API_KEY"]
    capture_fingerprint(key, [MODEL])
    split = {(r["dump"], r["uid"]): r["split"] for r in (json.loads(l) for l in SPLIT.read_text().splitlines())}
    sample = [json.loads(l) for l in SAMPLE.read_text().splitlines()]
    dev = [r for r in sample if split.get((r["dump"], r["uid"])) == "DEV"]
    print(f"DEV rows: {len(dev)}; arms: {arms}")

    # Context basis is PER ARM, not per invocation: R4 is the only outcome-blind
    # arm; every other arm runs on outcome-visible contexts (its registered basis).
    ctx_visible, ctx_blind = {}, {}
    for row in dev:
        raw = load_trace(row["dump"], row["uid"])
        key2 = (row["dump"], row["uid"])
        ctx_visible[key2] = build_context(raw, include_outcome=True)
        ctx_blind[key2] = build_context(raw, include_outcome=False)
    print("contexts built (visible + blind; per-arm basis)")

    for arm in arms:
        contexts = ctx_blind if arm == "R4" else ctx_visible
        prompt_text = rubric_prompt(arm)
        arm_hash = hashlib.sha256((HERE / f"RUBRIC-{arm}.md").read_bytes()).hexdigest()
        print(f"\n=== arm {arm} (rubric sha256 {arm_hash[:16]}..., outcome-{'blind' if arm == 'R4' else 'visible'}) ===")

        def run_row(row):
            ctx = contexts[(row["dump"], row["uid"])]
            result = call_judge(f"{prompt_text}\n\n{ctx}\nJSON:", key)
            return {"dump": row["dump"], "uid": row["uid"], "stratum": row["stratum"],
                    "cls": row["cls"], "score": row["score"], "stop_reason": row["stop_reason"],
                    "arm": arm, "rubric_sha256": arm_hash, **result}

        with ThreadPoolExecutor(max_workers=8) as pool:
            judged = list(pool.map(run_row, dev))
        failed = [r for r in judged if r["verdict"] is None]
        for row in failed:
            ctx = contexts[(row["dump"], row["uid"])]
            row.update(call_low(f"{prompt_text}\n\n{ctx}\nJSON:", key))

        out = HERE / f"arm_{arm}_dev.jsonl"
        out.write_text("\n".join(json.dumps(r) for r in judged))
        errors = sum(1 for r in judged if r["verdict"] is None)
        ptoks = sum(r.get("prompt_tokens") or 0 for r in judged)
        ctoks = sum(r.get("completion_tokens") or 0 for r in judged)
        lat = sorted(r["latency_s"] for r in judged if r.get("latency_s") is not None)
        print(f"arm {arm}: {len(judged)} rows, {errors} fail-closed, {ptoks:,} prompt tokens, "
              f"latency p50 {lat[len(lat)//2]:.1f}s -> {out.name}")
        ledger = record(f"12_arm_{arm}_dev", ptoks, ctoks, len(judged), f"rubric {arm_hash[:16]}")
        print(f"ledger: {ledger['total_prompt_tokens']:,} / 100M (remaining {remaining():,})")


if __name__ == "__main__":
    main()
