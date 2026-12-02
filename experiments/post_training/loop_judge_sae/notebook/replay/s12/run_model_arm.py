"""§12 stage 8: judge-model ablation — best DEV rubric × candidate judge models.

Usage: python run_model_arm.py <rubric_arm> <model_key> [more...]
Model keys -> Together ids (from DESIGN §12.4):
  gptoss20b=openai/gpt-oss-20b          gptoss120b=openai/gpt-oss-120b
  qwen36=Qwen/Qwen3.6-35B-A3B-FP8       glm53full=zai-org/GLM-5.3
  kimik26=moonshotai/Kimi-K2.6 (CONFOUNDED — label family, cannot win)
  deepseekv41=deepseek-ai/DeepSeek-V4.1-Flash (CONFOUNDED — label family)

Runs the rubric on DEV rows with the candidate as judge; robust fallback
(reasoning_effort low; plain high-budget if the endpoint rejects the param);
fingerprints + ledger per model.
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

SAMPLE = HERE.parent / "s11" / "sample.jsonl"
SPLIT = HERE / "split.jsonl"
URL = "https://api.together.xyz/v1/chat/completions"

MODELS = {
    "gptoss20b": "openai/gpt-oss-20b",
    "gptoss120b": "openai/gpt-oss-120b",
    "qwen36": "Qwen/Qwen3.6-35B-A3B-FP8",
    "glm53full": "zai-org/GLM-5.3",
    "kimik26": "moonshotai/Kimi-K2.6",          # label-family-confounded
    "deepseekv41": "deepseek-ai/DeepSeek-V4.1-Flash",  # label-family-confounded
}
CONFOUNDED = {"kimik26", "deepseekv41"}


def rubric_prompt(arm):
    text = (HERE / f"RUBRIC-{arm}.md").read_text()
    m = re.search(r"```\n(.*?)\n```", text, re.DOTALL)
    return m.group(1)


def call(prompt, model, key, low=False, attempt=0):
    t0 = time.time()
    payload = {"model": model, "messages": [{"role": "user", "content": prompt}],
               "temperature": 0, "max_tokens": 8192 if low else 2048}
    if low:
        payload["reasoning_effort"] = "low"
    try:
        r = requests.post(URL, headers={"Authorization": f"Bearer {key}"}, json=payload, timeout=600)
        if r.status_code == 429 and attempt < 3:
            time.sleep(20 * (attempt + 1))
            return call(prompt, model, key, low, attempt + 1)
        if r.status_code == 400 and low:
            payload.pop("reasoning_effort", None)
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
            return call(prompt, model, key, low, attempt + 1)
        return {"verdict": None, "error": f"{type(ex).__name__}: {ex}",
                "prompt_tokens": None, "completion_tokens": None,
                "latency_s": round(time.time() - t0, 2)}


def main():
    rubric_arm = sys.argv[1]
    model_keys = sys.argv[2:]
    if not model_keys:
        raise SystemExit(f"usage: run_model_arm.py <rubric_arm> <model_key>...  keys: {list(MODELS)}")
    key = os.environ["TOGETHER_API_KEY"]
    capture_fingerprint(key, [MODELS[k] for k in model_keys])
    prompt_text = rubric_prompt(rubric_arm)
    rubric_hash = hashlib.sha256((HERE / f"RUBRIC-{rubric_arm}.md").read_bytes()).hexdigest()
    split = {(r["dump"], r["uid"]): r["split"] for r in
             (json.loads(l) for l in SPLIT.read_text().splitlines())}
    sample = [json.loads(l) for l in SAMPLE.read_text().splitlines()]
    dev = [r for r in sample if split.get((r["dump"], r["uid"])) == "DEV"]

    contexts = {}
    for row in dev:
        raw = load_trace(row["dump"], row["uid"])
        contexts[(row["dump"], row["uid"])] = build_context(raw, include_outcome=("_R4" not in rubric_arm))
    print(f"model ablation: rubric {rubric_arm} ({rubric_hash[:16]}...) x {model_keys} on {len(dev)} DEV rows")

    for mkey in model_keys:
        model = MODELS[mkey]
        conf = " [LABEL-FAMILY-CONFOUNDED]" if mkey in CONFOUNDED else ""

        def run_row(row):
            ctx = contexts[(row["dump"], row["uid"])]
            result = call(f"{prompt_text}\n\n{ctx}\nJSON:", model, key)
            if result["verdict"] is None:
                result = call(f"{prompt_text}\n\n{ctx}\nJSON:", model, key, low=True)
            return {"dump": row["dump"], "uid": row["uid"], "stratum": row["stratum"],
                    "cls": row["cls"], "score": row["score"], "stop_reason": row["stop_reason"],
                    "arm": f"{rubric_arm}:{mkey}", "rubric_sha256": rubric_hash,
                    "judge_model": model, "confounded": mkey in CONFOUNDED, **result}

        with ThreadPoolExecutor(max_workers=8) as pool:
            judged = list(pool.map(run_row, dev))
        out = HERE / f"modelarm_{rubric_arm}_{mkey}_dev.jsonl"
        out.write_text("\n".join(json.dumps(r) for r in judged))
        errors = sum(1 for r in judged if r["verdict"] is None)
        ptoks = sum(r.get("prompt_tokens") or 0 for r in judged)
        ctoks = sum(r.get("completion_tokens") or 0 for r in judged)
        lat = sorted(r.get("latency_s") or 0 for r in judged)
        print(f"{mkey}{conf}: {errors} fail-closed, {ptoks:,} prompt tokens, "
              f"latency p50 {lat[len(lat)//2]:.1f}s -> {out.name}")
        ledger = record(f"12_model_{rubric_arm}_{mkey}_dev", ptoks, ctoks, len(judged),
                        f"rubric {rubric_hash[:16]} judge {model}{conf}")
        print(f"  ledger: {ledger['total_prompt_tokens']:,} / 150M (remaining {remaining():,})")


if __name__ == "__main__":
    main()
